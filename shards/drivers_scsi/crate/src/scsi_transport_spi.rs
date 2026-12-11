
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
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Parallel SCSI (SPI) transport specific attributes exported to sysfs.
//!
//! Copyright (c) 2003 Silicon Graphics, Inc.  All rights reserved.
//! Copyright (c) 2004, 2005 James Bottomley <James.Bottomley@SteelEye.com>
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
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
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
//! error conditions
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
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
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
//! instrument_get_user() - add instrumentation to get_user()-like macros
//! @to: destination variable, may not be address-taken
//!
//! get_user() and friends are fragile, so it may depend on the implementation
//! whether the instrumentation happens before or after the data is copied from
//! the userspace.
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
//! iterate over multi-page bvec
//! Maximum number of blkcg policies allowed to be registered concurrently.
//! Defined here to simplify include dependency.
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! define the enumeration of all cgroup subsystems
//! To avoid confusing the compiler (and generating warnings) with code
//! that attempts to access what would be a 0-element array (i.e. sized
//! to a potentially empty array when CGROUP_SUBSYS_COUNT == 0), this
//! constant expression can be added.
//! 31 pointers + header align the folio_batch structure to a power of two
//! The Well Known LUNS (SAM-3) in our int representation of a LUN
//! See the comment in asm-generic/io.h about ioremap_np().
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! identify no tag in use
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
// warning conditions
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
// Out of memory
// Bad address
// Device or resource busy
// Text file busy
// No space left on device
// Operation not supported on transport endpoint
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
// max_t - return maximum of two values, using the specified type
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
// Generate SD flag bits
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
// Extended message codes.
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
        ((core::mem::size_of::<[__SlateRecord_scsi_transport_spi_c_137; 4]>() as u64)
                / (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_137>()
                    as u64))
            .wrapping_add(__must_be_array__4!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__3 {
    () => {
        ((core::mem::size_of::<[__SlateRecord_scsi_transport_spi_c_137; 4]>() as u64)
                / (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_137>()
                    as u64))
            .wrapping_add(__must_be_array__10!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__25 {
    () => {
        ((core::mem::size_of::<[*const u8; 6]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__16!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__26 {
    () => {
        ((core::mem::size_of::<[*const u8; 24]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__29!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__30 {
    () => {
        ((core::mem::size_of::<[*const u8; 5]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__11!() as u64)
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

const DV_LOOPS: i32 = 3i32;

const DV_RETRIES: i32 = 3i32;

macro_rules! DV_SET__4 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_period }) != None {
            unsafe { (*(*$i).f).set_period.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__7 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_rti }) != None {
            unsafe { (*(*$i).f).set_rti.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__5 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_dt }) != None {
            unsafe { (*(*$i).f).set_dt.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_offset }) != None {
            unsafe { (*(*$i).f).set_offset.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__6 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_width }) != None {
            unsafe { (*(*$i).f).set_width.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__2 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_iu }) != None {
            unsafe { (*(*$i).f).set_iu.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__8 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_pcomp_en }) != None {
            unsafe { (*(*$i).f).set_pcomp_en.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__9 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_rd_strm }) != None {
            unsafe { (*(*$i).f).set_rd_strm.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__10 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_wr_flow }) != None {
            unsafe { (*(*$i).f).set_wr_flow.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_SET__3 {
    ($y:expr, $i:expr, $sdev:expr) => {
        if (unsafe { (*(*$i).f).set_qas }) != None {
            unsafe { (*(*$i).f).set_qas.unwrap()((*$sdev).sdev_target, $y) };
        }
    };
}

macro_rules! DV_TIMEOUT {
    () => {
        10i32.wrapping_mul(1000i32)
    };
}

const EINVAL: i32 = 22i32;

const EXTENDED_PPR: i32 = 0x04i32;

const EXTENDED_SDTR: i32 = 0x01i32;

const EXTENDED_WDTR: i32 = 0x03i32;

const ILLEGAL_REQUEST: i32 = 0x05i32;

const INQUIRY: i32 = 0x12i32;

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

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

const READ_BUFFER: i32 = 0x3ci32;

macro_rules! REQ_FAILFAST_DEV {
    () => {
        (1u64 << (__REQ_FAILFAST_DEV as i32)) as u32
    };
}

macro_rules! REQ_FAILFAST_DRIVER {
    () => {
        (1u64 << (__REQ_FAILFAST_DRIVER as i32)) as u32
    };
}

macro_rules! REQ_FAILFAST_TRANSPORT {
    () => {
        (1u64 << (__REQ_FAILFAST_TRANSPORT as i32)) as u32
    };
}

macro_rules! REQ_OP_MASK {
    () => {
        (1i32 << 8i32).wrapping_sub(1) as u32
    };
}

const SCMD_FAILURE_ASCQ_ANY: i32 = 0xffi32;

const SCMD_FAILURE_ASC_ANY: i32 = 0xffi32;

const SCMD_TAGGED: i32 = 1i32 << 0i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const SPI_MAX_ECHO_BUFFER_SIZE: i32 = 4096i32;

const SPI_STATIC_PPR: i32 = 0x0ci32;

const S_IWUSR: i32 = 0o0200i32;

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_iu() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_iu }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__6 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_wr_flow() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_wr_flow }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__2 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_period() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_period }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__7 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_pcomp_en() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_pcomp_en }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__3 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_width() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_width }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__8 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_dt() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_dt }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__4 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_offset() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_offset }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__9 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_hold_mcs() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_hold_mcs }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__10 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_rti() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_rti }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__5 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_qas() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_qas }) != None { 0o0200i32 } else { 0i32 }
    };
}

/// returns true if we should be showing the variable.  Also
/// overloads the return by setting 1<<1 if the attribute should
/// be writeable
macro_rules! TARGET_ATTRIBUTE_HELPER__11 {
    ($si:expr) => {
        (if (unsafe { (*(*$si).f).__slate_bits_0.__get_show_rd_strm() as i32 }) != 0 {
            0o0400i32 | 0o0040i32 | 0o0004i32
        } else {
            0i32
        }) | if (unsafe { (*(*$si).f).set_rd_strm }) != None { 0o0200i32 } else { 0i32 }
    };
}

macro_rules! UL {
    () => {
        _UL!()
    };
}

const UNIT_ATTENTION: i32 = 0x06i32;

const WRITE_BUFFER: i32 = 0x3bi32;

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

macro_rules! __must_be_array__4 {
    () => {
        core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_161>() as i32
    };
}

macro_rules! __must_be_array__10 {
    () => {
        core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_151>() as i32
    };
}

macro_rules! __must_be_array__11 {
    () => {
        core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_1336>() as i32
    };
}

macro_rules! __must_be_array__16 {
    () => {
        core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_1294>() as i32
    };
}

macro_rules! __must_be_array__29 {
    () => {
        core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_1328>() as i32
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
                    2i32.wrapping_mul(((core::mem::size_of::<i32>() as u64) < 4) as i32),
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

macro_rules! alloc_tag_restore {
    () => {};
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
macro_rules! container_of__4 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__12!($type) as isize)) as *mut ())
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
                    .wrapping_offset(-(offsetof__6!() as isize)) as *mut ())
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
                    .wrapping_offset(-(offsetof__17!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

macro_rules! dev_info {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr, $__VA_ARGS____8:expr, $__VA_ARGS____9:expr, $__VA_ARGS____10:expr, $__VA_ARGS____11:expr, $__VA_ARGS____12:expr, $__VA_ARGS____13:expr) => {
        dev_printk_index_wrap__3!(
            $dev,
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
            $__VA_ARGS____13
        );
    };
}

macro_rules! dev_info__2 {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr) => {
        dev_printk_index_wrap__3!($dev, $fmt, $__VA_ARGS____0);
    };
}

macro_rules! dev_info__3 {
    ($dev:expr, $fmt:expr) => {
        dev_printk_index_wrap__4!($dev, $fmt);
    };
}

/// Some callsites directly call dev_printk rather than going through the
/// dev_<level> infrastructure, so we need to emit here as well as inside those
/// level-specific macros. Only one index entry will be produced, either way,
/// since dev_printk's `fmt` isn't known at compile time if going through the
/// dev_<level> macros.
///
/// dev_fmt() isn't called for dev_printk when used directly, as it's used by
/// the dev_<level> macros internally which already have dev_fmt() processed.
///
/// We also can't use dev_printk_index_wrap directly, because we have a separate
/// level to process.
macro_rules! dev_printk {
    ($level:expr, $dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_printk(
                ($level) as *const u8,
                ($dev) as *const device,
                ($fmt) as *const u8,
                $($__VA_ARGS__,)*
            )
        };
    };
}

/// Some callsites directly call dev_printk rather than going through the
/// dev_<level> infrastructure, so we need to emit here as well as inside those
/// level-specific macros. Only one index entry will be produced, either way,
/// since dev_printk's `fmt` isn't known at compile time if going through the
/// dev_<level> macros.
///
/// dev_fmt() isn't called for dev_printk when used directly, as it's used by
/// the dev_<level> macros internally which already have dev_fmt() processed.
///
/// We also can't use dev_printk_index_wrap directly, because we have a separate
/// level to process.
macro_rules! dev_printk__3 {
    ($level:expr, $dev:expr, $fmt:expr) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_printk(
                ($level) as *const u8,
                ($dev) as *const device,
                ($fmt) as *const u8,
            )
        };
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

macro_rules! dev_printk_index_wrap__3 {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_info(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as i32) < 1i32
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

macro_rules! offsetof {
    () => {
        40u64
    };
}

macro_rules! offsetof__5 {
    () => {
        456u64
    };
}

macro_rules! offsetof__12 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, kobj) as u64
    };
}

macro_rules! offsetof__29 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, t) as u64
    };
}

macro_rules! offsetof__17 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, work) as u64
    };
}

macro_rules! offsetof__6 {
    () => {
        632u64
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
macro_rules! printk__3 {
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
macro_rules! printk__4 {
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

macro_rules! sdev_printk {
    ($l:expr, $sdev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        unsafe {
            sdev_prefix_printk(
                ($l) as *const u8,
                ($sdev) as *const scsi_device,
                core::ptr::null::<u8>(),
                ($fmt) as *const u8,
                $($__VA_ARGS__,)*
            )
        };
    };
}

macro_rules! spi_dt {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__get_dt() as i32
        }
    };
}

/// Private data accessors (keep these out of the header file)
macro_rules! spi_dv_in_progress {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_2
                .__get_dv_in_progress() as i32
        }
    };
}

macro_rules! spi_dv_pending {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_2
                .__get_dv_pending() as i32
        }
    };
}

macro_rules! spi_iu {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__get_iu() as i32
        }
    };
}

macro_rules! spi_max_iu {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__get_max_iu() as i32
        }
    };
}

macro_rules! spi_max_offset {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                as *mut spi_transport_attrs)).max_offset
        }
    };
}

macro_rules! spi_max_qas {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__get_max_qas() as i32
        }
    };
}

macro_rules! spi_max_width {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__get_max_width() as i32
        }
    };
}

macro_rules! spi_min_period {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                as *mut spi_transport_attrs)).min_period
        }
    };
}

/// accessor functions
macro_rules! spi_period {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                as *mut spi_transport_attrs)).period
        }
    };
}

macro_rules! spi_qas {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__get_qas() as i32
        }
    };
}

macro_rules! spi_signalling {
    ($h:expr) => {
        unsafe { (*((*$h).shost_data as *mut spi_host_attrs)).signalling }
    };
}

macro_rules! spi_support_dt {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_1
                .__get_support_dt() as i32
        }
    };
}

macro_rules! spi_support_ius {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                as *mut spi_transport_attrs)).support_ius
        }
    };
}

macro_rules! spi_support_qas {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                as *mut spi_transport_attrs)).support_qas
        }
    };
}

macro_rules! spi_support_sync {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_1
                .__get_support_sync() as i32
        }
    };
}

macro_rules! spi_support_wide {
    ($x:expr) => {
        unsafe {
            (*(core::ptr::addr_of_mut!((*$x).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_1
                .__get_support_wide() as i32
        }
    };
}

macro_rules! starget_printk {
    ($prefix:expr, $starget:expr, $fmt:expr) => {
        unsafe {
            dev_printk__3!($prefix, core::ptr::addr_of_mut!((*$starget).dev), $fmt);
        }
    };
}

macro_rules! starget_printk__2 {
    ($prefix:expr, $starget:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        unsafe {
            dev_printk!(
                $prefix,
                core::ptr::addr_of_mut!((*$starget).dev),
                $fmt,
                $__VA_ARGS____0,
                $__VA_ARGS____1
            );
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

macro_rules! to_scsi_device {
    ($d:expr) => {
        {
            let mut __v: *mut scsi_device;
            __v = unsafe {
                (((($d) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__5!() as isize)) as *mut ())
                    as *mut scsi_device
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
                    .wrapping_offset(-(offsetof!() as isize)) as *mut ())
                    as *mut scsi_target
            };
            __v
        }
    };
}

macro_rules! to_spi_internal {
    ($tmpl:expr) => {
        {
            let mut __v: *mut spi_internal;
            __v = unsafe {
                (((($tmpl) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__29!(spi_internal) as isize)) as *mut ())
                    as *mut spi_internal
            };
            __v
        }
    };
}

macro_rules! transport_class_to_shost {
    ($tc:expr) => {
        dev_to_shost(unsafe { (*$tc).parent })
    };
}

macro_rules! transport_class_to_starget {
    ($class_dev:expr) => {
        unsafe { to_scsi_target!((*$class_dev).parent) }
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

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static cpuinfo_op: seq_operations;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut kstat: kernel_stat;
    static mut blank_transport_template: scsi_transport_template;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __compiletime_assert_0();
    fn __compiletime_assert_1();
    fn __bad_size_call_parameter();
    fn __compiletime_assert_29();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn strlen(arg0: *const u8) -> u64;
    fn strncmp(arg0: *const u8, arg1: *const u8, arg2: u64) -> i32;
    fn simple_strtoul(arg0: *const u8, arg1: *mut *mut u8, arg2: u32) -> u64;
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn snprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn sysfs_chmod_file(arg0: *mut kobject, arg1: *const attribute, arg2: u16) -> i32;
    fn sysfs_update_group(arg0: *mut kobject, arg1: *const attribute_group) -> i32;
    fn _dev_printk(arg0: *const u8, arg1: *const device, arg2: *const u8, ...);
    fn _dev_info(arg0: *const device, arg1: *const u8, ...);
    fn device_for_each_child(
        arg0: *mut device,
        arg1: *mut (),
        arg2: Option<unsafe extern "C" fn(*mut device, *mut ()) -> i32>,
    ) -> i32;
    fn lock_system_sleep() -> u32;
    fn unlock_system_sleep(arg0: u32);
    fn sdev_prefix_printk(
        arg0: *const u8,
        arg1: *const scsi_device,
        arg2: *const u8,
        arg3: *const u8,
        ...
    );
    fn scsi_device_get(arg0: *mut scsi_device) -> i32;
    fn scsi_device_put(arg0: *mut scsi_device);
    fn scsi_device_set_state(arg0: *mut scsi_device, arg1: u32) -> i32;
    fn scsi_device_quiesce(arg0: *mut scsi_device) -> i32;
    fn scsi_target_quiesce(arg0: *mut scsi_target);
    fn scsi_target_resume(arg0: *mut scsi_target);
    fn scsi_is_sdev_device(arg0: *const device) -> i32;
    fn scsi_is_target_device(arg0: *const device) -> i32;
    fn scsi_execute_cmd(
        arg0: *mut scsi_device,
        arg1: *const u8,
        arg2: u32,
        arg3: *mut (),
        arg4: u32,
        arg5: i32,
        arg6: i32,
        arg7: *const scsi_exec_args,
    ) -> i32;
    fn scsi_autopm_get_device(arg0: *mut scsi_device) -> i32;
    fn scsi_autopm_put_device(arg0: *mut scsi_device);
    fn scsi_get_device_flags_keyed(
        arg0: *mut scsi_device,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
    ) -> u64;
    fn scsi_dev_info_list_add_keyed(
        arg0: i32,
        arg1: *mut u8,
        arg2: *mut u8,
        arg3: *mut u8,
        arg4: u64,
        arg5: u32,
    ) -> i32;
    fn scsi_dev_info_add_list(arg0: u32, arg1: *const u8) -> i32;
    fn scsi_dev_info_remove_list(arg0: u32) -> i32;
    fn scsi_is_host_device(arg0: *const device) -> i32;
    fn attribute_container_register(arg0: *mut attribute_container);
    fn attribute_container_unregister(arg0: *mut attribute_container) -> i32;
    fn transport_class_register(arg0: *mut transport_class) -> i32;
    fn anon_transport_class_register(arg0: *mut anon_transport_class);
    fn transport_class_unregister(arg0: *mut transport_class);
    fn anon_transport_class_unregister(arg0: *mut anon_transport_class);
    fn __compiletime_assert_669();
    fn __compiletime_assert_672();
    fn __compiletime_assert_675();
    fn __compiletime_assert_678();
}

unsafe extern "llvm-intrinsic" {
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

fn isdigit(c: i32) -> i32 {
    ((b'0' as i32) <= c && c <= (b'9' as i32)) as i32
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
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_0() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_1() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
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
struct io_bitmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits118U0,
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
    __slate_bits_0: __slate_bits::__SlateBits123U0,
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
struct perf_event {}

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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwlock {
    raw_lock: qrwlock,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_shm {
    shm_clist: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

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
struct tlbflush_unmap_batch {
    arch: arch_tlbflush_unmap_batch,
    flush_required: bool,
    writable: bool,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_spinlock {
    seqcount: seqcount,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqlock {
    seqcount: seqcount_spinlock,
    lock: spinlock,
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
struct __SlateRecord_uidgid_types_h_7 {
    val: u32,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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
struct audit_context {}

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
struct kmap_ctrl {}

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
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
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
struct rq {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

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
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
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
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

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
struct vm_struct {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct uprobe {}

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
    __slate_bits_0: __slate_bits::__SlateBits414U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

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
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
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
struct iovec {
    iov_base: *mut (),
    iov_len: u64,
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
struct kvec {
    iov_base: *mut (),
    iov_len: u64,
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
struct hlist_bl_node {
    next: *mut hlist_bl_node,
    pprev: *mut *mut hlist_bl_node,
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
struct folio_queue {}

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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
}

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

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
struct kmem_cache {}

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
struct mnt_idmap {}

// group exit in progress
fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word__3!()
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

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

fn rlimit(limit: u32) -> u64 {
    task_rlimit(get_current() as *const task_struct, limit)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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
struct tty_struct {}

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
struct tty_audit_buf {}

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
    __slate_bits_0: __slate_bits::__SlateBits586U0,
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
struct __SlateRecord_slab_h_532 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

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
struct fiemap_extent_info {}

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
struct poll_table_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct compat_robust_list_head {
    list: compat_robust_list,
    futex_offset: i32,
    list_op_pending: u32,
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
struct posix_acl {}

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
    __slate_bits_0: __slate_bits::__SlateBits656U0,
    vm_ops: *const vm_operations_struct,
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
struct io_uring_cmd {}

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

impl attribute_group {
    const ZERO: Self = Self {
        name: core::ptr::null(),
        __slate_anon_1: __SlateRecord_sysfs_h_107::ZERO,
        is_bin_visible: None,
        bin_size: None,
        __slate_anon_4: __SlateRecord_sysfs_h_118::ZERO,
        bin_attrs: core::ptr::null(),
    };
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
#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
    __slate_bits_0: __slate_bits::__SlateBits599U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
union __SlateRecord_sysfs_h_107 {
    is_visible: Option<unsafe extern "C" fn(*mut kobject, *mut attribute, i32) -> u16>,
    is_visible_const: Option<unsafe extern "C" fn(*mut kobject, *const attribute, i32) -> u16>,
}

impl __SlateRecord_sysfs_h_107 {
    const ZERO: Self = Self {
        is_visible: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_sysfs_h_118 {
    attrs: *mut *mut attribute,
    attrs_const: *const *const attribute,
}

impl __SlateRecord_sysfs_h_118 {
    const ZERO: Self = Self {
        attrs: core::ptr::null_mut(),
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
struct pm_message {
    event: i32,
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
struct pm_subsys_data {
    lock: spinlock,
    refcount: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_info {
    power_state: pm_message,
    __slate_bits_0: __slate_bits::__SlateBits712U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits712U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits712U2,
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
    __slate_bits_3: __slate_bits::__SlateBits712U3,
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
struct wake_irq {}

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
struct dev_pm_qos {}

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
    __slate_bits_0: __slate_bits::__SlateBits709U0,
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
struct disk_stats {}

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
union __SlateRecord_blk_types_h_239 {
    bi_cookie: u32,
    __bi_nr_segments: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_gq {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_alloc_cache {}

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
struct timer_rand_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {}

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
struct blk_mq_ctx {}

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
struct uid_gid_map {
    __slate_anon_0: __SlateRecord_user_namespace_h_26,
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
struct cgroup_taskset {}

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
struct swap_cluster_info {}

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
struct swap_ops {}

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
    __slate_bits_0: __slate_bits::__SlateBits826U0,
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
struct bsg_device {}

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
    __slate_bits_0: __slate_bits::__SlateBits554U0,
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
struct scsi_device_handler {}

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

impl scsi_sense_hdr {
    const ZERO: Self = Self {
        response_code: 0u8,
        sense_key: 0u8,
        asc: 0u8,
        ascq: 0u8,
        byte4: 0u8,
        byte5: 0u8,
        byte6: 0u8,
        additional_length: 0u8,
    };
}

fn scsi_sense_valid(sshdr: *const scsi_sense_hdr) -> bool {
    if ::slate_support::opaque_is_null(sshdr) {
        return false;
    }
    (unsafe { (*sshdr).response_code as i32 }) & 0x70 == 0x70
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

fn req_op(req: &request) -> u32 {
    (*req).cmd_flags & REQ_OP_MASK!()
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
struct __SlateRecord_scsi_transport_spi_c_151 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_161 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_378_12 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_379_12 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_380_12 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_381 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_381_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_381_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_381_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_381_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_381_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_8 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_9 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_10 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_11 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_382_12 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_383 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_383_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_383_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_383_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_383_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_383_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_384 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_384_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_384_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_384_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_384_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_384_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_385 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_385_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_385_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_385_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_385_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_385_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_386 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_386_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_386_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_386_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_386_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_386_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_387 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_387_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_387_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_387_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_387_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_387_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_409 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_409_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_409_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_409_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_409_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_409_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_520 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_520_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_520_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_520_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_520_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_520_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_554 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_554_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_554_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_554_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_554_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_554_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_587 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_587_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_587_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_587_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_587_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_587_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_599 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_599_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_599_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_599_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_599_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_599_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_610 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_610_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_610_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_610_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_610_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_610_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_queue_data {
    rq: *mut request,
    last: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_1294 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_1328 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_1336 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_HIGH_BIT: u32 = 5;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_CPU_UNBOUND: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const REQ_OP_DRV_IN: u32 = 34;

const REQ_OP_DRV_OUT: u32 = 35;

const __REQ_FAILFAST_DEV: u32 = 8;

const __REQ_FAILFAST_TRANSPORT: u32 = 9;

const __REQ_FAILFAST_DRIVER: u32 = 10;

const SAM_STAT_CHECK_CONDITION: u32 = 2;

const EXTENDED_MESSAGE: u32 = 1;

const SIMPLE_QUEUE_TAG: u32 = 32;

const BLK_MQ_REQ_PM: u32 = 4;

const SDEV_DEL: u32 = 4;

const SDEV_QUIESCE: u32 = 5;

const SDEV_OFFLINE: u32 = 6;

const SDEV_TRANSPORT_OFFLINE: u32 = 7;

const SCSI_DEVINFO_SPI: u32 = 1;

const SPI_SIGNAL_UNKNOWN: u32 = 1;

const SPI_SIGNAL_SE: u32 = 2;

const SPI_SIGNAL_LVD: u32 = 3;

const SPI_SIGNAL_HVD: u32 = 4;

const SPI_BLIST_NOIUS: u32 = 1;

const SPI_COMPARE_SUCCESS: u32 = 0;

const SPI_COMPARE_FAILURE: u32 = 1;

const SPI_COMPARE_SKIP_TEST: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits554U0 {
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
    pub struct __SlateBits586U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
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
    pub struct __SlateBits656U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits826U0 {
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
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits712U0 {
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
    pub struct __SlateBits709U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits712U1 {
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
    pub struct __SlateBits712U2 {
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
    pub struct __SlateBits712U3 {
        #[bits(1)]
        pub detach_power_off: bool,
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
    pub struct __SlateBits118U0 {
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
    pub struct __SlateBits599U0 {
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
    pub struct __SlateBits414U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits879U0 {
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
    pub struct __SlateBits877U0 {
        pub bytes: [u8; 8],
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits885U0 {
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
    pub struct __SlateBits878U0 {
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
    pub struct __SlateBits887U0 {
        #[bits(1)]
        pub create_work_queue: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits899U0 {
        #[bits(1)]
        pub show_period: u64,
        #[bits(1)]
        pub show_offset: u64,
        #[bits(1)]
        pub show_width: u64,
        #[bits(1)]
        pub show_iu: u64,
        #[bits(1)]
        pub show_dt: u64,
        #[bits(1)]
        pub show_qas: u64,
        #[bits(1)]
        pub show_wr_flow: u64,
        #[bits(1)]
        pub show_rd_strm: u64,
        #[bits(1)]
        pub show_rti: u64,
        #[bits(1)]
        pub show_pcomp_en: u64,
        #[bits(1)]
        pub show_hold_mcs: u64,
        #[bits(5, access = na)]
        pub __slate_pad_11: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits896U0 {
        #[bits(1)]
        pub width: u32,
        #[bits(1)]
        pub max_width: u32,
        #[bits(1)]
        pub iu: u32,
        #[bits(1)]
        pub max_iu: u32,
        #[bits(1)]
        pub dt: u32,
        #[bits(1)]
        pub qas: u32,
        #[bits(1)]
        pub max_qas: u32,
        #[bits(1)]
        pub wr_flow: u32,
        #[bits(1)]
        pub rd_strm: u32,
        #[bits(1)]
        pub rti: u32,
        #[bits(1)]
        pub pcomp_en: u32,
        #[bits(1)]
        pub hold_mcs: u32,
        #[bits(1)]
        pub initial_dv: u32,
        #[bits(3, access = na)]
        pub __slate_pad_13: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits896U1 {
        #[bits(1)]
        pub support_sync: u32,
        #[bits(1)]
        pub support_wide: u32,
        #[bits(1)]
        pub support_dt: u32,
        #[bits(5, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits896U2 {
        #[bits(1)]
        pub dv_pending: u32,
        #[bits(1)]
        pub dv_in_progress: u32,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
}

impl __slate_bits::__SlateBits118U0 {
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

impl __slate_bits::__SlateBits877U0 {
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
    __slate_bits_0: __slate_bits::__SlateBits877U0,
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
    __slate_bits_0: __slate_bits::__SlateBits879U0,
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
struct scsi_failure {
    result: i32,
    sense: u8,
    asc: u8,
    ascq: u8,
    allowed: i8,
    retries: i8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_failures {
    total_allowed: i32,
    total_retries: i32,
    failure_definitions: *mut scsi_failure,
}

impl scsi_failures {
    const ZERO: Self = Self {
        total_allowed: 0i32,
        total_retries: 0i32,
        failure_definitions: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_exec_args {
    sense: *mut u8,
    sense_len: u32,
    sshdr: *mut scsi_sense_hdr,
    req_flags: u32,
    scmd_flags: i32,
    resid: *mut i32,
    failures: *mut scsi_failures,
}

impl scsi_exec_args {
    const ZERO: Self = Self {
        sense: core::ptr::null_mut(),
        sense_len: 0u32,
        sshdr: core::ptr::null_mut(),
        req_flags: 0u32,
        scmd_flags: 0i32,
        resid: core::ptr::null_mut(),
        failures: core::ptr::null_mut(),
    };
}

fn scsi_device_online(sdev: *mut scsi_device) -> i32 {
    ((unsafe { (*sdev).sdev_state }) != SDEV_OFFLINE
        && (unsafe { (*sdev).sdev_state }) != SDEV_TRANSPORT_OFFLINE
        && (unsafe { (*sdev).sdev_state }) != SDEV_DEL) as i32
}

fn scsi_device_sync(sdev: *mut scsi_device) -> i32 {
    unsafe { (*sdev).__slate_bits_0.__get_sdtr() as i32 }
}

fn scsi_device_wide(sdev: *mut scsi_device) -> i32 {
    unsafe { (*sdev).__slate_bits_0.__get_wdtr() as i32 }
}

fn scsi_device_dt(sdev: *mut scsi_device) -> i32 {
    unsafe { (*sdev).__slate_bits_0.__get_ppr() as i32 }
}

fn scsi_device_dt_only(sdev: *mut scsi_device) -> i32 {
    if (unsafe { (*sdev).inquiry_len as i32 }) < 57 {
        return 0;
    }
    ((unsafe { *(*sdev).inquiry.wrapping_offset(56 as isize) as i32 }) & 0x0c == 0x04)
        as i32
}

fn scsi_device_ius(sdev: *mut scsi_device) -> i32 {
    if (unsafe { (*sdev).inquiry_len as i32 }) < 57 {
        return 0;
    }
    (unsafe { *(*sdev).inquiry.wrapping_offset(56 as isize) as i32 }) & 0x01
}

fn scsi_device_qas(sdev: *mut scsi_device) -> i32 {
    if (unsafe { (*sdev).inquiry_len as i32 }) < 57 {
        return 0;
    }
    (unsafe { *(*sdev).inquiry.wrapping_offset(56 as isize) as i32 }) & 0x02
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
    __slate_bits_0: __slate_bits::__SlateBits885U0,
    max_host_blocked: u32,
    shost_groups: *mut *const attribute_group,
    sdev_groups: *mut *const attribute_group,
    vendor_id: u64,
}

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
    __slate_bits_0: __slate_bits::__SlateBits878U0,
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

fn dev_to_shost(mut dev: *mut device) -> *mut Scsi_Host {
    while (unsafe { scsi_is_host_device(dev as *const device) }) == 0 {
        if ::slate_support::opaque_is_null(unsafe { (*dev).parent }) {
            return core::ptr::null_mut::<Scsi_Host>();
        }
        dev = unsafe { (*dev).parent };
    }
    container_of__2!(dev, Scsi_Host)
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

#[repr(C)]
#[derive(Clone, Copy)]
struct attribute_container {
    node: list_head,
    containers: klist,
    class: *mut class,
    grp: *const attribute_group,
    attrs: *mut *mut device_attribute,
    r#match: Option<unsafe extern "C" fn(*mut attribute_container, *mut device) -> i32>,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct transport_class {
    class: class,
    setup: Option<unsafe extern "C" fn(*mut transport_container, *mut device, *mut device) -> i32>,
    configure: Option<unsafe extern "C" fn(*mut transport_container, *mut device, *mut device) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut transport_container, *mut device, *mut device) -> i32>,
}

impl transport_class {
    const ZERO: Self = Self {
        class: class::ZERO,
        setup: None,
        configure: None,
        remove: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct anon_transport_class {
    tclass: transport_class,
    container: attribute_container,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct transport_container {
    ac: attribute_container,
    statistics: *const attribute_group,
    encryption: *const attribute_group,
}

fn transport_container_register(tc: *mut transport_container) {
    unsafe { attribute_container_register(core::ptr::addr_of_mut!((*tc).ac)) };
}

fn transport_container_unregister(tc: *mut transport_container) {
    if (unsafe {
        unlikely__2!(attribute_container_unregister(core::ptr::addr_of_mut!((*tc).ac)))
    }) != 0 {
        unsafe {
            core::arch::asm!(
                "664: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 664b - ., 3; .popsection\n# {0}",
                const 664i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_transport_container_unregister_0,
                sym __slate_asm_string_transport_container_unregister_1,
                const 99i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_transport_template {
    host_attrs: transport_container,
    target_attrs: transport_container,
    device_attrs: transport_container,
    user_scan: Option<unsafe extern "C" fn(*mut Scsi_Host, u32, u32, u64) -> i32>,
    device_size: i32,
    device_private_offset: i32,
    target_size: i32,
    target_private_offset: i32,
    host_size: i32,
    __slate_bits_0: __slate_bits::__SlateBits887U0,
    eh_strategy_handler: Option<unsafe extern "C" fn(*mut Scsi_Host)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spi_transport_attrs {
    period: i32,
    min_period: i32,
    offset: i32,
    max_offset: i32,
    __slate_bits_0: __slate_bits::__SlateBits896U0,
    flags: u64,
    __slate_bits_1: __slate_bits::__SlateBits896U1,
    support_dt_only: u32,
    support_ius: u32,
    support_qas: u32,
    __slate_bits_2: __slate_bits::__SlateBits896U2,
    dv_mutex: mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spi_host_attrs {
    signalling: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spi_function_template {
    get_period: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_period: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_offset: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_offset: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_width: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_width: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_iu: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_iu: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_dt: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_dt: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_qas: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_qas: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_wr_flow: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_wr_flow: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_rd_strm: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_rd_strm: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_rti: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_rti: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_pcomp_en: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_pcomp_en: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_hold_mcs: Option<unsafe extern "C" fn(*mut scsi_target)>,
    set_hold_mcs: Option<unsafe extern "C" fn(*mut scsi_target, i32)>,
    get_signalling: Option<unsafe extern "C" fn(*mut Scsi_Host)>,
    set_signalling: Option<unsafe extern "C" fn(*mut Scsi_Host, u32)>,
    deny_binding: Option<unsafe extern "C" fn(*mut scsi_target) -> i32>,
    __slate_bits_0: __slate_bits::__SlateBits899U0,
}

// increase this if you add attributes
// Increase this if you add "always
// on" attributes
// Our blacklist flags
/// blacklist table, modelled on scsi_devinfo.c
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_45 {
    vendor: *mut u8,
    model: *mut u8,
    flags: u64,
}

#[unsafe(link_section = ".init.data")]
static mut spi_static_device_list: __SlateAlign16<[__SlateRecord_scsi_transport_spi_c_45; 3]> = __SlateAlign16(
    [
        __SlateRecord_scsi_transport_spi_c_45 {
            vendor: c"HP".as_ptr() as *mut u8,
            model: c"Ultrium 3-SCSI".as_ptr() as *mut u8,
            flags: SPI_BLIST_NOIUS as u64,
        },
        __SlateRecord_scsi_transport_spi_c_45 {
            vendor: c"IBM".as_ptr() as *mut u8,
            model: c"ULTRIUM-TD3".as_ptr() as *mut u8,
            flags: SPI_BLIST_NOIUS as u64,
        },
        __SlateRecord_scsi_transport_spi_c_45 {
            vendor: core::ptr::null_mut::<u8>(),
            model: core::ptr::null_mut::<u8>(),
            flags: 0u64,
        },
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct spi_internal {
    t: scsi_transport_template,
    f: *mut spi_function_template,
}

/// The PPR values 0-6 are reserved, fill them in when
/// the committee defines them
/// 0x00
/// 0x01
/// 0x02
/// 0x03
/// 0x04
/// 0x05
/// 0x06
/// 0x07
/// 0x08
/// 0x09
/// 0x0a
/// 0x0b
/// 0x0c
static ppr_to_ps: __SlateAlign16<[i32; 13]> = __SlateAlign16(
    [
        -1i32, -1i32, -1i32, -1i32, -1i32, -1i32, -1i32, 3125i32, 6250i32, 12500i32,
        25000i32, 30300i32, 50000i32,
    ],
);

fn sprint_frac(dest: *mut u8, value: i32, mut denom: i32) -> i32 {
    let mut frac: i32 = value % denom;
    let mut result: i32 = unsafe {
        sprintf(dest, c"%d".as_ptr() as *const u8, value / denom)
    };
    if frac == 0 {
        return result;
    }
    let __v0: i32 = result;
    result = __v0.wrapping_add(1);
    unsafe {
        *dest.wrapping_offset(__v0 as isize) = b'.';
    }
    loop {
        denom /= 10;
        unsafe {
            sprintf(
                dest.wrapping_offset(result as isize),
                c"%d".as_ptr() as *const u8,
                frac / denom,
            )
        };
        result = result.wrapping_add(1);
        frac %= denom;
        if frac == 0 {
            break;
        }
    }
    let __v2: i32 = result;
    result = __v2.wrapping_add(1);
    unsafe {
        *dest.wrapping_offset(__v2 as isize) = b'\0';
    }
    result
}

fn spi_execute(
    sdev: *mut scsi_device,
    cmd: *const (),
    op: u32,
    buffer: *mut (),
    bufflen: u32,
    sshdr: *mut scsi_sense_hdr,
) -> i32 {
    let opf: u32 = op | REQ_FAILFAST_DEV!() | REQ_FAILFAST_TRANSPORT!()
        | REQ_FAILFAST_DRIVER!();
    let mut failure_defs: __SlateAlign16<[scsi_failure; 2]> = __SlateAlign16(
        [
            {
                let mut __t0: scsi_failure = unsafe { core::mem::zeroed() };
                __t0.result = SAM_STAT_CHECK_CONDITION as i32;
                __t0.sense = UNIT_ATTENTION as u8;
                __t0.asc = SCMD_FAILURE_ASC_ANY as u8;
                __t0.ascq = SCMD_FAILURE_ASCQ_ANY as u8;
                __t0.allowed = DV_RETRIES as i8;
                __t0
            },
            {
                let mut __t1: scsi_failure = unsafe { core::mem::zeroed() };
                __t1
            },
        ],
    );
    let mut failures: scsi_failures = scsi_failures {
        failure_definitions: failure_defs.0.as_mut_ptr(),
        ..scsi_failures::ZERO
    };
    let mut exec_args: scsi_exec_args = scsi_exec_args {
        sshdr: sshdr,
        req_flags: BLK_MQ_REQ_PM,
        failures: core::ptr::addr_of_mut!(failures),
        ..scsi_exec_args::ZERO
    }; // bypass the SDEV_QUIESCE state with BLK_MQ_REQ_PM
    unsafe {
        scsi_execute_cmd(
            sdev,
            cmd as *const u8,
            opf,
            buffer,
            bufflen,
            DV_TIMEOUT!(),
            1i32,
            core::ptr::addr_of!(exec_args),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_scsi_transport_spi_c_137 {
    value: u32,
    name: *mut u8,
}

static mut signal_types: __SlateAlign16<[__SlateRecord_scsi_transport_spi_c_137; 4]> = __SlateAlign16(
    [
        __SlateRecord_scsi_transport_spi_c_137 {
            value: SPI_SIGNAL_UNKNOWN,
            name: c"unknown".as_ptr() as *mut u8,
        },
        __SlateRecord_scsi_transport_spi_c_137 {
            value: SPI_SIGNAL_SE,
            name: c"SE".as_ptr() as *mut u8,
        },
        __SlateRecord_scsi_transport_spi_c_137 {
            value: SPI_SIGNAL_LVD,
            name: c"LVD".as_ptr() as *mut u8,
        },
        __SlateRecord_scsi_transport_spi_c_137 {
            value: SPI_SIGNAL_HVD,
            name: c"HVD".as_ptr() as *mut u8,
        },
    ],
);

fn spi_signal_to_string(r#type: u32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__3!() {
        if r#type == unsafe { signal_types.0[i as usize].value } {
            return unsafe { signal_types.0[i as usize].name as *const u8 };
        }
        i = i.wrapping_add(1);
    }
    core::ptr::null::<u8>()
}

fn spi_signal_to_value(name: *const u8) -> u32 {
    let mut i: i32 = 0;
    let mut len: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE!() {
        len = unsafe { strlen(signal_types.0[i as usize].name as *const u8) as i32 };
        if (unsafe {
            strncmp(name, signal_types.0[i as usize].name as *const u8, len as u64)
        }) == 0
            && ((unsafe { *name.wrapping_offset(len as isize) as i32 }) == (b'\n' as i32)
                || (unsafe { *name.wrapping_offset(len as isize) as i32 })
                    == (b'\0' as i32)) {
            return unsafe { signal_types.0[i as usize].value };
        }
        i = i.wrapping_add(1);
    }
    SPI_SIGNAL_UNKNOWN
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_host_setup")]
extern "C" fn spi_host_setup(
    tc: *mut transport_container,
    dev: *mut device,
    cdev: *mut device,
) -> i32 {
    let shost: *mut Scsi_Host = dev_to_shost(dev);
    unsafe {
        (*((*shost).shost_data as *mut spi_host_attrs)).signalling = SPI_SIGNAL_UNKNOWN;
    }
    0
}

static mut spi_host_class: transport_class = transport_class {
    class: class {
        name: c"spi_host".as_ptr() as *const u8,
        ..class::ZERO
    },
    setup: Some(spi_host_setup),
    configure: Some(spi_host_configure),
    remove: None,
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_host_match")]
extern "C" fn spi_host_match(cont: *mut attribute_container, dev: *mut device) -> i32 {
    let mut shost: *mut Scsi_Host = core::ptr::null_mut();
    if (unsafe { scsi_is_host_device(dev as *const device) }) == 0 {
        return 0;
    }
    shost = dev_to_shost(dev);
    if ::slate_support::opaque_is_null(unsafe { (*shost).transportt })
        || unsafe {
            (*(*shost).transportt).host_attrs.ac.class
                != core::ptr::addr_of_mut!(spi_host_class.class)
        } {
        return 0;
    }
    ((unsafe { core::ptr::addr_of_mut!((*(*shost).transportt).host_attrs.ac) }) == cont)
        as i32
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_device_configure")]
extern "C" fn spi_device_configure(
    tc: *mut transport_container,
    dev: *mut device,
    cdev: *mut device,
) -> i32 {
    let sdev: *mut scsi_device = to_scsi_device!(dev);
    let starget: *mut scsi_target = unsafe { (*sdev).sdev_target };
    let mut bflags: u64 = 0;
    bflags = unsafe {
        scsi_get_device_flags_keyed(
            sdev,
            (*sdev).inquiry.wrapping_offset(8 as isize) as *const u8,
            (*sdev).inquiry.wrapping_offset(16 as isize) as *const u8,
            SCSI_DEVINFO_SPI,
        )
    };
    // Populate the target capability fields with the values
    // gleaned from the device inquiry
    let __t0 = scsi_device_sync(sdev) as u32;
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_1
            .__set_support_sync(__t0)
    };
    let __t1 = scsi_device_wide(sdev) as u32;
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_1
            .__set_support_wide(__t1)
    };
    let __t2 = scsi_device_dt(sdev) as u32;
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_1
            .__set_support_dt(__t2)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).support_dt_only = scsi_device_dt_only(sdev)
            as u32;
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).support_ius = scsi_device_ius(sdev) as u32;
    }
    if bflags & (SPI_BLIST_NOIUS as u64) != 0 {
        dev_info__3!(
            dev,
            c"Information Units disabled by blacklist\n".as_ptr() as *mut u8
        );
        unsafe {
            (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).support_ius = 0;
        }
    }
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).support_qas = scsi_device_qas(sdev) as u32;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_setup_transport_attrs")]
extern "C" fn spi_setup_transport_attrs(
    tc: *mut transport_container,
    dev: *mut device,
    cdev: *mut device,
) -> i32 {
    let starget: *mut scsi_target = to_scsi_target!(dev);
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).period = -1;
    } // illegal value
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).min_period = 0;
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).offset = 0;
    } // async
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
            as *mut spi_transport_attrs)).max_offset = 255;
    }
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_width(0u32)
    }; // narrow
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_max_width(1u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_iu(0u32)
    }; // no IU
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_max_iu(1u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_dt(0u32)
    }; // ST
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_qas(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_max_qas(1u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_wr_flow(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_rd_strm(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_rti(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_pcomp_en(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_hold_mcs(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_2
            .__set_dv_pending(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_2
            .__set_dv_in_progress(0u32)
    };
    unsafe {
        (*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_0
            .__set_initial_dv(0u32)
    };
    __mutex_init(
        unsafe {
            core::ptr::addr_of_mut!((*(core::ptr::addr_of_mut!((*starget).starget_data)
                as *mut spi_transport_attrs)).dv_mutex)
        },
        c"&spi_dv_mutex(starget)".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key__264),
    );
    0
}

static mut __key__264: lock_class_key = lock_class_key::ZERO;

/// The Parallel SCSI Tranport Attributes:
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_offset")]
extern "C" fn show_spi_transport_offset(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_offset }) != None {
        unsafe { (*(*i).f).get_offset.unwrap()(starget) };
    }
    unsafe { snprintf(buf, 20u64, c"%d\n".as_ptr() as *const u8, (*tp).offset) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_offset")]
extern "C" fn store_spi_transport_offset(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).set_offset }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    if val > unsafe { (*tp).max_offset } {
        val = unsafe { (*tp).max_offset };
    }
    unsafe { (*(*i).f).set_offset.unwrap()(starget, val) };
    count as i64
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_max_offset")]
extern "C" fn show_spi_transport_max_offset(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    unsafe {
        snprintf(buf, 20u64, c"%d\n".as_ptr() as *const u8, (*tp).max_offset) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_max_offset")]
extern "C" fn store_spi_transport_max_offset(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe {
        (*tp).max_offset = val;
    }
    count as i64
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_spi_dv_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_schedule_dv_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_display_xfer_agreement: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_populate_width_msg: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_populate_sync_msg: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_populate_ppr_msg: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_populate_tag_msg: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_print_msg: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_attach_transport: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_spi_release_transport: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section\t\".initcall6.init\", \"a\"\t\t\n__initcall__kmod_scsi_transport_spi__693_1640_spi_transport_init6:\t\t\t\n.long\t{10} - .\t\n.previous\t\t\t\t\t\n",
    sym spi_dv_device,
    sym spi_schedule_dv_device,
    sym spi_display_xfer_agreement,
    sym spi_populate_width_msg,
    sym spi_populate_sync_msg,
    sym spi_populate_ppr_msg,
    sym spi_populate_tag_msg,
    sym spi_print_msg,
    sym spi_attach_transport,
    sym spi_release_transport,
    sym spi_transport_init,
    options(att_syntax),
);

static mut dev_attr_max_offset: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"max_offset".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_max_offset),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_max_offset),
    },
};

static mut dev_attr_offset: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"offset".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_7>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_8>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_9>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_10>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_11>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_378_12>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_offset),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_offset),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_width")]
extern "C" fn show_spi_transport_width(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_width }) != None {
        unsafe { (*(*i).f).get_width.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_width() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_width")]
extern "C" fn store_spi_transport_width(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).set_width }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    if val > unsafe { (*tp).__slate_bits_0.__get_max_width() as i32 } {
        val = unsafe { (*tp).__slate_bits_0.__get_max_width() as i32 };
    }
    unsafe { (*(*i).f).set_width.unwrap()(starget, val) };
    count as i64
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_max_width")]
extern "C" fn show_spi_transport_max_width(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_max_width() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_max_width")]
extern "C" fn store_spi_transport_max_width(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*tp).__slate_bits_0.__set_max_width(val as u32) };
    count as i64
}

static mut dev_attr_max_width: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"max_width".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_max_width),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_max_width),
    },
};

static mut dev_attr_width: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"width".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_7>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_8>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_9>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_10>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_11>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_379_12>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_width),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_width),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_iu")]
extern "C" fn show_spi_transport_iu(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_iu }) != None {
        unsafe { (*(*i).f).get_iu.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_iu() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_iu")]
extern "C" fn store_spi_transport_iu(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).set_iu }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    if val > unsafe { (*tp).__slate_bits_0.__get_max_iu() as i32 } {
        val = unsafe { (*tp).__slate_bits_0.__get_max_iu() as i32 };
    }
    unsafe { (*(*i).f).set_iu.unwrap()(starget, val) };
    count as i64
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_max_iu")]
extern "C" fn show_spi_transport_max_iu(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_max_iu() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_max_iu")]
extern "C" fn store_spi_transport_max_iu(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*tp).__slate_bits_0.__set_max_iu(val as u32) };
    count as i64
}

static mut dev_attr_max_iu: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"max_iu".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_max_iu),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_max_iu),
    },
};

static mut dev_attr_iu: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"iu".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_7>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_8>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_9>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_10>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_11>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_380_12>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_iu),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_iu),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_dt")]
extern "C" fn show_spi_transport_dt(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_dt }) != None {
        unsafe { (*(*i).f).get_dt.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_dt() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_dt")]
extern "C" fn store_spi_transport_dt(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).set_dt }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*(*i).f).set_dt.unwrap()(starget, val) };
    count as i64
}

static mut dev_attr_dt: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"dt".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_381>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_381_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_381_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_381_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_381_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_381_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_dt),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_dt),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_qas")]
extern "C" fn show_spi_transport_qas(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_qas }) != None {
        unsafe { (*(*i).f).get_qas.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_qas() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_qas")]
extern "C" fn store_spi_transport_qas(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).set_qas }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    if val > unsafe { (*tp).__slate_bits_0.__get_max_qas() as i32 } {
        val = unsafe { (*tp).__slate_bits_0.__get_max_qas() as i32 };
    }
    unsafe { (*(*i).f).set_qas.unwrap()(starget, val) };
    count as i64
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_max_qas")]
extern "C" fn show_spi_transport_max_qas(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_max_qas() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_max_qas")]
extern "C" fn store_spi_transport_max_qas(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*tp).__slate_bits_0.__set_max_qas(val as u32) };
    count as i64
}

static mut dev_attr_max_qas: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"max_qas".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_max_qas),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_max_qas),
    },
};

static mut dev_attr_qas: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"qas".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_7>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_8>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_9>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_10>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_11>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_382_12>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_qas),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_qas),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_wr_flow")]
extern "C" fn show_spi_transport_wr_flow(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_wr_flow }) != None {
        unsafe { (*(*i).f).get_wr_flow.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_wr_flow() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_wr_flow")]
extern "C" fn store_spi_transport_wr_flow(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).set_wr_flow }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*(*i).f).set_wr_flow.unwrap()(starget, val) };
    count as i64
}

static mut dev_attr_wr_flow: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"wr_flow".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_383>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_383_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_383_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_383_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_383_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_383_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_wr_flow),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_wr_flow),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_rd_strm")]
extern "C" fn show_spi_transport_rd_strm(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_rd_strm }) != None {
        unsafe { (*(*i).f).get_rd_strm.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_rd_strm() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_rd_strm")]
extern "C" fn store_spi_transport_rd_strm(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).set_rd_strm }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*(*i).f).set_rd_strm.unwrap()(starget, val) };
    count as i64
}

static mut dev_attr_rd_strm: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"rd_strm".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_384>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_384_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_384_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_384_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_384_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_384_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_rd_strm),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_rd_strm),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_rti")]
extern "C" fn show_spi_transport_rti(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_rti }) != None {
        unsafe { (*(*i).f).get_rti.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_rti() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_rti")]
extern "C" fn store_spi_transport_rti(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).set_rti }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*(*i).f).set_rti.unwrap()(starget, val) };
    count as i64
}

static mut dev_attr_rti: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"rti".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_385>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_385_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_385_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_385_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_385_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_385_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_rti),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_rti),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_pcomp_en")]
extern "C" fn show_spi_transport_pcomp_en(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_pcomp_en }) != None {
        unsafe { (*(*i).f).get_pcomp_en.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_pcomp_en() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_pcomp_en")]
extern "C" fn store_spi_transport_pcomp_en(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).set_pcomp_en }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*(*i).f).set_pcomp_en.unwrap()(starget, val) };
    count as i64
}

static mut dev_attr_pcomp_en: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"pcomp_en".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_386>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_386_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_386_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_386_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_386_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_386_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_pcomp_en),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_pcomp_en),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_hold_mcs")]
extern "C" fn show_spi_transport_hold_mcs(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_hold_mcs }) != None {
        unsafe { (*(*i).f).get_hold_mcs.unwrap()(starget) };
    }
    unsafe {
        snprintf(
            buf,
            20u64,
            c"%d\n".as_ptr() as *const u8,
            (*tp).__slate_bits_0.__get_hold_mcs() as i32,
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_hold_mcs")]
extern "C" fn store_spi_transport_hold_mcs(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let mut val: i32 = 0;
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).set_hold_mcs }) == None {
        return -22;
    }
    val = unsafe { simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32 };
    unsafe { (*(*i).f).set_hold_mcs.unwrap()(starget, val) };
    count as i64
}

static mut dev_attr_hold_mcs: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"hold_mcs".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_387>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_387_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_387_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_387_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_387_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_387_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_hold_mcs),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_hold_mcs),
    },
};

/// we only care about the first child device that's a real SCSI device
/// so we return 1 to terminate the iteration when we find it
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.child_iter")]
extern "C" fn child_iter(dev: *mut device, data: *mut ()) -> i32 {
    if (unsafe { scsi_is_sdev_device(dev as *const device) }) == 0 {
        return 0;
    }
    spi_dv_device(to_scsi_device!(dev));
    1
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_revalidate")]
extern "C" fn store_spi_revalidate(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    unsafe {
        device_for_each_child(
            core::ptr::addr_of_mut!((*starget).dev),
            core::ptr::null_mut::<()>(),
            Some(child_iter),
        )
    };
    count as i64
}

static mut dev_attr_revalidate: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"revalidate".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_409>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_409_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_409_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_409_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_409_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_409_6>() as i32,
            )
            .wrapping_add(0o0200i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: None,
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_revalidate),
    },
};

/// Translate the period into ns according to the current spec
/// for SDTR/PPR messages
fn period_to_str(buf: *mut u8, period: i32) -> i32 {
    let mut len: i32 = 0;
    let mut picosec: i32 = 0;
    if period < 0 || period > 0xff {
        picosec = -1;
    } else {
        if period <= SPI_STATIC_PPR {
            picosec = ppr_to_ps.0[period as usize];
        } else {
            picosec = period.wrapping_mul(4000);
        }
    }
    if picosec == -1 {
        len = unsafe { sprintf(buf, c"reserved".as_ptr() as *const u8) };
    } else {
        len = sprint_frac(buf, picosec, 1000i32);
    }
    len
}

fn show_spi_transport_period_helper(buf: *mut u8, period: i32) -> i64 {
    let mut len: i32 = period_to_str(buf, period);
    let __v0: i32 = len;
    len = __v0.wrapping_add(1);
    unsafe {
        *buf.wrapping_offset(__v0 as isize) = b'\n';
        *buf.wrapping_offset(len as isize) = b'\0';
    }
    len as i64
}

fn store_spi_transport_period_helper(
    dev: *mut device,
    buf: *const u8,
    count: u64,
    periodp: *mut i32,
) -> i64 {
    let mut picosec: i32 = 0;
    let mut period: i32 = -1;
    let mut endp: *mut u8 = core::ptr::null_mut();
    picosec = unsafe {
        simple_strtoul(buf, core::ptr::addr_of_mut!(endp), 10u32).wrapping_mul(1000)
            as i32
    };
    if (unsafe { *endp as i32 }) == (b'.' as i32) {
        let mut mult: i32 = 100;
        loop {
            endp = endp.wrapping_offset(1 as isize);
            if isdigit(unsafe { *endp as i32 }) == 0 {
                break;
            }
            picosec = picosec
                .wrapping_add(
                    unsafe {
                        (*endp as i32).wrapping_sub(b'0' as i32).wrapping_mul(mult)
                    },
                );
            mult /= 10;
            if mult <= 0 {
                break;
            }
        }
    }
    for j in 0..(SPI_STATIC_PPR + 1) {
        if ppr_to_ps.0[j as usize] < picosec {
            continue;
        }
        period = j;
        break;
    }
    if period == -1 {
        period = picosec / 4000;
    }
    if period > 0xff {
        period = 0xff;
    }
    unsafe {
        *periodp = period;
    }
    count as i64
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_period")]
extern "C" fn show_spi_transport_period(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(dev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).get_period }) != None {
        unsafe { (*(*i).f).get_period.unwrap()(starget) };
    }
    show_spi_transport_period_helper(buf, unsafe { (*tp).period })
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_period")]
extern "C" fn store_spi_transport_period(
    cdev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(cdev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    let mut period: i32 = 0;
    let mut retval: i32 = 0;
    if (unsafe { (*(*i).f).set_period }) == None {
        return EINVAL.wrapping_neg() as i64;
    }
    retval = store_spi_transport_period_helper(
        cdev,
        buf,
        count,
        core::ptr::addr_of_mut!(period),
    ) as i32;
    if period < unsafe { (*tp).min_period } {
        period = unsafe { (*tp).min_period };
    }
    unsafe { (*(*i).f).set_period.unwrap()(starget, period) };
    retval as i64
}

static mut dev_attr_period: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"period".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_520>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_520_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_520_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_520_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_520_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_520_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_period),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_period),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_transport_min_period")]
extern "C" fn show_spi_transport_min_period(
    cdev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(cdev);
    let shost: *mut Scsi_Host = dev_to_shost(unsafe { (*starget).dev.parent });
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*(*i).f).set_period }) == None {
        return EINVAL.wrapping_neg() as i64;
    }
    show_spi_transport_period_helper(buf, unsafe { (*tp).min_period })
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_transport_min_period")]
extern "C" fn store_spi_transport_min_period(
    cdev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let starget: *mut scsi_target = transport_class_to_starget!(cdev);
    let tp: *mut spi_transport_attrs = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    store_spi_transport_period_helper(
        cdev,
        buf,
        count,
        unsafe { core::ptr::addr_of_mut!((*tp).min_period) },
    )
}

static mut dev_attr_min_period: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"min_period".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_554>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_554_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_554_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_554_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_554_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_554_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_transport_min_period),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_transport_min_period),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_host_signalling")]
extern "C" fn show_spi_host_signalling(
    cdev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let shost: *mut Scsi_Host = transport_class_to_shost!(cdev);
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).get_signalling }) != None {
        unsafe { (*(*i).f).get_signalling.unwrap()(shost) };
    }
    unsafe {
        sprintf(
            buf,
            c"%s\n".as_ptr() as *const u8,
            spi_signal_to_string(spi_signalling!(shost)),
        ) as i64
    }
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.store_spi_host_signalling")]
extern "C" fn store_spi_host_signalling(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let shost: *mut Scsi_Host = transport_class_to_shost!(dev);
    let i: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let r#type: u32 = spi_signal_to_value(buf);
    if (unsafe { (*(*i).f).set_signalling }) == None {
        return EINVAL.wrapping_neg() as i64;
    }
    if r#type != SPI_SIGNAL_UNKNOWN {
        unsafe { (*(*i).f).set_signalling.unwrap()(shost, r#type) };
    }
    count as i64
}

static mut dev_attr_signalling: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"signalling".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_587>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_587_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_587_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_587_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_587_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_587_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_host_signalling),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_spi_host_signalling),
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_host_width")]
extern "C" fn show_spi_host_width(
    cdev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let shost: *mut Scsi_Host = transport_class_to_shost!(cdev);
    unsafe {
        sprintf(
            buf,
            c"%s\n".as_ptr() as *const u8,
            if (*shost).max_id == 16 {
                c"wide".as_ptr() as *mut u8
            } else {
                c"narrow".as_ptr() as *mut u8
            },
        ) as i64
    }
}

static mut dev_attr_host_width: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"host_width".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_599>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_599_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_599_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_599_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_599_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_599_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_host_width),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.show_spi_host_hba_id")]
extern "C" fn show_spi_host_hba_id(
    cdev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let shost: *mut Scsi_Host = transport_class_to_shost!(cdev);
    unsafe { sprintf(buf, c"%d\n".as_ptr() as *const u8, (*shost).this_id) as i64 }
}

static mut dev_attr_hba_id: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"hba_id".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_610>()
                as i32)
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_610_2>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_610_3>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_610_4>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_610_5>() as i32,
            )
            .wrapping_add(
                core::mem::size_of::<__SlateRecord_scsi_transport_spi_c_610_6>() as i32,
            )
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_spi_host_hba_id),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

// This is for read/write Domain Validation:  If the device supports
// an echo buffer, we do read/write tests to it
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_dv_device_echo_buffer")]
extern "C" fn spi_dv_device_echo_buffer(
    sdev: *mut scsi_device,
    buffer: *mut u8,
    ptr: *mut u8,
    retries: i32,
) -> u32 {
    let len: i32 = unsafe { (ptr.offset_from(buffer as *mut u8) as i64) as i32 };
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut result: i32 = 0;
    let mut pattern: u32 = 0x0000ffff;
    let mut sshdr: scsi_sense_hdr = scsi_sense_hdr::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sshdr) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    let mut spi_write_buffer: [u8; 10] = [
        WRITE_BUFFER as u8,
        0x0a,
        0,
        0,
        0,
        0,
        0,
        (len >> 8i32) as u8,
        (len & 0xff) as u8,
        0,
    ];
    let mut spi_read_buffer: [u8; 10] = [
        READ_BUFFER as u8,
        0x0a,
        0,
        0,
        0,
        0,
        0,
        (len >> 8i32) as u8,
        (len & 0xff) as u8,
        0,
    ];
    // set up the pattern buffer.  Doesn't matter if we spill
    // slightly beyond since that's where the read buffer is
    j = 0;
    while j < len {
        // fill the buffer with counting (test a)
        loop {
            let mut __v0: i32;
            let __v1: i32 = len;
            let __v2: i32 = 32;
            if __types_ok__2!(__v1, __v2) == 0 {
                unsafe { __compiletime_assert_669() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = if __v1 < __v2 { __v1 } else { __v2 };
            if j >= __v0 {
                break;
            }
            unsafe {
                *buffer.wrapping_offset(j as isize) = j as u8;
            }
            j = j.wrapping_add(1);
        }
        k = j;
        // fill the buffer with alternating words of 0x0 and
        // 0xffff (test b)
        loop {
            let mut __v4: i32;
            let __v5: i32 = len;
            let __v6: i32 = k.wrapping_add(32);
            if __types_ok__2!(__v5, __v6) == 0 {
                unsafe { __compiletime_assert_672() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v4 = if __v5 < __v6 { __v5 } else { __v6 };
            if j >= __v4 {
                break;
            }
            let word: *mut u16 = buffer.wrapping_offset(j as isize) as *mut u16;
            unsafe {
                *word = (if j & 0x02 != 0 { 0x0000i32 } else { 0xffffi32 }) as u16;
            }
            j = j.wrapping_add(2);
        }
        k = j;
        // fill with crosstalk (alternating 0x5555 0xaaa)
        // (test c)
        loop {
            let mut __v8: i32;
            let __v9: i32 = len;
            let __v10: i32 = k.wrapping_add(32);
            if __types_ok__2!(__v9, __v10) == 0 {
                unsafe { __compiletime_assert_675() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v8 = if __v9 < __v10 { __v9 } else { __v10 };
            if j >= __v8 {
                break;
            }
            let word: *mut u16 = buffer.wrapping_offset(j as isize) as *mut u16;
            unsafe {
                *word = (if j & 0x02 != 0 { 0x5555i32 } else { 0xaaaai32 }) as u16;
            }
            j = j.wrapping_add(2);
        }
        k = j;
        // fill with shifting bits (test d)
        loop {
            let mut __v12: i32;
            let __v13: i32 = len;
            let __v14: i32 = k.wrapping_add(32);
            if __types_ok__2!(__v13, __v14) == 0 {
                unsafe { __compiletime_assert_678() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v12 = if __v13 < __v14 { __v13 } else { __v14 };
            if j >= __v12 {
                break;
            }
            let word: *mut u32 = buffer.wrapping_offset(j as isize) as *mut u32;
            let roll: u32 = ((pattern & 0x80000000 != 0) as i32) as u32;
            unsafe {
                *word = pattern;
            }
            pattern = pattern << 1i32 | roll;
            j = j.wrapping_add(4);
        }
        // don't bother with random data (test e)
    }
    for r in 0..retries {
        result = spi_execute(
            sdev,
            spi_write_buffer.as_ptr() as *const (),
            REQ_OP_DRV_OUT,
            buffer as *mut (),
            len as u32,
            core::ptr::addr_of_mut!(sshdr),
        );
        if result != 0 || scsi_device_online(sdev) == 0 {
            unsafe { scsi_device_set_state(sdev, SDEV_QUIESCE) };
            let __v17: bool = result > 0
                && scsi_sense_valid(
                    core::ptr::addr_of_mut!(sshdr) as *const scsi_sense_hdr,
                );
            if __v17 && (sshdr.sense_key as i32) == ILLEGAL_REQUEST
                && (sshdr.asc as i32) == 0x24 && (sshdr.ascq as i32) == 0x00 {
                return SPI_COMPARE_SKIP_TEST;
            } // INVALID FIELD IN CDB
            // This would mean that the drive lied
            // to us about supporting an echo
            // buffer (unfortunately some Western
            // Digital drives do precisely this)
            sdev_printk!(
                c"\x013".as_ptr() as *mut u8,
                sdev,
                c"Write Buffer failure %x\n".as_ptr() as *mut u8,
                result
            );
            return SPI_COMPARE_FAILURE;
        }
        unsafe { memset(ptr as *mut (), 0i32, len as u64) };
        spi_execute(
            sdev,
            spi_read_buffer.as_ptr() as *const (),
            REQ_OP_DRV_IN,
            ptr as *mut (),
            len as u32,
            core::ptr::null_mut::<scsi_sense_hdr>(),
        );
        unsafe { scsi_device_set_state(sdev, SDEV_QUIESCE) };
        if (unsafe { memcmp(buffer as *const (), ptr as *const (), len as u64) }) != 0 {
            return SPI_COMPARE_FAILURE;
        }
    }
    SPI_COMPARE_SUCCESS
}

/// This is for the simplest form of Domain Validation: a read test
/// on the inquiry data from the device
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_dv_device_compare_inquiry")]
extern "C" fn spi_dv_device_compare_inquiry(
    sdev: *mut scsi_device,
    buffer: *mut u8,
    mut ptr: *mut u8,
    retries: i32,
) -> u32 {
    let mut r: i32 = 0;
    let mut result: i32 = 0;
    let len: i32 = unsafe { (*sdev).inquiry_len as i32 };
    let mut spi_inquiry: [u8; 6] = [INQUIRY as u8, 0, 0, 0, len as u8, 0];
    r = 0;
    while r < retries {
        unsafe { memset(ptr as *mut (), 0i32, len as u64) };
        result = spi_execute(
            sdev,
            spi_inquiry.as_ptr() as *const (),
            REQ_OP_DRV_IN,
            ptr as *mut (),
            len as u32,
            core::ptr::null_mut::<scsi_sense_hdr>(),
        );
        if result != 0 || scsi_device_online(sdev) == 0 {
            unsafe { scsi_device_set_state(sdev, SDEV_QUIESCE) };
            return SPI_COMPARE_FAILURE;
        }
        // If we don't have the inquiry data already, the
        // first read gets it
        if ptr == buffer {
            ptr = ptr.wrapping_offset(len as isize);
            r = r.wrapping_sub(1);
        } else {
            if (unsafe { memcmp(buffer as *const (), ptr as *const (), len as u64) })
                != 0 {
                return SPI_COMPARE_FAILURE;
            } // failure
        }
        r = r.wrapping_add(1);
    }
    SPI_COMPARE_SUCCESS
}

fn spi_dv_retrain(
    mut sdev: *mut scsi_device,
    buffer: *mut u8,
    ptr: *mut u8,
    compare_fn: Option<unsafe extern "C" fn(*mut scsi_device, *mut u8, *mut u8, i32) -> u32>,
) -> u32 {
    let i: *mut spi_internal = unsafe { to_spi_internal!((*(*sdev).host).transportt) };
    let starget: *mut scsi_target = unsafe { (*sdev).sdev_target };
    let mut period: i32 = 0;
    let mut prevperiod: i32 = 0;
    let mut retval: u32 = 0;
    loop {
        let mut newperiod: i32 = 0;
        retval = unsafe { compare_fn.unwrap()(sdev, buffer, ptr, DV_LOOPS) };
        if retval == SPI_COMPARE_SUCCESS || retval == SPI_COMPARE_SKIP_TEST {
            break;
        }
        // OK, retrain, fallback
        if (unsafe { (*(*i).f).get_iu }) != None {
            unsafe { (*(*i).f).get_iu.unwrap()(starget) };
        }
        if (unsafe { (*(*i).f).get_qas }) != None {
            unsafe { (*(*i).f).get_qas.unwrap()(starget) };
        }
        if (unsafe { (*(*i).f).get_period }) != None {
            unsafe { (*(*i).f).get_period.unwrap()((*sdev).sdev_target) };
        }
        // Here's the fallback sequence; first try turning off
        // IU, then QAS (if we can control them), then finally
        // fall down the periods
        if (unsafe { (*(*i).f).set_iu }) != None && spi_iu!(starget) != 0 {
            starget_printk!(
                c"\x013".as_ptr() as *mut u8,
                starget,
                c"Domain Validation Disabling Information Units\n".as_ptr() as *mut u8
            );
            DV_SET__2!(0i32, i, sdev);
        } else {
            if (unsafe { (*(*i).f).set_qas }) != None && spi_qas!(starget) != 0 {
                starget_printk!(
                    c"\x013".as_ptr() as *mut u8,
                    starget,
                    c"Domain Validation Disabling Quick Arbitration and Selection\n"
                        .as_ptr() as *mut u8
                );
                DV_SET__3!(0i32, i, sdev);
            } else {
                newperiod = spi_period!(starget);
                period = if newperiod > period { newperiod } else { period };
                if period < 0x0d {
                    period = period.wrapping_add(1);
                } else {
                    period = period.wrapping_add(period >> 1i32);
                }
                if unlikely!(period > 0xff || period == prevperiod) != 0 {
                    // Total failure; set to async and return
                    starget_printk!(
                        c"\x013".as_ptr() as *mut u8,
                        starget,
                        c"Domain Validation Failure, dropping back to Asynchronous\n"
                            .as_ptr() as *mut u8
                    );
                    DV_SET!(0i32, i, sdev);
                    return SPI_COMPARE_FAILURE;
                }
                starget_printk!(
                    c"\x013".as_ptr() as *mut u8,
                    starget,
                    c"Domain Validation detected failure, dropping back\n".as_ptr()
                        as *mut u8
                );
                DV_SET__4!(period, i, sdev);
                prevperiod = period;
            }
        }
    }
    retval
}

fn spi_dv_device_get_echo_buffer(sdev: *mut scsi_device, buffer: *mut u8) -> i32 {
    let mut l: i32 = 0;
    let mut result: i32 = 0;
    // first off do a test unit ready.  This can error out
    // because of reservations or some other reason.  If it
    // fails, the device won't let us write to the echo buffer
    // so just return failure
    // We send a set of three TURs to clear any outstanding
    // unit attention conditions if they exist (Otherwise the
    // buffer tests won't be happy).  If the TUR still fails
    // (reservation conflict, device not ready, etc) just
    // skip the write tests
    l = 0;
    loop {
        result = spi_execute(
            sdev,
            core::ptr::addr_of!(spi_test_unit_ready) as *const (),
            REQ_OP_DRV_IN,
            core::ptr::null_mut::<()>(),
            0u32,
            core::ptr::null_mut::<scsi_sense_hdr>(),
        );
        if result != 0 {
            if l >= 3 {
                return 0;
            }
        } else {
            // TUR succeeded
            break;
        }
        l = l.wrapping_add(1);
    }
    result = spi_execute(
        sdev,
        core::ptr::addr_of!(spi_read_buffer_descriptor) as *const (),
        REQ_OP_DRV_IN,
        buffer as *mut (),
        4u32,
        core::ptr::null_mut::<scsi_sense_hdr>(),
    );
    if result != 0 {
        return 0;
    } // Device has no echo buffer
    unsafe {
        (*buffer.wrapping_offset(3 as isize) as i32)
            .wrapping_add(((*buffer.wrapping_offset(2 as isize) as i32) & 0x1f) << 8i32)
    }
}

static spi_test_unit_ready: [u8; 6] = [0x00, 0, 0, 0, 0, 0];

static spi_read_buffer_descriptor: [u8; 10] = [0x3c, 0x0b, 0, 0, 0, 0, 0, 0, 4, 0];

fn spi_dv_device_internal(mut sdev: *mut scsi_device, buffer: *mut u8) {
    let i: *mut spi_internal = unsafe { to_spi_internal!((*(*sdev).host).transportt) };
    let starget: *mut scsi_target = unsafe { (*sdev).sdev_target };
    let shost: *mut Scsi_Host = unsafe { (*sdev).host };
    let mut len: i32 = unsafe { (*sdev).inquiry_len as i32 };
    let mut min_period: i32 = spi_min_period!(starget);
    let mut max_width: i32 = spi_max_width!(starget);
    // first set us up for narrow async
    DV_SET!(0i32, i, sdev);
    DV_SET__6!(0i32, i, sdev);
    if spi_dv_device_compare_inquiry(sdev, buffer, buffer, DV_LOOPS)
        != SPI_COMPARE_SUCCESS {
        starget_printk!(
            c"\x013".as_ptr() as *mut u8,
            starget,
            c"Domain Validation Initial Inquiry Failed\n".as_ptr() as *mut u8
        );
        // FIXME: should probably offline the device here?
        return;
    }
    if spi_support_wide!(starget) == 0 {
        unsafe {
            (*(core::ptr::addr_of_mut!((*starget).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_0
                .__set_max_width(0u32)
        };
        max_width = 0;
    }
    // test width
    if (unsafe { (*(*i).f).set_width }) != None && max_width != 0 {
        unsafe { (*(*i).f).set_width.unwrap()(starget, 1i32) };
        if spi_dv_device_compare_inquiry(
            sdev,
            buffer,
            buffer.wrapping_offset(len as isize),
            DV_LOOPS,
        ) != SPI_COMPARE_SUCCESS {
            starget_printk!(
                c"\x013".as_ptr() as *mut u8,
                starget,
                c"Wide Transfers Fail\n".as_ptr() as *mut u8
            );
            unsafe { (*(*i).f).set_width.unwrap()(starget, 0i32) };
            // Make sure we don't force wide back on by asking
            // for a transfer period that requires it
            max_width = 0;
            if min_period < 10 {
                min_period = 10;
            }
        }
    }
    if (unsafe { (*(*i).f).set_period }) == None {
        return;
    }
    // device can't handle synchronous
    if spi_support_sync!(starget) == 0 && spi_support_dt!(starget) == 0 {
        return;
    }
    // len == -1 is the signal that we need to ascertain the
    // presence of an echo buffer before trying to use it.  len ==
    // 0 means we don't have an echo buffer
    len = -1;
    loop {
        DV_SET!(spi_max_offset!(starget), i, sdev); // now set up to the maximum
        DV_SET__4!(min_period, i, sdev);
        // try QAS requests; this should be harmless to set if the
        // target supports it
        if spi_support_qas!(starget) != 0 && spi_max_qas!(starget) != 0 {
            DV_SET__3!(1i32, i, sdev);
        } else {
            DV_SET__3!(0i32, i, sdev);
        }
        if spi_support_ius!(starget) != 0 && spi_max_iu!(starget) != 0
            && min_period < 9 {
            // This u320 (or u640). Set IU transfers
            DV_SET__2!(1i32, i, sdev);
            // Then set the optional parameters
            DV_SET__9!(1i32, i, sdev);
            DV_SET__10!(1i32, i, sdev);
            DV_SET__7!(1i32, i, sdev);
            if min_period == 8 {
                DV_SET__8!(1i32, i, sdev);
            }
        } else {
            DV_SET__2!(0i32, i, sdev);
        }
        // now that we've done all this, actually check the bus
        // signal type (if known).  Some devices are stupid on
        // a SE bus and still claim they can try LVD only settings
        if (unsafe { (*(*i).f).get_signalling }) != None {
            unsafe { (*(*i).f).get_signalling.unwrap()(shost) };
        }
        if spi_signalling!(shost) == SPI_SIGNAL_SE
            || spi_signalling!(shost) == SPI_SIGNAL_HVD
            || spi_support_dt!(starget) == 0 {
            DV_SET__5!(0i32, i, sdev);
        } else {
            DV_SET__5!(1i32, i, sdev);
        }
        // set width last because it will pull all the other
        // parameters down to required values
        DV_SET__6!(max_width, i, sdev);
        // Do the read only INQUIRY tests
        spi_dv_retrain(
            sdev,
            buffer,
            buffer.wrapping_offset(unsafe { (*sdev).inquiry_len as isize }),
            Some(spi_dv_device_compare_inquiry),
        );
        // See if we actually managed to negotiate and sustain DT
        if (unsafe { (*(*i).f).get_dt }) != None {
            unsafe { (*(*i).f).get_dt.unwrap()(starget) };
        }
        // see if the device has an echo buffer.  If it does we can do
        // the SPI pattern write tests.  Because of some broken
        // devices, we *only* try this on a device that has actually
        // negotiated DT
        if len == -1 && spi_dt!(starget) != 0 {
            len = spi_dv_device_get_echo_buffer(sdev, buffer);
        }
        if len <= 0 {
            starget_printk!(
                c"\x016".as_ptr() as *mut u8,
                starget,
                c"Domain Validation skipping write tests\n".as_ptr() as *mut u8
            );
            return;
        }
        if len > SPI_MAX_ECHO_BUFFER_SIZE {
            starget_printk__2!(
                c"\x014".as_ptr() as *mut u8,
                starget,
                c"Echo buffer size %d is too big, trimming to %d\n".as_ptr() as *mut u8,
                len,
                SPI_MAX_ECHO_BUFFER_SIZE
            );
            len = SPI_MAX_ECHO_BUFFER_SIZE;
        }
        if spi_dv_retrain(
            sdev,
            buffer,
            buffer.wrapping_offset(len as isize),
            Some(spi_dv_device_echo_buffer),
        ) == SPI_COMPARE_SKIP_TEST {
            // OK, the stupid drive can't do a write echo buffer
            // test after all, fall back to the read tests
            len = 0;
            continue;
        }
        break;
    }
}

/// spi_dv_device - Do Domain Validation on the device
/// @sdev:		scsi device to validate
///
/// Performs the domain validation on the given device in the
/// current execution thread.  Since DV operations may sleep,
/// the current thread must have user context.  Also no SCSI
/// related locks that would deadlock I/O issued by the DV may
/// be held.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_dv_device")]
extern "C" fn spi_dv_device(sdev: *mut scsi_device) {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let starget: *mut scsi_target = unsafe { (*sdev).sdev_target };
    let len: i32 = SPI_MAX_ECHO_BUFFER_SIZE.wrapping_mul(2);
    let mut sleep_flags: u32 = 0;
    let mut buffer: *mut u8 = core::ptr::null_mut();
    // Because this function and the power management code both call
    // scsi_device_quiesce(), it is not safe to perform domain validation
    // while suspend or resume is in progress. Hence the
    // lock/unlock_system_sleep() calls.
    sleep_flags = unsafe { lock_system_sleep() };
    if (unsafe { scsi_autopm_get_device(sdev) }) == 0 {
        if unlikely__2!(spi_dv_in_progress!(starget)) == 0 {
            if (unsafe { unlikely__2!(scsi_device_get(sdev)) }) == 0 {
                unsafe {
                    (*(core::ptr::addr_of_mut!((*starget).starget_data)
                            as *mut spi_transport_attrs)).__slate_bits_2
                        .__set_dv_in_progress(1u32)
                };
                let mut __v0: *mut ();
                let mut __v1: *mut ();
                let mut _res: *mut () = core::ptr::null_mut();
                if mem_alloc_profiling_enabled() {
                    let mut _old: *mut alloc_tag = core::ptr::null_mut();
                    _old = core::ptr::null_mut::<alloc_tag>();
                    _res = _kzalloc_noprof(
                        len as u64,
                        ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                            | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                            | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                        unsafe {
                            *{
                                __slate_compound_2 = __SlateRecord_slab_h_532 {};
                                core::ptr::addr_of_mut!(__slate_compound_2)
                            }
                        },
                    );
                    alloc_tag_restore!();
                } else {
                    _res = _kzalloc_noprof(
                        len as u64,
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
                }
                __v1 = _res;
                __v0 = __v1;
                buffer = __v0 as *mut u8;
                if unlikely!(buffer.is_null()) == 0 {
                    // We need to verify that the actual device will quiesce; the
                    // later target quiesce is just a nice to have
                    if (unsafe { unlikely__2!(scsi_device_quiesce(sdev)) }) == 0 {
                        unsafe { scsi_target_quiesce(starget) };
                        unsafe {
                            (*(core::ptr::addr_of_mut!((*starget).starget_data)
                                    as *mut spi_transport_attrs)).__slate_bits_2
                                .__set_dv_pending(1u32)
                        };
                        unsafe {
                            mutex_lock(
                                core::ptr::addr_of_mut!((*(core::ptr::addr_of_mut!((*starget).starget_data)
                                    as *mut spi_transport_attrs)).dv_mutex),
                            )
                        };
                        starget_printk!(
                            c"\x016".as_ptr() as *mut u8,
                            starget,
                            c"Beginning Domain Validation\n".as_ptr() as *mut u8
                        );
                        spi_dv_device_internal(sdev, buffer);
                        starget_printk!(
                            c"\x016".as_ptr() as *mut u8,
                            starget,
                            c"Ending Domain Validation\n".as_ptr() as *mut u8
                        );
                        unsafe {
                            mutex_unlock(
                                core::ptr::addr_of_mut!((*(core::ptr::addr_of_mut!((*starget).starget_data)
                                    as *mut spi_transport_attrs)).dv_mutex),
                            )
                        };
                        unsafe {
                            (*(core::ptr::addr_of_mut!((*starget).starget_data)
                                    as *mut spi_transport_attrs)).__slate_bits_2
                                .__set_dv_pending(0u32)
                        };
                        unsafe { scsi_target_resume(starget) };
                        unsafe {
                            (*(core::ptr::addr_of_mut!((*starget).starget_data)
                                    as *mut spi_transport_attrs)).__slate_bits_0
                                .__set_initial_dv(1u32)
                        };
                    }
                    unsafe { kfree(buffer as *const ()) };
                }
                unsafe {
                    (*(core::ptr::addr_of_mut!((*starget).starget_data)
                            as *mut spi_transport_attrs)).__slate_bits_2
                        .__set_dv_in_progress(0u32)
                };
                unsafe { scsi_device_put(sdev) };
            }
        }
        unsafe { scsi_autopm_put_device(sdev) };
    }
    unsafe { unlock_system_sleep(sleep_flags) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_dv_device_679: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut scsi_device)>, *mut ()>(
        Some(spi_dv_device),
    )
};

#[repr(C)]
#[derive(Clone, Copy)]
struct work_queue_wrapper {
    work: work_struct,
    sdev: *mut scsi_device,
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_dv_device_work_wrapper")]
extern "C" fn spi_dv_device_work_wrapper(work: *mut work_struct) {
    let wqw: *mut work_queue_wrapper = container_of__7!(work, work_queue_wrapper);
    let sdev: *mut scsi_device = unsafe { (*wqw).sdev };
    unsafe { kfree(wqw as *const ()) };
    spi_dv_device(sdev);
    unsafe {
        (*(core::ptr::addr_of_mut!((*(*sdev).sdev_target).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_2
            .__set_dv_pending(0u32)
    };
    unsafe { scsi_device_put(sdev) };
}

/// spi_schedule_dv_device - schedule domain validation to occur on the device
/// @sdev:	The device to validate
///
/// Identical to spi_dv_device() above, except that the DV will be
/// scheduled to occur in a workqueue later.  All memory allocations
/// are atomic, so may be called from any context including those holding
/// SCSI locks.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_schedule_dv_device")]
extern "C" fn spi_schedule_dv_device(sdev: *mut scsi_device) {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut __v0: *mut work_queue_wrapper;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<work_queue_wrapper>() as u64,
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
            ((1u64 << (___GFP_HIGH_BIT as i32)) as u32)
                | ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32),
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
            ((1u64 << (___GFP_HIGH_BIT as i32)) as u32)
                | ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32),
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
    __v0 = __v1 as *mut work_queue_wrapper;
    let wqw: *mut work_queue_wrapper = __v0;
    if unlikely!(wqw.is_null()) != 0 {
        return;
    }
    if (unsafe { unlikely__2!(spi_dv_pending!((*sdev).sdev_target)) }) != 0 {
        unsafe { kfree(wqw as *const ()) };
        return;
    }
    // Set pending early (dv_device doesn't check it, only sets it)
    unsafe {
        (*(core::ptr::addr_of_mut!((*(*sdev).sdev_target).starget_data)
                as *mut spi_transport_attrs)).__slate_bits_2
            .__set_dv_pending(1u32)
    };
    if (unsafe { unlikely__2!(scsi_device_get(sdev)) }) != 0 {
        unsafe { kfree(wqw as *const ()) };
        unsafe {
            (*(core::ptr::addr_of_mut!((*(*sdev).sdev_target).starget_data)
                    as *mut spi_transport_attrs)).__slate_bits_2
                .__set_dv_pending(0u32)
        };
        return;
    }
    __init_work(unsafe { core::ptr::addr_of_mut!((*wqw).work) }, 0i32);
    unsafe {
        (*core::ptr::addr_of_mut!((*wqw).work)).data = *{
            __slate_compound_5 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_5)
        };
    }
    INIT_LIST_HEAD(
        unsafe { core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*wqw).work)).entry) },
    );
    unsafe {
        (*core::ptr::addr_of_mut!((*wqw).work)).func = Some(spi_dv_device_work_wrapper);
        (*wqw).sdev = sdev;
    }
    schedule_work(unsafe { core::ptr::addr_of_mut!((*wqw).work) });
}

static mut __key__1116: lock_class_key = lock_class_key::ZERO;

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_schedule_dv_device_680: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut scsi_device)>, *mut ()>(
        Some(spi_schedule_dv_device),
    )
};

/// spi_display_xfer_agreement - Print the current target transfer agreement
/// @starget: The target for which to display the agreement
///
/// Each SPI port is required to maintain a transfer agreement for each
/// other port on the bus.  This function prints a one-line summary of
/// the current agreement; more detailed information is available in sysfs.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_display_xfer_agreement")]
extern "C" fn spi_display_xfer_agreement(starget: *mut scsi_target) {
    let mut tp: *mut spi_transport_attrs = core::ptr::null_mut();
    tp = unsafe {
        core::ptr::addr_of_mut!((*starget).starget_data) as *mut spi_transport_attrs
    };
    if (unsafe { (*tp).offset }) > 0 && (unsafe { (*tp).period }) > 0 {
        let mut picosec: u32 = 0;
        let mut kb100: u32 = 0;
        let mut scsi: *mut u8 = c"FAST-?".as_ptr() as *mut u8;
        let mut tmp: [u8; 8] = [0u8; 8];
        if (unsafe { (*tp).period }) <= SPI_STATIC_PPR {
            picosec = ppr_to_ps.0[unsafe { (*tp).period as usize }] as u32;
            match unsafe { (*tp).period } {
                7 => {
                    scsi = c"FAST-320".as_ptr() as *mut u8;
                }
                8 => {
                    scsi = c"FAST-160".as_ptr() as *mut u8;
                }
                9 => {
                    scsi = c"FAST-80".as_ptr() as *mut u8;
                }
                10 | 11 => {
                    scsi = c"FAST-40".as_ptr() as *mut u8;
                }
                12 => {
                    scsi = c"FAST-20".as_ptr() as *mut u8;
                }
                _ => {}
            }
        } else {
            picosec = unsafe { (*tp).period.wrapping_mul(4000) as u32 };
            if (unsafe { (*tp).period }) < 25 {
                scsi = c"FAST-20".as_ptr() as *mut u8;
            } else {
                if (unsafe { (*tp).period }) < 50 {
                    scsi = c"FAST-10".as_ptr() as *mut u8;
                } else {
                    scsi = c"FAST-5".as_ptr() as *mut u8;
                }
            }
        }
        kb100 = 10000000u32.wrapping_add(picosec / 2) / picosec;
        if (unsafe { (*tp).__slate_bits_0.__get_width() as i32 }) != 0 {
            kb100 = kb100.wrapping_mul(2);
        }
        sprint_frac(tmp.as_mut_ptr(), picosec as i32, 1000i32);
        unsafe {
            dev_info!(
                core::ptr::addr_of_mut!((*starget).dev),
                c"%s %sSCSI %d.%d MB/s %s%s%s%s%s%s%s%s (%s ns, offset %d)\n".as_ptr()
                    as *mut u8,
                scsi,
                if ((*tp).__slate_bits_0.__get_width() as i32) != 0 {
                    c"WIDE ".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                kb100 / 10,
                kb100 % 10,
                if ((*tp).__slate_bits_0.__get_dt() as i32) != 0 {
                    c"DT".as_ptr() as *mut u8
                } else {
                    c"ST".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_iu() as i32) != 0 {
                    c" IU".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_qas() as i32) != 0 {
                    c" QAS".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_rd_strm() as i32) != 0 {
                    c" RDSTRM".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_rti() as i32) != 0 {
                    c" RTI".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_wr_flow() as i32) != 0 {
                    c" WRFLOW".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_pcomp_en() as i32) != 0 {
                    c" PCOMP".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                if ((*tp).__slate_bits_0.__get_hold_mcs() as i32) != 0 {
                    c" HMCS".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                },
                tmp.as_mut_ptr(),
                (*tp).offset
            );
        }
    } else {
        unsafe {
            dev_info__2!(
                core::ptr::addr_of_mut!((*starget).dev),
                c"%sasynchronous\n".as_ptr() as *mut u8,
                if ((*tp).__slate_bits_0.__get_width() as i32) != 0 {
                    c"wide ".as_ptr() as *mut u8
                } else {
                    c"".as_ptr() as *mut u8
                }
            );
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_display_xfer_agreement_681: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut scsi_target)>, *mut ()>(
        Some(spi_display_xfer_agreement),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_populate_width_msg")]
extern "C" fn spi_populate_width_msg(msg: *mut u8, width: i32) -> i32 {
    unsafe {
        *msg.wrapping_offset(0 as isize) = EXTENDED_MESSAGE as u8;
        *msg.wrapping_offset(1 as isize) = 2;
        *msg.wrapping_offset(2 as isize) = EXTENDED_WDTR as u8;
        *msg.wrapping_offset(3 as isize) = width as u8;
    }
    4
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_populate_width_msg_682: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, i32) -> i32>, *mut ()>(
        Some(spi_populate_width_msg),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_populate_sync_msg")]
extern "C" fn spi_populate_sync_msg(msg: *mut u8, period: i32, offset: i32) -> i32 {
    unsafe {
        *msg.wrapping_offset(0 as isize) = EXTENDED_MESSAGE as u8;
        *msg.wrapping_offset(1 as isize) = 3;
        *msg.wrapping_offset(2 as isize) = EXTENDED_SDTR as u8;
        *msg.wrapping_offset(3 as isize) = period as u8;
        *msg.wrapping_offset(4 as isize) = offset as u8;
    }
    5
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_populate_sync_msg_683: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, i32, i32) -> i32>, *mut ()>(
        Some(spi_populate_sync_msg),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_populate_ppr_msg")]
extern "C" fn spi_populate_ppr_msg(
    msg: *mut u8,
    period: i32,
    offset: i32,
    width: i32,
    options: i32,
) -> i32 {
    unsafe {
        *msg.wrapping_offset(0 as isize) = EXTENDED_MESSAGE as u8;
        *msg.wrapping_offset(1 as isize) = 6;
        *msg.wrapping_offset(2 as isize) = EXTENDED_PPR as u8;
        *msg.wrapping_offset(3 as isize) = period as u8;
        *msg.wrapping_offset(4 as isize) = 0;
        *msg.wrapping_offset(5 as isize) = offset as u8;
        *msg.wrapping_offset(6 as isize) = width as u8;
        *msg.wrapping_offset(7 as isize) = options as u8;
    }
    8
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_populate_ppr_msg_684: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, i32, i32, i32, i32) -> i32>, *mut ()>(
        Some(spi_populate_ppr_msg),
    )
};

/// spi_populate_tag_msg - place a tag message in a buffer
/// @msg:	pointer to the area to place the tag
/// @cmd:	pointer to the scsi command for the tag
///
/// Notes:
/// 	designed to create the correct type of tag message for the
/// 	particular request.  Returns the size of the tag message.
/// 	May return 0 if TCQ is disabled for this device.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_populate_tag_msg")]
extern "C" fn spi_populate_tag_msg(mut msg: *mut u8, cmd: *mut scsi_cmnd) -> i32 {
    if (unsafe { (*cmd).flags }) & SCMD_TAGGED != 0 {
        let __v0: *mut u8 = msg;
        msg = __v0.wrapping_offset(1 as isize);
        unsafe {
            *__v0 = SIMPLE_QUEUE_TAG as u8;
        }
        let __v1: *mut u8 = msg;
        msg = __v1.wrapping_offset(1 as isize);
        unsafe {
            *__v1 = (*scsi_cmd_to_rq(cmd)).tag as u8;
        }
        return 2;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_populate_tag_msg_685: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *mut scsi_cmnd) -> i32>, *mut ()>(
        Some(spi_populate_tag_msg),
    )
};

/// 0x00
/// Extended Message
/// 0x03
/// 0x06
/// 0x0a
/// 0x0c
/// 0x0f
/// 0x11
/// 0x14
static one_byte_msgs: __SlateAlign16<[*const u8; 24]> = __SlateAlign16(
    [
        c"Task Complete".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        c"Save Pointers".as_ptr() as *const u8,
        c"Restore Pointers".as_ptr() as *const u8,
        c"Disconnect".as_ptr() as *const u8,
        c"Initiator Error".as_ptr() as *const u8,
        c"Abort Task Set".as_ptr() as *const u8,
        c"Message Reject".as_ptr() as *const u8,
        c"Nop".as_ptr() as *const u8,
        c"Message Parity Error".as_ptr() as *const u8,
        c"Linked Command Complete".as_ptr() as *const u8,
        c"Linked Command Complete w/flag".as_ptr() as *const u8,
        c"Target Reset".as_ptr() as *const u8,
        c"Abort Task".as_ptr() as *const u8,
        c"Clear Task Set".as_ptr() as *const u8,
        c"Initiate Recovery".as_ptr() as *const u8,
        c"Release Recovery".as_ptr() as *const u8,
        c"Terminate Process".as_ptr() as *const u8,
        c"Continue Task".as_ptr() as *const u8,
        c"Target Transfer Disable".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        c"Clear ACA".as_ptr() as *const u8,
        c"LUN Reset".as_ptr() as *const u8,
    ],
);

/// 0x20
/// 0x23
static two_byte_msgs: __SlateAlign16<[*const u8; 5]> = __SlateAlign16(
    [
        c"Simple Queue Tag".as_ptr() as *const u8,
        c"Head of Queue Tag".as_ptr() as *const u8,
        c"Ordered Queue Tag".as_ptr() as *const u8,
        c"Ignore Wide Residue".as_ptr() as *const u8,
        c"ACA".as_ptr() as *const u8,
    ],
);

/// 0x00
/// 0x02
/// 0x04
static extended_msgs: __SlateAlign16<[*const u8; 6]> = __SlateAlign16(
    [
        c"Modify Data Pointer".as_ptr() as *const u8,
        c"Synchronous Data Transfer Request".as_ptr() as *const u8,
        c"SCSI-I Extended Identify".as_ptr() as *const u8,
        c"Wide Data Transfer Request".as_ptr() as *const u8,
        c"Parallel Protocol Request".as_ptr() as *const u8,
        c"Modify Bidirectional Data Pointer".as_ptr() as *const u8,
    ],
);

fn print_nego(msg: *const u8, per: i32, off: i32, width: i32) {
    if per != 0 {
        let mut buf: __SlateAlign16<[u8; 20]> = __SlateAlign16([0u8; 20]);
        period_to_str(
            buf.0.as_mut_ptr(),
            unsafe { *msg.wrapping_offset(per as isize) as i32 },
        );
        printk!(c"period = %s ns ".as_ptr() as *mut u8, buf.0.as_mut_ptr());
    }
    if off != 0 {
        unsafe {
            printk!(
                c"offset = %d ".as_ptr() as *mut u8,
                *msg.wrapping_offset(off as isize) as i32
            );
        }
    }
    if width != 0 {
        printk!(
            c"width = %d ".as_ptr() as *mut u8,
            8i32 << unsafe { *msg.wrapping_offset(width as isize) as i32 }
        );
    }
}

fn print_ptr(msg: *const u8, msb: i32, desc: *const u8) {
    let ptr: i32 = (unsafe { *msg.wrapping_offset(msb as isize) as i32 }) << 24i32
        | (unsafe { *msg.wrapping_offset(msb.wrapping_add(1) as isize) as i32 }) << 16i32
        | (unsafe { *msg.wrapping_offset(msb.wrapping_add(2) as isize) as i32 }) << 8i32
        | unsafe { *msg.wrapping_offset(msb.wrapping_add(3) as isize) as i32 };
    printk__4!(c"%s = %d ".as_ptr() as *mut u8, desc, ptr);
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_print_msg")]
extern "C" fn spi_print_msg(msg: *const u8) -> i32 {
    let mut len: i32 = 1;
    if (unsafe { *msg.wrapping_offset(0 as isize) as i32 })
        == (EXTENDED_MESSAGE as i32) {
        len = 2i32.wrapping_add(unsafe { *msg.wrapping_offset(1 as isize) as i32 });
        if len == 2 {
            len = len.wrapping_add(256);
        }
        if (unsafe { *msg.wrapping_offset(2 as isize) as u64 }) < ARRAY_SIZE__25!() {
            printk!(
                c"%s ".as_ptr() as *mut u8,
                extended_msgs.0[unsafe { *msg.wrapping_offset(2 as isize) as usize }]
            );
        } else {
            unsafe {
                printk!(
                    c"Extended Message, reserved code (0x%02x) ".as_ptr() as *mut u8,
                    *msg.wrapping_offset(2 as isize) as i32
                );
            }
        }
        match unsafe { *msg.wrapping_offset(2 as isize) as i32 } {
            0x00 => {
                print_ptr(msg, 3i32, c"pointer".as_ptr() as *const u8);
            }
            0x01 => {
                print_nego(msg, 3i32, 4i32, 0i32);
            }
            0x03 => {
                print_nego(msg, 0i32, 0i32, 3i32);
            }
            0x04 => {
                print_nego(msg, 3i32, 5i32, 6i32);
            }
            0x05 => {
                print_ptr(msg, 3i32, c"out".as_ptr() as *const u8);
                print_ptr(msg, 7i32, c"in".as_ptr() as *const u8);
            }
            _ => {
                for i in 2..len {
                    unsafe {
                        printk!(
                            c"%02x ".as_ptr() as *mut u8,
                            *msg.wrapping_offset(i as isize) as i32
                        );
                    }
                }
            }
        }
        // Identify
    } else {
        if (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) & 0x80 != 0 {
            printk__3!(
                c"Identify disconnect %sallowed %s %d ".as_ptr() as *mut u8,
                if (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) & 0x40 != 0 {
                    c"".as_ptr() as *mut u8
                } else {
                    c"not ".as_ptr() as *mut u8
                },
                if (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) & 0x20 != 0 {
                    c"target routine".as_ptr() as *mut u8
                } else {
                    c"lun".as_ptr() as *mut u8
                },
                (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) & 0x7
            );
            // Normal One byte
        } else {
            if (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) < 0x1f {
                if (unsafe { *msg.wrapping_offset(0 as isize) as u64 })
                    < ARRAY_SIZE__26!()
                    && !::slate_support::opaque_is_null(
                        one_byte_msgs.0[unsafe {
                            *msg.wrapping_offset(0 as isize) as usize
                        }],
                    ) {
                    printk!(
                        c"%s ".as_ptr() as *mut u8,
                        one_byte_msgs.0[unsafe {
                            *msg.wrapping_offset(0 as isize) as usize
                        }]
                    );
                } else {
                    unsafe {
                        printk!(
                            c"reserved (%02x) ".as_ptr() as *mut u8,
                            *msg.wrapping_offset(0 as isize) as i32
                        );
                    }
                }
            } else {
                if (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) == 0x55 {
                    printk__2!(c"QAS Request ".as_ptr() as *mut u8);
                    // Two byte
                } else {
                    if (unsafe { *msg.wrapping_offset(0 as isize) as i32 }) <= 0x2f {
                        if (unsafe {
                            (*msg.wrapping_offset(0 as isize) as i32).wrapping_sub(0x20)
                                as u64
                        }) < ARRAY_SIZE__30!() {
                            unsafe {
                                printk__4!(
                                    c"%s %02x ".as_ptr() as *mut u8,
                                    two_byte_msgs.0[(*msg.wrapping_offset(0 as isize) as i32)
                                        .wrapping_sub(0x20) as usize],
                                    *msg.wrapping_offset(1 as isize) as i32
                                );
                            }
                        } else {
                            unsafe {
                                printk__4!(
                                    c"reserved two byte (%02x %02x) ".as_ptr() as *mut u8,
                                    *msg.wrapping_offset(0 as isize) as i32,
                                    *msg.wrapping_offset(1 as isize) as i32
                                );
                            }
                        }
                        len = 2;
                    } else {
                        printk__2!(c"reserved ".as_ptr() as *mut u8);
                    }
                }
            }
        }
    }
    len
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_print_msg_686: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u8) -> i32>, *mut ()>(
        Some(spi_print_msg),
    )
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_device_match")]
extern "C" fn spi_device_match(cont: *mut attribute_container, dev: *mut device) -> i32 {
    let mut sdev: *mut scsi_device = core::ptr::null_mut();
    let mut shost: *mut Scsi_Host = core::ptr::null_mut();
    let mut i: *mut spi_internal = core::ptr::null_mut();
    if (unsafe { scsi_is_sdev_device(dev as *const device) }) == 0 {
        return 0;
    }
    sdev = to_scsi_device!(dev);
    shost = unsafe { (*sdev).host };
    if ::slate_support::opaque_is_null(unsafe { (*shost).transportt })
        || unsafe {
            (*(*shost).transportt).host_attrs.ac.class
                != core::ptr::addr_of_mut!(spi_host_class.class)
        } {
        return 0;
    }
    // Note: this class has no device attributes, so it has
    // no per-HBA allocation and thus we don't need to distinguish
    // the attribute containers for the device
    i = unsafe { to_spi_internal!((*shost).transportt) };
    if (unsafe { (*(*i).f).deny_binding }) != None
        && (unsafe { (*(*i).f).deny_binding.unwrap()((*sdev).sdev_target) }) != 0 {
        return 0;
    }
    1
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_target_match")]
extern "C" fn spi_target_match(cont: *mut attribute_container, dev: *mut device) -> i32 {
    let mut shost: *mut Scsi_Host = core::ptr::null_mut();
    let mut starget: *mut scsi_target = core::ptr::null_mut();
    let mut i: *mut spi_internal = core::ptr::null_mut();
    if (unsafe { scsi_is_target_device(dev as *const device) }) == 0 {
        return 0;
    }
    shost = dev_to_shost(unsafe { (*dev).parent });
    if ::slate_support::opaque_is_null(unsafe { (*shost).transportt })
        || unsafe {
            (*(*shost).transportt).host_attrs.ac.class
                != core::ptr::addr_of_mut!(spi_host_class.class)
        } {
        return 0;
    }
    i = unsafe { to_spi_internal!((*shost).transportt) };
    starget = to_scsi_target!(dev);
    if (unsafe { (*(*i).f).deny_binding }) != None
        && (unsafe { (*(*i).f).deny_binding.unwrap()(starget) }) != 0 {
        return 0;
    }
    ((unsafe { core::ptr::addr_of_mut!((*i).t.target_attrs.ac) }) == cont) as i32
}

static mut spi_transport_class: transport_class = transport_class {
    class: class {
        name: c"spi_transport".as_ptr() as *const u8,
        ..class::ZERO
    },
    setup: Some(spi_setup_transport_attrs),
    configure: Some(spi_target_configure),
    remove: None,
};

static mut spi_device_class: anon_transport_class = anon_transport_class {
    tclass: transport_class {
        configure: Some(spi_device_configure),
        ..transport_class::ZERO
    },
    container: {
        let mut __t0: attribute_container = unsafe { core::mem::zeroed() };
        __t0.r#match = Some(spi_device_match);
        __t0
    },
};

static mut host_attributes: __SlateAlign16<[*mut attribute; 4]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_signalling.attr),
            core::ptr::addr_of_mut!(dev_attr_host_width.attr),
            core::ptr::addr_of_mut!(dev_attr_hba_id.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static mut host_attribute_group: attribute_group = {
    let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
    __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
        attrs: unsafe {
            core::ptr::addr_of_mut!(host_attributes.0) as *mut *mut attribute
        },
    };
    __t0
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_host_configure")]
extern "C" fn spi_host_configure(
    tc: *mut transport_container,
    dev: *mut device,
    cdev: *mut device,
) -> i32 {
    let kobj: *mut kobject = unsafe { core::ptr::addr_of_mut!((*cdev).kobj) };
    let shost: *mut Scsi_Host = transport_class_to_shost!(cdev);
    let si: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    let attr: *mut attribute = unsafe {
        core::ptr::addr_of_mut!(dev_attr_signalling.attr)
    };
    let mut rc: i32 = 0;
    if (unsafe { (*(*si).f).set_signalling }) != None {
        rc = unsafe {
            sysfs_chmod_file(
                kobj,
                attr as *const attribute,
                (((*attr).mode as i32) | S_IWUSR) as u16,
            )
        };
    }
    rc
}

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.target_attribute_is_visible")]
extern "C" fn target_attribute_is_visible(
    kobj: *mut kobject,
    attr: *mut attribute,
    i: i32,
) -> u16 {
    let cdev: *mut device = container_of__4!(kobj, device);
    let starget: *mut scsi_target = transport_class_to_starget!(cdev);
    let shost: *mut Scsi_Host = transport_class_to_shost!(cdev);
    let si: *mut spi_internal = unsafe { to_spi_internal!((*shost).transportt) };
    if attr == unsafe { core::ptr::addr_of_mut!(dev_attr_period.attr) }
        && spi_support_sync!(starget) != 0 {
        return TARGET_ATTRIBUTE_HELPER__2!(si) as u16;
    } else {
        if attr == unsafe { core::ptr::addr_of_mut!(dev_attr_min_period.attr) }
            && spi_support_sync!(starget) != 0 {
            return TARGET_ATTRIBUTE_HELPER__2!(si) as u16;
        } else {
            if attr == unsafe { core::ptr::addr_of_mut!(dev_attr_offset.attr) }
                && spi_support_sync!(starget) != 0 {
                return TARGET_ATTRIBUTE_HELPER__4!(si) as u16;
            } else {
                if attr == unsafe { core::ptr::addr_of_mut!(dev_attr_max_offset.attr) }
                    && spi_support_sync!(starget) != 0 {
                    return TARGET_ATTRIBUTE_HELPER__4!(si) as u16;
                } else {
                    if attr == unsafe { core::ptr::addr_of_mut!(dev_attr_width.attr) }
                        && spi_support_wide!(starget) != 0 {
                        return TARGET_ATTRIBUTE_HELPER__3!(si) as u16;
                    } else {
                        if attr
                            == unsafe {
                                core::ptr::addr_of_mut!(dev_attr_max_width.attr)
                            } && spi_support_wide!(starget) != 0 {
                            return TARGET_ATTRIBUTE_HELPER__3!(si) as u16;
                        } else {
                            if attr
                                == unsafe { core::ptr::addr_of_mut!(dev_attr_iu.attr) }
                                && spi_support_ius!(starget) != 0 {
                                return TARGET_ATTRIBUTE_HELPER!(si) as u16;
                            } else {
                                if attr
                                    == unsafe { core::ptr::addr_of_mut!(dev_attr_max_iu.attr) }
                                    && spi_support_ius!(starget) != 0 {
                                    return TARGET_ATTRIBUTE_HELPER!(si) as u16;
                                } else {
                                    if attr
                                        == unsafe { core::ptr::addr_of_mut!(dev_attr_dt.attr) }
                                        && spi_support_dt!(starget) != 0 {
                                        return TARGET_ATTRIBUTE_HELPER__8!(si) as u16;
                                    } else {
                                        if attr
                                            == unsafe { core::ptr::addr_of_mut!(dev_attr_qas.attr) }
                                            && spi_support_qas!(starget) != 0 {
                                            return TARGET_ATTRIBUTE_HELPER__5!(si) as u16;
                                        } else {
                                            if attr
                                                == unsafe { core::ptr::addr_of_mut!(dev_attr_max_qas.attr) }
                                                && spi_support_qas!(starget) != 0 {
                                                return TARGET_ATTRIBUTE_HELPER__5!(si) as u16;
                                            } else {
                                                if attr
                                                    == unsafe { core::ptr::addr_of_mut!(dev_attr_wr_flow.attr) }
                                                    && spi_support_ius!(starget) != 0 {
                                                    return TARGET_ATTRIBUTE_HELPER__6!(si) as u16;
                                                } else {
                                                    if attr
                                                        == unsafe { core::ptr::addr_of_mut!(dev_attr_rd_strm.attr) }
                                                        && spi_support_ius!(starget) != 0 {
                                                        return TARGET_ATTRIBUTE_HELPER__11!(si) as u16;
                                                    } else {
                                                        if attr
                                                            == unsafe { core::ptr::addr_of_mut!(dev_attr_rti.attr) }
                                                            && spi_support_ius!(starget) != 0 {
                                                            return TARGET_ATTRIBUTE_HELPER__10!(si) as u16;
                                                        } else {
                                                            if attr
                                                                == unsafe {
                                                                    core::ptr::addr_of_mut!(dev_attr_pcomp_en.attr)
                                                                } && spi_support_ius!(starget) != 0 {
                                                                return TARGET_ATTRIBUTE_HELPER__7!(si) as u16;
                                                            } else {
                                                                if attr
                                                                    == unsafe {
                                                                        core::ptr::addr_of_mut!(dev_attr_hold_mcs.attr)
                                                                    } && spi_support_ius!(starget) != 0 {
                                                                    return TARGET_ATTRIBUTE_HELPER__9!(si) as u16;
                                                                } else {
                                                                    if attr
                                                                        == unsafe {
                                                                            core::ptr::addr_of_mut!(dev_attr_revalidate.attr)
                                                                        } {
                                                                        return S_IWUSR as u16;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    0
}

static mut target_attributes: __SlateAlign16<[*mut attribute; 18]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_period.attr),
            core::ptr::addr_of_mut!(dev_attr_min_period.attr),
            core::ptr::addr_of_mut!(dev_attr_offset.attr),
            core::ptr::addr_of_mut!(dev_attr_max_offset.attr),
            core::ptr::addr_of_mut!(dev_attr_width.attr),
            core::ptr::addr_of_mut!(dev_attr_max_width.attr),
            core::ptr::addr_of_mut!(dev_attr_iu.attr),
            core::ptr::addr_of_mut!(dev_attr_max_iu.attr),
            core::ptr::addr_of_mut!(dev_attr_dt.attr),
            core::ptr::addr_of_mut!(dev_attr_qas.attr),
            core::ptr::addr_of_mut!(dev_attr_max_qas.attr),
            core::ptr::addr_of_mut!(dev_attr_wr_flow.attr),
            core::ptr::addr_of_mut!(dev_attr_rd_strm.attr),
            core::ptr::addr_of_mut!(dev_attr_rti.attr),
            core::ptr::addr_of_mut!(dev_attr_pcomp_en.attr),
            core::ptr::addr_of_mut!(dev_attr_hold_mcs.attr),
            core::ptr::addr_of_mut!(dev_attr_revalidate.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static mut target_attribute_group: attribute_group = attribute_group {
    __slate_anon_1: __SlateRecord_sysfs_h_107 {
        is_visible: Some(target_attribute_is_visible),
    },
    __slate_anon_4: __SlateRecord_sysfs_h_118 {
        attrs: unsafe {
            core::ptr::addr_of_mut!(target_attributes.0) as *mut *mut attribute
        },
    },
    ..attribute_group::ZERO
};

#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_target_configure")]
extern "C" fn spi_target_configure(
    tc: *mut transport_container,
    dev: *mut device,
    cdev: *mut device,
) -> i32 {
    let kobj: *mut kobject = unsafe { core::ptr::addr_of_mut!((*cdev).kobj) };
    // force an update based on parameters read from the device
    unsafe {
        sysfs_update_group(
            kobj,
            core::ptr::addr_of_mut!(target_attribute_group) as *const attribute_group,
        )
    };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_attach_transport")]
extern "C" fn spi_attach_transport(
    ft: *mut spi_function_template,
) -> *mut scsi_transport_template {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __v0: *mut spi_internal;
    let __obj_size: u64 = size_mul(core::mem::size_of::<spi_internal>() as u64, 1u64);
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
    __v0 = __v1 as *mut spi_internal;
    let i: *mut spi_internal = __v0;
    if unlikely!(i.is_null()) != 0 {
        return core::ptr::null_mut::<scsi_transport_template>();
    }
    unsafe {
        (*i).t.target_attrs.ac.class = core::ptr::addr_of_mut!(spi_transport_class.class);
        (*i).t.target_attrs.ac.grp = core::ptr::addr_of_mut!(target_attribute_group)
            as *const attribute_group;
        (*i).t.target_attrs.ac.r#match = Some(spi_target_match);
    }
    transport_container_register(
        unsafe { core::ptr::addr_of_mut!((*i).t.target_attrs) },
    );
    unsafe {
        (*i).t.target_size = core::mem::size_of::<spi_transport_attrs>() as i32;
        (*i).t.host_attrs.ac.class = core::ptr::addr_of_mut!(spi_host_class.class);
        (*i).t.host_attrs.ac.grp = core::ptr::addr_of_mut!(host_attribute_group)
            as *const attribute_group;
        (*i).t.host_attrs.ac.r#match = Some(spi_host_match);
    }
    transport_container_register(unsafe { core::ptr::addr_of_mut!((*i).t.host_attrs) });
    unsafe {
        (*i).t.host_size = core::mem::size_of::<spi_host_attrs>() as i32;
        (*i).f = ft;
    }
    unsafe { core::ptr::addr_of_mut!((*i).t) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_attach_transport_687: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut spi_function_template) -> *mut scsi_transport_template>, *mut ()>(
        Some(spi_attach_transport),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.scsi_transport_spi.spi_release_transport")]
extern "C" fn spi_release_transport(t: *mut scsi_transport_template) {
    let i: *mut spi_internal = to_spi_internal!(t);
    transport_container_unregister(
        unsafe { core::ptr::addr_of_mut!((*i).t.target_attrs) },
    );
    transport_container_unregister(
        unsafe { core::ptr::addr_of_mut!((*i).t.host_attrs) },
    );
    unsafe { kfree(i as *const ()) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_release_transport_688: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut scsi_transport_template)>, *mut ()>(
        Some(spi_release_transport),
    )
};

#[unsafe(link_section = ".init.text")]
extern "C" fn spi_transport_init() -> i32 {
    let mut error: i32 = unsafe {
        scsi_dev_info_add_list(
            SCSI_DEVINFO_SPI,
            c"SCSI Parallel Transport Class".as_ptr() as *const u8,
        )
    };
    if error == 0 {
        let mut i: i32 = 0;
        i = 0;
        while !::slate_support::opaque_is_null(
            unsafe { spi_static_device_list.0[i as usize].vendor },
        ) {
            unsafe {
                scsi_dev_info_list_add_keyed(
                    1i32,
                    spi_static_device_list.0[i as usize].vendor,
                    spi_static_device_list.0[i as usize].model,
                    core::ptr::null_mut::<u8>(),
                    spi_static_device_list.0[i as usize].flags,
                    SCSI_DEVINFO_SPI,
                )
            };
            i = i.wrapping_add(1);
        } // compatible
    }
    error = unsafe {
        transport_class_register(core::ptr::addr_of_mut!(spi_transport_class))
    };
    if error != 0 {
        return error;
    }
    unsafe { anon_transport_class_register(core::ptr::addr_of_mut!(spi_device_class)) };
    unsafe { transport_class_register(core::ptr::addr_of_mut!(spi_host_class)) }
}

#[unsafe(link_section = ".exit.text")]
extern "C" fn spi_transport_exit() {
    unsafe { transport_class_unregister(core::ptr::addr_of_mut!(spi_transport_class)) };
    unsafe {
        anon_transport_class_unregister(core::ptr::addr_of_mut!(spi_device_class))
    };
    unsafe { transport_class_unregister(core::ptr::addr_of_mut!(spi_host_class)) };
    unsafe { scsi_dev_info_remove_list(SCSI_DEVINFO_SPI) };
}

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_689: [u8; 39] = *b"scsi_transport_spi.author=Martin Hicks\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_690: [u8; 56] = *b"scsi_transport_spi.description=SPI Transport Attributes\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_691: [u8; 56] = *b"scsi_transport_spi.file=drivers/scsi/scsi_transport_spi\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_692: [u8; 31] = *b"scsi_transport_spi.license=GPL\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_spi_transport_init_694: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(spi_transport_init),
    )
};

#[unsafe(link_section = ".exitcall.exit")]
static mut __exitcall_spi_transport_exit: Option<unsafe extern "C" fn()> = Some(
    spi_transport_exit,
);

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_transport_container_unregister_0: [u8; 1] = *b"\0";

static __slate_asm_string_transport_container_unregister_1: [u8; 61] = *b"/home/takashi/c-corpus/linux/include/linux/transport_class.h\0";
