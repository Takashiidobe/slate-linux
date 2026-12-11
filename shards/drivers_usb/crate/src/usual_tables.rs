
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
//! Driver for USB Mass Storage devices
//! Usual Tables File for usb-storage and libusual
//!
//! Copyright (C) 2009 Alan Stern (stern@rowland.harvard.edu)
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
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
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
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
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
//! Internal kernel timer frequency
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! strlen("ratelimit") + 1
//! label
//! Prevent speculative execution past this barrier.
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
//! This counts to 15. Any more, it will return 16th argument.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Defines x86 CPU feature bits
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
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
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
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! list_entry - get the struct for this entry
//! @ptr:	the &struct list_head pointer.
//! @type:	the type of the struct this is embedded in.
//! @member:	the name of the list_head within the struct.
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
//! writeable
//! 4th level page in 5-level paging case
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
//! GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
//! __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
//! entry starting with bit 0. Bit is set if the combination is not
//! allowed.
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
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! USB directions
//!
//! This bit flag is used in endpoint descriptors' bEndpointAddress field.
//! It's also one of three fields in control requests bRequestType.
//! The microseconds/nanosecond delay multiplicators are used to convert a
//! constant microseconds/nanoseconds value to a value which can be used by the
//! architectures specific implementation to transform it into loops.
//! Generate SD flag indexes
//! Resource type
//! Runtime PM flag argument bits
//! Static flag definitions.  We use this roundabout technique so that the
//! proc_info() routine can automatically display a message for each flag.
//! Typically, flash devices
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
// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
// bool and also pointer types.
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
// container_of_const - cast a member of a structure out to the containing
// 			structure and preserve the const-ness of the pointer
// @ptr:		the pointer to the member
// @type:		the type of the container struct this is embedded in.
// @member:		the name of the member within the struct.
//
// Always prefer container_of_const() instead of container_of() in new code.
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
// Atomic operations are already serializing on x86
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Concatenate two parameters, but allow them to be expanded beforehand.
// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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
// clamp - return a value clamped to a given range with typechecking
// @val: current value
// @lo: lowest allowable value
// @hi: highest allowable value
//
// This macro checks @val/@lo/@hi to make sure they have compatible
// signedness.
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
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
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
// No such file or directory
// I/O error
// Argument list too long
// Try again
// Out of memory
// Bad address
// Device or resource busy
// No such device
// Invalid argument
// Text file busy
// No space left on device
// Operation not supported on transport endpoint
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
// Set the IDR flag and the IDR_FREE tag
// The maximum constant udelay/ndelay value picked out of thin air to prevent
// too long constant udelays/ndelays.
// Generate SD flag bits
// Resource extended types
// No address assigned yet
// Request is asynchronous
// Increment/decrement the
// usage_count
// Use autosuspend_delay
// Succeed if runtime PM is disabled
// allow access to only LUN 0
// unusual_devs entry is necessary
// supports multiple targets
// INQUIRY response needs faking
// READ CAPACITY response too big
// reported residue is wrong
// Uses 32-byte CBW length
// PREVENT/ALLOW not supported
// Need delay after Command phase
// Don't check for write-protect
// Sets max_sectors to 64
// Don't claim device
// sometimes sizes is too big
// Sets max_sectors to arch min
// Ignore tag mismatch in bulk operations
// Sane Sense (> 18 bytes)
// READ CAPACITY response is correct
// Bad Sense (never more than 18 bytes)
// cannot handle READ_DISC_INFO
// cannot handle READ_CAPACITY_16
// Initial READ(10) (and others) must be retried
// Write Cache status is not available
// cannot handle READ_CAPACITY_10
// Device advertises UAS but it is broken
// Cannot handle FUA in WRITE or READ CDBs
// Cannot handle ATA_12 or ATA_16 CDBs
// Cannot handle MI_REPORT_SUPPORTED_OPERATION_CODES
// Sets max_sectors to 240
// Cannot handle REPORT_LUNS
// lies about caching, so always sync
// Cannot handle WRITE_SAME
// Do REQUEST_SENSE after SYNCHRONIZE_CACHE
// CD-ROM
// QIC-157 Tapes
// Floppy
// Removable media
// Transparent
// Control/Bulk/Interrupt
// Control/Bulk w/o interrupt
// bulk only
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
const ENXIO: i32 = 6i32;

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
macro_rules! __native_word__4 {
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
                    .wrapping_offset(-(offsetof!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

macro_rules! interface_to_usbdev {
    ($intf:expr) => {
        __intf_to_usbdev($intf)
    };
}

/// Subtract two ktime_t variables. rem = lhs -rhs:
macro_rules! ktime_sub {
    ($lhs:expr, $rhs:expr) => {
        $lhs.wrapping_sub($rhs)
    };
}

macro_rules! offsetof {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, dev) as u64
    };
}

macro_rules! to_usb_device {
    ($__dev:expr) => {
        container_of!($__dev, usb_device)
    };
}

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_34();
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
}

// generic data direction definitions
// The type of an index into the pagecache.
/// Optional: only supported since gcc >= 15, clang >= 19
///
///   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
/// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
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
struct lockdep_map {}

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
struct raw_spinlock {
    raw_lock: qspinlock,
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
            unsafe { __compiletime_assert_34() };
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
    __slate_bits_0: __slate_bits::__SlateBits100U0,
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
    __slate_bits_0: __slate_bits::__SlateBits105U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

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
    __slate_bits_0: __slate_bits::__SlateBits106U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_ranges {
    cs_ranges: [futex_unlock_cs_range; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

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
struct posix_cputimers_work {
    work: callback_head,
    mutex: mutex,
    scheduled: u32,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct unwind_cache {
    unwind_completed: u64,
    nr_entries: u32,
    entries: [u64; 0],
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
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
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
    __slate_bits_0: __slate_bits::__SlateBits254U0,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmap_ctrl {}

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
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_file {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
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
struct rw_semaphore {
    count: __SlateRecord_types_h_195,
    owner: __SlateRecord_types_h_195,
    osq: optimistic_spin_queue,
    wait_lock: raw_spinlock,
    first_waiter: *mut rwsem_waiter,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swait_queue_head {
    lock: raw_spinlock,
    task_list: list_head,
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
struct delayed_work {
    work: work_struct,
    timer: timer_list,
    wq: *mut workqueue_struct,
    cpu: i32,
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
struct gendisk {}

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
struct vm_struct {}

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
struct user_namespace {}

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
struct uprobe {}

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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits378U0,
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

// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1169 {
    __mm_flags: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mm_struct {
    __slate_anon_0: __SlateRecord_mm_types_h_1176,
    flexible_array: [u8; 0],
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
struct ldt_struct {}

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
struct mem_cgroup {}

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
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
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
struct folio_queue {}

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
union key_payload {
    rcu_data0: *mut (),
    data: [*mut (); 4],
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
struct mnt_idmap {}

fn hrtimer_restart(timer: *mut hrtimer) {
    hrtimer_start_expires(timer, HRTIMER_MODE_ABS);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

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
struct key_type {}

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
struct core_thread {
    task: *mut task_struct,
    next: *mut core_thread,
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
struct core_state {
    nr_threads: __SlateRecord_types_h_188,
    dumper: core_thread,
    startup: completion,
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
    __slate_bits_0: __slate_bits::__SlateBits257U0,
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
    if !(__native_word__4!()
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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

// 192 bytes
#[repr(C)]
#[derive(Clone, Copy)]
union shortname_store {
    string: [u8; 40],
    words: [u64; 5],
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
struct vfsmount {
    mnt_root: *mut dentry,
    mnt_sb: *mut super_block,
    mnt_flags: i32,
    mnt_idmap: *mut mnt_idmap,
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
struct fs_context {}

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
struct __SlateRecord_file_ref_h_46 {
    refcnt: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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
struct posix_acl {}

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
struct io_uring_cmd {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_common {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
    __slate_bits_0: __slate_bits::__SlateBits587U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
    __slate_bits_0: __slate_bits::__SlateBits531U0,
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
struct kernel_param_ops {
    flags: u32,
    set: Option<unsafe extern "C" fn(*const u8, *const kernel_param) -> i32>,
    get: Option<unsafe extern "C" fn(*mut u8, *const kernel_param) -> i32>,
    free: Option<unsafe extern "C" fn(*mut ())>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_param_attrs {}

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

// Format: __mod_device_table__kmod_<modname>__<type>__<name>
// Parts of the string `__kmod_` and `__` are used as delimiters when parsing
// a symbol in file2alias.c
// Creates an alias so file2alias.c can find device table.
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
struct usb_device_id {
    match_flags: u16,
    idVendor: u16,
    idProduct: u16,
    bcdDevice_lo: u16,
    bcdDevice_hi: u16,
    bDeviceClass: u8,
    bDeviceSubClass: u8,
    bDeviceProtocol: u8,
    bInterfaceClass: u8,
    bInterfaceSubClass: u8,
    bInterfaceProtocol: u8,
    bInterfaceNumber: u8,
    driver_info: u64,
}

// to device
// to host
// Status Type
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_device_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bcdUSB: u16,
    bDeviceClass: u8,
    bDeviceSubClass: u8,
    bDeviceProtocol: u8,
    bMaxPacketSize0: u8,
    idVendor: u16,
    idProduct: u16,
    bcdDevice: u16,
    iManufacturer: u8,
    iProduct: u8,
    iSerialNumber: u8,
    bNumConfigurations: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_config_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    wTotalLength: u16,
    bNumInterfaces: u8,
    bConfigurationValue: u8,
    iConfiguration: u8,
    bmAttributes: u8,
    bMaxPower: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_interface_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bInterfaceNumber: u8,
    bAlternateSetting: u8,
    bNumEndpoints: u8,
    bInterfaceClass: u8,
    bInterfaceSubClass: u8,
    bInterfaceProtocol: u8,
    iInterface: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_endpoint_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bEndpointAddress: u8,
    bmAttributes: u8,
    wMaxPacketSize: u16,
    bInterval: u8,
    bRefresh: u8,
    bSynchAddress: u8,
}

// Endpoints
// in bEndpointAddress
// in bmAttributes
// The USB 3.0 spec redefines bits 5:4 of bmAttributes as interrupt ep type.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_eusb2_isoc_ep_comp_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    wMaxPacketSize: u16,
    dwBytesPerInterval: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_ch9_h_1010 {
    legacy_padding: u32,
    __slate_anon_1: __SlateRecord_ch9_h_1013,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ch9_h_1013 {
    __empty_bmSublinkSpeedAttr: __SlateRecord_ch9_h_1013_2,
    bmSublinkSpeedAttr: [u32; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_ch9_h_1013_2 {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_ssp_isoc_ep_comp_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    wReseved: u16,
    dwBytesPerInterval: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_ss_ep_comp_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bMaxBurst: u8,
    bmAttributes: u8,
    wBytesPerInterval: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_interface_assoc_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bFirstInterface: u8,
    bInterfaceCount: u8,
    bFunctionClass: u8,
    bFunctionSubClass: u8,
    bFunctionProtocol: u8,
    iFunction: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_bos_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    wTotalLength: u16,
    bNumDeviceCaps: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_ext_cap_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bDevCapabilityType: u8,
    bmAttributes: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_ss_cap_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bDevCapabilityType: u8,
    bmAttributes: u8,
    wSpeedSupported: u16,
    bFunctionalitySupport: u8,
    bU1devExitLat: u8,
    bU2DevExitLat: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_ss_container_id_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bDevCapabilityType: u8,
    bReserved: u8,
    ContainerID: [u8; 16],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct usb_ssp_cap_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bDevCapabilityType: u8,
    bReserved: u8,
    bmAttributes: u32,
    wFunctionalitySupport: u16,
    wReserved: u16,
    __slate_anon_7: __SlateRecord_ch9_h_1010,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fwnode_handle {}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_ptm_cap_descriptor {
    bLength: u8,
    bDescriptorType: u8,
    bDevCapabilityType: u8,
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
    __slate_bits_0: __slate_bits::__SlateBits654U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits654U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits654U2,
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
    __slate_bits_3: __slate_bits::__SlateBits654U3,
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
struct ep_device {}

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
struct device_link {
    supplier: *mut device,
    s_node: list_head,
    consumer: *mut device,
    c_node: list_head,
    link_dev: device,
    status: i32,
    flags: u32,
    rpm_active: refcount_struct,
    kref: kref,
    rm_work: work_struct,
    supplier_preactivated: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mon_bus {}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_tt {}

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
    __slate_bits_0: __slate_bits::__SlateBits651U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_host_endpoint {
    desc: usb_endpoint_descriptor,
    ss_ep_comp: usb_ss_ep_comp_descriptor,
    ssp_isoc_ep_comp: usb_ssp_isoc_ep_comp_descriptor,
    eusb2_isoc_ep_comp: usb_eusb2_isoc_ep_comp_descriptor,
    urb_list: list_head,
    hcpriv: *mut (),
    ep_dev: *mut ep_device,
    extra: *mut u8,
    extralen: i32,
    enabled: i32,
    streams: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_host_interface {
    desc: usb_interface_descriptor,
    extralen: i32,
    extra: *mut u8,
    endpoint: *mut usb_host_endpoint,
    string: *mut u8,
}

const HRTIMER_MODE_ABS: u32 = 0;

const US_FL_SINGLE_LUN: u32 = 1;

const US_FL_NEED_OVERRIDE: u32 = 2;

const US_FL_SCM_MULT_TARG: u32 = 4;

const US_FL_FIX_INQUIRY: u32 = 8;

const US_FL_FIX_CAPACITY: u32 = 16;

const US_FL_IGNORE_RESIDUE: u32 = 32;

const US_FL_BULK32: u32 = 64;

const US_FL_NOT_LOCKABLE: u32 = 128;

const US_FL_GO_SLOW: u32 = 256;

const US_FL_NO_WP_DETECT: u32 = 512;

const US_FL_MAX_SECTORS_64: u32 = 1024;

const US_FL_IGNORE_DEVICE: u32 = 2048;

const US_FL_CAPACITY_HEURISTICS: u32 = 4096;

const US_FL_MAX_SECTORS_MIN: u32 = 8192;

const US_FL_BULK_IGNORE_TAG: u32 = 16384;

const US_FL_SANE_SENSE: u32 = 32768;

const US_FL_CAPACITY_OK: u32 = 65536;

const US_FL_BAD_SENSE: u32 = 131072;

const US_FL_NO_READ_DISC_INFO: u32 = 262144;

const US_FL_NO_READ_CAPACITY_16: u32 = 524288;

const US_FL_INITIAL_READ10: u32 = 1048576;

const US_FL_WRITE_CACHE: u32 = 2097152;

const US_FL_NEEDS_CAP16: u32 = 4194304;

const US_FL_IGNORE_UAS: u32 = 8388608;

const US_FL_BROKEN_FUA: u32 = 16777216;

const US_FL_NO_ATA_1X: u32 = 33554432;

const US_FL_NO_REPORT_OPCODES: u32 = 67108864;

const US_FL_ALWAYS_SYNC: u32 = 536870912;

const US_FL_SENSE_AFTER_SYNC: u32 = 2147483648;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits254U0 {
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
    pub struct __SlateBits257U0 {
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
    pub struct __SlateBits100U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits106U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits587U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits531U0 {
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
    pub struct __SlateBits105U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits378U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits654U0 {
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
    pub struct __SlateBits651U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits654U1 {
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
    pub struct __SlateBits654U2 {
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
    pub struct __SlateBits654U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits700U0 {
        #[bits(1)]
        pub is_b_host: u32,
        #[bits(1)]
        pub b_hnp_enable: u32,
        #[bits(1)]
        pub no_stop_on_short: u32,
        #[bits(1)]
        pub no_sg_constraint: u32,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits696U0 {
        #[bits(1)]
        pub sysfs_files_created: u32,
        #[bits(1)]
        pub ep_devs_created: u32,
        #[bits(1)]
        pub unregistering: u32,
        #[bits(1)]
        pub needs_remote_wakeup: u32,
        #[bits(1)]
        pub needs_altsetting0: u32,
        #[bits(1)]
        pub needs_binding: u32,
        #[bits(1)]
        pub resetting_device: u32,
        #[bits(1)]
        pub authorized: u32,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits690U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits690U1 {
        #[bits(1)]
        pub do_remote_wakeup: u32,
        #[bits(1)]
        pub reset_resume: u32,
        #[bits(1)]
        pub port_is_suspended: u32,
        #[bits(1)]
        pub offload_pm_locked: u32,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits690U2 {
        #[bits(1)]
        pub use_generic_driver: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits100U0 {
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

impl __slate_bits::__SlateBits105U0 {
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

impl __slate_bits::__SlateBits690U0 {
    const fn __get_can_submit(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 1) as u32
    }
    const fn __set_can_submit(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 1, value as u128)
    }
    const fn __get_persist_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 1, 1) as u32
    }
    const fn __set_persist_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 1, 1, value as u128)
    }
    const fn __get_reset_in_progress(&self) -> u32 {
        bitint::load_bits(&self.bytes, 2, 1) as u32
    }
    const fn __set_reset_in_progress(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 2, 1, value as u128)
    }
    const fn __get_have_langid(&self) -> u32 {
        bitint::load_bits(&self.bytes, 3, 1) as u32
    }
    const fn __set_have_langid(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 3, 1, value as u128)
    }
    const fn __get_authorized(&self) -> u32 {
        bitint::load_bits(&self.bytes, 4, 1) as u32
    }
    const fn __set_authorized(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 4, 1, value as u128)
    }
    const fn __get_authenticated(&self) -> u32 {
        bitint::load_bits(&self.bytes, 5, 1) as u32
    }
    const fn __set_authenticated(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_lpm_capable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 6, 1) as u32
    }
    const fn __set_lpm_capable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 6, 1, value as u128)
    }
    const fn __get_lpm_devinit_allow(&self) -> u32 {
        bitint::load_bits(&self.bytes, 7, 1) as u32
    }
    const fn __set_lpm_devinit_allow(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 7, 1, value as u128)
    }
    const fn __get_usb2_hw_lpm_capable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 1) as u32
    }
    const fn __set_usb2_hw_lpm_capable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_usb2_hw_lpm_besl_capable(&self) -> u32 {
        bitint::load_bits(&self.bytes, 9, 1) as u32
    }
    const fn __set_usb2_hw_lpm_besl_capable(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 9, 1, value as u128)
    }
    const fn __get_usb2_hw_lpm_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 10, 1) as u32
    }
    const fn __set_usb2_hw_lpm_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 10, 1, value as u128)
    }
    const fn __get_usb2_hw_lpm_allowed(&self) -> u32 {
        bitint::load_bits(&self.bytes, 11, 1) as u32
    }
    const fn __set_usb2_hw_lpm_allowed(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 11, 1, value as u128)
    }
    const fn __get_usb3_lpm_u1_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 12, 1) as u32
    }
    const fn __set_usb3_lpm_u1_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_usb3_lpm_u2_enabled(&self) -> u32 {
        bitint::load_bits(&self.bytes, 13, 1) as u32
    }
    const fn __set_usb3_lpm_u2_enabled(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 13, 1, value as u128)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_interface {
    altsetting: *mut usb_host_interface,
    cur_altsetting: *mut usb_host_interface,
    num_altsetting: u32,
    intf_assoc: *mut usb_interface_assoc_descriptor,
    minor: i32,
    condition: u32,
    __slate_bits_0: __slate_bits::__SlateBits696U0,
    wireless_status: u32,
    wireless_status_work: work_struct,
    dev: device,
    usb_dev: *mut device,
    reset_ws: work_struct,
}

// this maximum is arbitrary
#[repr(C)]
#[derive(Clone, Copy)]
struct usb_interface_cache {
    num_altsetting: u32,
    r#ref: kref,
    altsetting: [usb_host_interface; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_host_config {
    desc: usb_config_descriptor,
    string: *mut u8,
    intf_assoc: [*mut usb_interface_assoc_descriptor; 16],
    interface: [*mut usb_interface; 32],
    intf_cache: [*mut usb_interface_cache; 32],
    extra: *mut u8,
    extralen: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_host_bos {
    desc: *mut usb_bos_descriptor,
    ext_cap: *mut usb_ext_cap_descriptor,
    ss_cap: *mut usb_ss_cap_descriptor,
    ssp_cap: *mut usb_ssp_cap_descriptor,
    ss_id: *mut usb_ss_container_id_descriptor,
    ptm_cap: *mut usb_ptm_cap_descriptor,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_bus {
    controller: *mut device,
    sysdev: *mut device,
    busnum: i32,
    bus_name: *const u8,
    uses_pio_for_control: u8,
    otg_port: u8,
    __slate_bits_0: __slate_bits::__SlateBits700U0,
    sg_tablesize: u32,
    devnum_next: i32,
    devnum_next_mutex: mutex,
    devmap: [u64; 2],
    root_hub: *mut usb_device,
    hs_companion: *mut usb_bus,
    bandwidth_allocated: i32,
    bandwidth_int_reqs: i32,
    bandwidth_isoc_reqs: i32,
    resuming_ports: u32,
    mon_bus: *mut mon_bus,
    monitored: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb2_lpm_parameters {
    besl: u32,
    timeout: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb3_lpm_parameters {
    mel: u32,
    pel: u32,
    sel: u32,
    timeout: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct usb_device {
    devnum: i32,
    devpath: [u8; 16],
    route: u32,
    state: u32,
    speed: u32,
    rx_lanes: u32,
    tx_lanes: u32,
    ssp_rate: u32,
    tt: *mut usb_tt,
    ttport: i32,
    toggle: [u32; 2],
    parent: *mut usb_device,
    bus: *mut usb_bus,
    ep0: usb_host_endpoint,
    dev: device,
    descriptor: usb_device_descriptor,
    bos: *mut usb_host_bos,
    config: *mut usb_host_config,
    actconfig: *mut usb_host_config,
    ep_in: [*mut usb_host_endpoint; 16],
    ep_out: [*mut usb_host_endpoint; 16],
    rawdescriptors: *mut *mut u8,
    bus_mA: u16,
    portnum: u8,
    level: u8,
    devaddr: u8,
    __slate_bits_0: __slate_bits::__SlateBits690U0,
    string_langid: i32,
    product: *mut u8,
    manufacturer: *mut u8,
    serial: *mut u8,
    filelist: list_head,
    maxchild: i32,
    quirks: u32,
    urbnum: __SlateRecord_types_h_188,
    active_duration: u64,
    connect_time: u64,
    __slate_bits_1: __slate_bits::__SlateBits690U1,
    offload_usage: i32,
    offload_lock: spinlock,
    tunnel_mode: u32,
    usb4_link: *mut device_link,
    slot_id: i32,
    l1_params: usb2_lpm_parameters,
    u1_params: usb3_lpm_parameters,
    u2_params: usb3_lpm_parameters,
    lpm_disable_count: u32,
    hub_delay: u16,
    __slate_bits_2: __slate_bits::__SlateBits690U2,
}

fn __intf_to_usbdev(intf: *mut usb_interface) -> *mut usb_device {
    unsafe { to_usb_device!((*intf).dev.parent) }
}

fn __intf_to_usbdev_const(intf: &usb_interface) -> *const usb_device {
    container_of!((*intf).dev.parent as *const device, usb_device) as *const usb_device
}

// USB_DEVICE_VER - describe a specific usb device with a version range
// @vend: the 16 bit USB Vendor ID
// @prod: the 16 bit USB Product ID
// @lo: the bcdDevice_lo value
// @hi: the bcdDevice_hi value
//
// This macro is used to create a struct usb_device_id that matches a
// specific device, with a version range.
// USB_INTERFACE_INFO - macro used to describe a class of usb interfaces
// @cl: bInterfaceClass value
// @sc: bInterfaceSubClass value
// @pr: bInterfaceProtocol value
//
// This macro is used to create a struct usb_device_id that matches a
// specific class of interfaces.
// The following flags are used internally by usbcore and HCDs
// Transfer from device to host
// The table of devices
/// Terminating entry
#[unsafe(no_mangle)]
static usb_storage_usb_ids: __SlateAlign16<[usb_device_id; 342]> = __SlateAlign16(
    [
        {
            let mut __t0: usb_device_id = unsafe { core::mem::zeroed() };
            __t0.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t0.idVendor = 0x03ebu16;
            __t0.idProduct = 0x2002u16;
            __t0.bcdDevice_lo = 0x0100u16;
            __t0.bcdDevice_hi = 0x0100u16;
            __t0.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t0
        },
        {
            let mut __t1: usb_device_id = unsafe { core::mem::zeroed() };
            __t1.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t1.idVendor = 0x03eeu16;
            __t1.idProduct = 0x6906u16;
            __t1.bcdDevice_lo = 0x0003u16;
            __t1.bcdDevice_hi = 0x0003u16;
            __t1.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t1
        },
        {
            let mut __t2: usb_device_id = unsafe { core::mem::zeroed() };
            __t2.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t2.idVendor = 0x03f0u16;
            __t2.idProduct = 0x0107u16;
            __t2.bcdDevice_lo = 0x0200u16;
            __t2.bcdDevice_hi = 0x0200u16;
            __t2.driver_info = 0i32 as u64;
            __t2
        },
        {
            let mut __t3: usb_device_id = unsafe { core::mem::zeroed() };
            __t3.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t3.idVendor = 0x03f0u16;
            __t3.idProduct = 0x070cu16;
            __t3.bcdDevice_lo = 0x0000u16;
            __t3.bcdDevice_hi = 0x0000u16;
            __t3.driver_info = US_FL_SANE_SENSE as u64;
            __t3
        },
        {
            let mut __t4: usb_device_id = unsafe { core::mem::zeroed() };
            __t4.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t4.idVendor = 0x03f0u16;
            __t4.idProduct = 0x4002u16;
            __t4.bcdDevice_lo = 0x0001u16;
            __t4.bcdDevice_hi = 0x0001u16;
            __t4.driver_info = US_FL_FIX_CAPACITY as u64;
            __t4
        },
        {
            let mut __t5: usb_device_id = unsafe { core::mem::zeroed() };
            __t5.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t5.idVendor = 0x03f3u16;
            __t5.idProduct = 0x0001u16;
            __t5.bcdDevice_lo = 0x0000u16;
            __t5.bcdDevice_hi = 39321u16;
            __t5.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t5
        },
        {
            let mut __t6: usb_device_id = unsafe { core::mem::zeroed() };
            __t6.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t6.idVendor = 0x0409u16;
            __t6.idProduct = 0x0040u16;
            __t6.bcdDevice_lo = 0x0000u16;
            __t6.bcdDevice_hi = 39321u16;
            __t6.driver_info = US_FL_SINGLE_LUN as u64;
            __t6
        },
        {
            let mut __t7: usb_device_id = unsafe { core::mem::zeroed() };
            __t7.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t7.idVendor = 0x040du16;
            __t7.idProduct = 0x6205u16;
            __t7.bcdDevice_lo = 0x0003u16;
            __t7.bcdDevice_hi = 0x0003u16;
            __t7.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t7
        },
        {
            let mut __t8: usb_device_id = unsafe { core::mem::zeroed() };
            __t8.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t8.idVendor = 0x0411u16;
            __t8.idProduct = 0x001cu16;
            __t8.bcdDevice_lo = 0x0113u16;
            __t8.bcdDevice_hi = 0x0113u16;
            __t8.driver_info = US_FL_FIX_INQUIRY as u64;
            __t8
        },
        {
            let mut __t9: usb_device_id = unsafe { core::mem::zeroed() };
            __t9.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t9.idVendor = 0x0419u16;
            __t9.idProduct = 0x0100u16;
            __t9.bcdDevice_lo = 0x0100u16;
            __t9.bcdDevice_hi = 0x0100u16;
            __t9.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t9
        },
        {
            let mut __t10: usb_device_id = unsafe { core::mem::zeroed() };
            __t10.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t10.idVendor = 0x0419u16;
            __t10.idProduct = 43726u16;
            __t10.bcdDevice_lo = 0x0100u16;
            __t10.bcdDevice_hi = 0x0100u16;
            __t10.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t10
        },
        {
            let mut __t11: usb_device_id = unsafe { core::mem::zeroed() };
            __t11.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t11.idVendor = 0x0419u16;
            __t11.idProduct = 43765u16;
            __t11.bcdDevice_lo = 0x0100u16;
            __t11.bcdDevice_hi = 0x0100u16;
            __t11.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_NOT_LOCKABLE) as u64;
            __t11
        },
        {
            let mut __t12: usb_device_id = unsafe { core::mem::zeroed() };
            __t12.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t12.idVendor = 0x0419u16;
            __t12.idProduct = 43766u16;
            __t12.bcdDevice_lo = 0x0100u16;
            __t12.bcdDevice_hi = 0x0100u16;
            __t12.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t12
        },
        {
            let mut __t13: usb_device_id = unsafe { core::mem::zeroed() };
            __t13.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t13.idVendor = 0x0420u16;
            __t13.idProduct = 0x0001u16;
            __t13.bcdDevice_lo = 0x0100u16;
            __t13.bcdDevice_hi = 0x0100u16;
            __t13.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t13
        },
        {
            let mut __t14: usb_device_id = unsafe { core::mem::zeroed() };
            __t14.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t14.idVendor = 0x0421u16;
            __t14.idProduct = 0x0019u16;
            __t14.bcdDevice_lo = 0x0592u16;
            __t14.bcdDevice_hi = 0x0610u16;
            __t14.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t14
        },
        {
            let mut __t15: usb_device_id = unsafe { core::mem::zeroed() };
            __t15.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t15.idVendor = 0x0421u16;
            __t15.idProduct = 0x042eu16;
            __t15.bcdDevice_lo = 0x0100u16;
            __t15.bcdDevice_hi = 0x0100u16;
            __t15.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_FIX_CAPACITY) as u64;
            __t15
        },
        {
            let mut __t16: usb_device_id = unsafe { core::mem::zeroed() };
            __t16.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t16.idVendor = 0x0421u16;
            __t16.idProduct = 0x0433u16;
            __t16.bcdDevice_lo = 0x0100u16;
            __t16.bcdDevice_hi = 0x0100u16;
            __t16.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_FIX_CAPACITY) as u64;
            __t16
        },
        {
            let mut __t17: usb_device_id = unsafe { core::mem::zeroed() };
            __t17.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t17.idVendor = 0x0421u16;
            __t17.idProduct = 0x0434u16;
            __t17.bcdDevice_lo = 0x0100u16;
            __t17.bcdDevice_hi = 0x0100u16;
            __t17.driver_info = (US_FL_FIX_CAPACITY | US_FL_IGNORE_RESIDUE) as u64;
            __t17
        },
        {
            let mut __t18: usb_device_id = unsafe { core::mem::zeroed() };
            __t18.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t18.idVendor = 0x0421u16;
            __t18.idProduct = 0x0444u16;
            __t18.bcdDevice_lo = 0x0100u16;
            __t18.bcdDevice_hi = 0x0100u16;
            __t18.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_FIX_CAPACITY) as u64;
            __t18
        },
        {
            let mut __t19: usb_device_id = unsafe { core::mem::zeroed() };
            __t19.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t19.idVendor = 0x0421u16;
            __t19.idProduct = 0x0446u16;
            __t19.bcdDevice_lo = 0x0100u16;
            __t19.bcdDevice_hi = 0x0100u16;
            __t19.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_FIX_CAPACITY) as u64;
            __t19
        },
        {
            let mut __t20: usb_device_id = unsafe { core::mem::zeroed() };
            __t20.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t20.idVendor = 0x0421u16;
            __t20.idProduct = 0x044eu16;
            __t20.bcdDevice_lo = 0x0100u16;
            __t20.bcdDevice_hi = 0x0100u16;
            __t20.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_FIX_CAPACITY) as u64;
            __t20
        },
        {
            let mut __t21: usb_device_id = unsafe { core::mem::zeroed() };
            __t21.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t21.idVendor = 0x0421u16;
            __t21.idProduct = 0x047cu16;
            __t21.bcdDevice_lo = 0x0370u16;
            __t21.bcdDevice_hi = 0x0610u16;
            __t21.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t21
        },
        {
            let mut __t22: usb_device_id = unsafe { core::mem::zeroed() };
            __t22.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t22.idVendor = 0x0421u16;
            __t22.idProduct = 0x0492u16;
            __t22.bcdDevice_lo = 0x0452u16;
            __t22.bcdDevice_hi = 39321u16;
            __t22.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t22
        },
        {
            let mut __t23: usb_device_id = unsafe { core::mem::zeroed() };
            __t23.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t23.idVendor = 0x0421u16;
            __t23.idProduct = 0x0495u16;
            __t23.bcdDevice_lo = 0x0370u16;
            __t23.bcdDevice_hi = 0x0370u16;
            __t23.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t23
        },
        {
            let mut __t24: usb_device_id = unsafe { core::mem::zeroed() };
            __t24.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t24.idVendor = 0x0421u16;
            __t24.idProduct = 0x04b9u16;
            __t24.bcdDevice_lo = 0x0350u16;
            __t24.bcdDevice_hi = 0x0350u16;
            __t24.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t24
        },
        {
            let mut __t25: usb_device_id = unsafe { core::mem::zeroed() };
            __t25.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t25.idVendor = 0x0421u16;
            __t25.idProduct = 0x05afu16;
            __t25.bcdDevice_lo = 0x0742u16;
            __t25.bcdDevice_hi = 0x0742u16;
            __t25.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t25
        },
        {
            let mut __t26: usb_device_id = unsafe { core::mem::zeroed() };
            __t26.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t26.idVendor = 0x0421u16;
            __t26.idProduct = 0x06aau16;
            __t26.bcdDevice_lo = 0x1110u16;
            __t26.bcdDevice_hi = 0x1110u16;
            __t26.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t26
        },
        {
            let mut __t27: usb_device_id = unsafe { core::mem::zeroed() };
            __t27.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t27.idVendor = 0x0421u16;
            __t27.idProduct = 0x06c2u16;
            __t27.bcdDevice_lo = 0x0000u16;
            __t27.bcdDevice_hi = 0x0406u16;
            __t27.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t27
        },
        {
            let mut __t28: usb_device_id = unsafe { core::mem::zeroed() };
            __t28.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t28.idVendor = 0x0436u16;
            __t28.idProduct = 0x0005u16;
            __t28.bcdDevice_lo = 0x0100u16;
            __t28.bcdDevice_hi = 0x0100u16;
            __t28.driver_info = US_FL_SINGLE_LUN as u64;
            __t28
        },
        {
            let mut __t29: usb_device_id = unsafe { core::mem::zeroed() };
            __t29.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t29.idVendor = 0x0451u16;
            __t29.idProduct = 0x5416u16;
            __t29.bcdDevice_lo = 0x0100u16;
            __t29.bcdDevice_hi = 0x0100u16;
            __t29.driver_info = US_FL_NEED_OVERRIDE as u64;
            __t29
        },
        {
            let mut __t30: usb_device_id = unsafe { core::mem::zeroed() };
            __t30.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t30.idVendor = 0x0457u16;
            __t30.idProduct = 0x0150u16;
            __t30.bcdDevice_lo = 0x0100u16;
            __t30.bcdDevice_hi = 0x0100u16;
            __t30.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t30
        },
        {
            let mut __t31: usb_device_id = unsafe { core::mem::zeroed() };
            __t31.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t31.idVendor = 0x0457u16;
            __t31.idProduct = 0x0151u16;
            __t31.bcdDevice_lo = 0x0100u16;
            __t31.bcdDevice_hi = 0x0100u16;
            __t31.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t31
        },
        {
            let mut __t32: usb_device_id = unsafe { core::mem::zeroed() };
            __t32.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t32.idVendor = 0x045eu16;
            __t32.idProduct = 65535u16;
            __t32.bcdDevice_lo = 0x0000u16;
            __t32.bcdDevice_hi = 0x0000u16;
            __t32.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t32
        },
        {
            let mut __t33: usb_device_id = unsafe { core::mem::zeroed() };
            __t33.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t33.idVendor = 0x046bu16;
            __t33.idProduct = 65344u16;
            __t33.bcdDevice_lo = 0x0100u16;
            __t33.bcdDevice_hi = 0x0100u16;
            __t33.driver_info = US_FL_NO_WP_DETECT as u64;
            __t33
        },
        {
            let mut __t34: usb_device_id = unsafe { core::mem::zeroed() };
            __t34.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t34.idVendor = 0x0480u16;
            __t34.idProduct = 53264u16;
            __t34.bcdDevice_lo = 0x0100u16;
            __t34.bcdDevice_hi = 39321u16;
            __t34.driver_info = US_FL_ALWAYS_SYNC as u64;
            __t34
        },
        {
            let mut __t35: usb_device_id = unsafe { core::mem::zeroed() };
            __t35.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t35.idVendor = 0x0482u16;
            __t35.idProduct = 0x0100u16;
            __t35.bcdDevice_lo = 0x0100u16;
            __t35.bcdDevice_hi = 0x0100u16;
            __t35.driver_info = US_FL_FIX_INQUIRY as u64;
            __t35
        },
        {
            let mut __t36: usb_device_id = unsafe { core::mem::zeroed() };
            __t36.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t36.idVendor = 0x0482u16;
            __t36.idProduct = 0x0101u16;
            __t36.bcdDevice_lo = 0x0100u16;
            __t36.bcdDevice_hi = 0x0100u16;
            __t36.driver_info = US_FL_FIX_INQUIRY as u64;
            __t36
        },
        {
            let mut __t37: usb_device_id = unsafe { core::mem::zeroed() };
            __t37.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t37.idVendor = 0x0482u16;
            __t37.idProduct = 0x0103u16;
            __t37.bcdDevice_lo = 0x0100u16;
            __t37.bcdDevice_hi = 0x0100u16;
            __t37.driver_info = US_FL_FIX_INQUIRY as u64;
            __t37
        },
        {
            let mut __t38: usb_device_id = unsafe { core::mem::zeroed() };
            __t38.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t38.idVendor = 0x0482u16;
            __t38.idProduct = 0x0107u16;
            __t38.bcdDevice_lo = 0x0100u16;
            __t38.bcdDevice_hi = 0x0100u16;
            __t38.driver_info = (US_FL_FIX_CAPACITY | US_FL_NOT_LOCKABLE) as u64;
            __t38
        },
        {
            let mut __t39: usb_device_id = unsafe { core::mem::zeroed() };
            __t39.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t39.idVendor = 0x04a4u16;
            __t39.idProduct = 0x0004u16;
            __t39.bcdDevice_lo = 0x0001u16;
            __t39.bcdDevice_hi = 0x0001u16;
            __t39.driver_info = US_FL_SINGLE_LUN as u64;
            __t39
        },
        {
            let mut __t40: usb_device_id = unsafe { core::mem::zeroed() };
            __t40.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t40.idVendor = 0x04a5u16;
            __t40.idProduct = 0x3010u16;
            __t40.bcdDevice_lo = 0x0100u16;
            __t40.bcdDevice_hi = 0x0100u16;
            __t40.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t40
        },
        {
            let mut __t41: usb_device_id = unsafe { core::mem::zeroed() };
            __t41.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t41.idVendor = 0x04b0u16;
            __t41.idProduct = 0x0301u16;
            __t41.bcdDevice_lo = 0x0010u16;
            __t41.bcdDevice_hi = 0x0010u16;
            __t41.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t41
        },
        {
            let mut __t42: usb_device_id = unsafe { core::mem::zeroed() };
            __t42.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t42.idVendor = 0x04b3u16;
            __t42.idProduct = 0x4001u16;
            __t42.bcdDevice_lo = 0x0110u16;
            __t42.bcdDevice_hi = 0x0110u16;
            __t42.driver_info = US_FL_MAX_SECTORS_MIN as u64;
            __t42
        },
        {
            let mut __t43: usb_device_id = unsafe { core::mem::zeroed() };
            __t43.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t43.idVendor = 0x04b4u16;
            __t43.idProduct = 46856u16;
            __t43.bcdDevice_lo = 0x0000u16;
            __t43.bcdDevice_hi = 65535u16;
            __t43.driver_info = US_FL_NO_ATA_1X as u64;
            __t43
        },
        {
            let mut __t44: usb_device_id = unsafe { core::mem::zeroed() };
            __t44.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t44.idVendor = 0x04b8u16;
            __t44.idProduct = 0x0601u16;
            __t44.bcdDevice_lo = 0x0100u16;
            __t44.bcdDevice_hi = 0x0100u16;
            __t44.driver_info = US_FL_FIX_INQUIRY as u64;
            __t44
        },
        {
            let mut __t45: usb_device_id = unsafe { core::mem::zeroed() };
            __t45.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t45.idVendor = 0x04b8u16;
            __t45.idProduct = 0x0602u16;
            __t45.bcdDevice_lo = 0x0110u16;
            __t45.bcdDevice_hi = 0x0110u16;
            __t45.driver_info = US_FL_SINGLE_LUN as u64;
            __t45
        },
        {
            let mut __t46: usb_device_id = unsafe { core::mem::zeroed() };
            __t46.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t46.idVendor = 0x04c5u16;
            __t46.idProduct = 0x2028u16;
            __t46.bcdDevice_lo = 0x0001u16;
            __t46.bcdDevice_hi = 0x0001u16;
            __t46.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t46
        },
        {
            let mut __t47: usb_device_id = unsafe { core::mem::zeroed() };
            __t47.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t47.idVendor = 0x04cbu16;
            __t47.idProduct = 0x0100u16;
            __t47.bcdDevice_lo = 0x0000u16;
            __t47.bcdDevice_hi = 0x2210u16;
            __t47.driver_info = (US_FL_FIX_INQUIRY | US_FL_SINGLE_LUN) as u64;
            __t47
        },
        {
            let mut __t48: usb_device_id = unsafe { core::mem::zeroed() };
            __t48.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t48.idVendor = 0x04ceu16;
            __t48.idProduct = 0x0002u16;
            __t48.bcdDevice_lo = 0x0000u16;
            __t48.bcdDevice_hi = 0x026bu16;
            __t48.driver_info = (US_FL_FIX_CAPACITY | US_FL_BULK_IGNORE_TAG) as u64;
            __t48
        },
        {
            let mut __t49: usb_device_id = unsafe { core::mem::zeroed() };
            __t49.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t49.idVendor = 0x04ceu16;
            __t49.idProduct = 0x0002u16;
            __t49.bcdDevice_lo = 0x026cu16;
            __t49.bcdDevice_hi = 0x026cu16;
            __t49.driver_info = US_FL_FIX_CAPACITY as u64;
            __t49
        },
        {
            let mut __t50: usb_device_id = unsafe { core::mem::zeroed() };
            __t50.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t50.idVendor = 0x04dau16;
            __t50.idProduct = 0x0901u16;
            __t50.bcdDevice_lo = 0x0100u16;
            __t50.bcdDevice_hi = 0x0200u16;
            __t50.driver_info = 0i32 as u64;
            __t50
        },
        {
            let mut __t51: usb_device_id = unsafe { core::mem::zeroed() };
            __t51.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t51.idVendor = 0x04dau16;
            __t51.idProduct = 0x0d05u16;
            __t51.bcdDevice_lo = 0x0000u16;
            __t51.bcdDevice_hi = 0x0000u16;
            __t51.driver_info = 0i32 as u64;
            __t51
        },
        {
            let mut __t52: usb_device_id = unsafe { core::mem::zeroed() };
            __t52.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t52.idVendor = 0x04dau16;
            __t52.idProduct = 0x2372u16;
            __t52.bcdDevice_lo = 0x0000u16;
            __t52.bcdDevice_hi = 39321u16;
            __t52.driver_info = (US_FL_FIX_CAPACITY | US_FL_NOT_LOCKABLE) as u64;
            __t52
        },
        {
            let mut __t53: usb_device_id = unsafe { core::mem::zeroed() };
            __t53.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t53.idVendor = 0x04dau16;
            __t53.idProduct = 0x2373u16;
            __t53.bcdDevice_lo = 0x0000u16;
            __t53.bcdDevice_hi = 39321u16;
            __t53.driver_info = (US_FL_FIX_CAPACITY | US_FL_NOT_LOCKABLE) as u64;
            __t53
        },
        {
            let mut __t54: usb_device_id = unsafe { core::mem::zeroed() };
            __t54.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t54.idVendor = 0x04e6u16;
            __t54.idProduct = 0x0001u16;
            __t54.bcdDevice_lo = 0x0200u16;
            __t54.bcdDevice_hi = 0x0200u16;
            __t54.driver_info = 0i32 as u64;
            __t54
        },
        {
            let mut __t55: usb_device_id = unsafe { core::mem::zeroed() };
            __t55.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t55.idVendor = 0x04e6u16;
            __t55.idProduct = 0x0002u16;
            __t55.bcdDevice_lo = 0x0100u16;
            __t55.bcdDevice_hi = 0x0100u16;
            __t55.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t55
        },
        {
            let mut __t56: usb_device_id = unsafe { core::mem::zeroed() };
            __t56.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t56.idVendor = 0x04e6u16;
            __t56.idProduct = 0x0005u16;
            __t56.bcdDevice_lo = 0x0100u16;
            __t56.bcdDevice_hi = 0x0208u16;
            __t56.driver_info = US_FL_SINGLE_LUN as u64;
            __t56
        },
        {
            let mut __t57: usb_device_id = unsafe { core::mem::zeroed() };
            __t57.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t57.idVendor = 0x04e6u16;
            __t57.idProduct = 0x0006u16;
            __t57.bcdDevice_lo = 0x0100u16;
            __t57.bcdDevice_hi = 0x0100u16;
            __t57.driver_info = US_FL_SINGLE_LUN as u64;
            __t57
        },
        {
            let mut __t58: usb_device_id = unsafe { core::mem::zeroed() };
            __t58.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t58.idVendor = 0x04e6u16;
            __t58.idProduct = 0x0006u16;
            __t58.bcdDevice_lo = 0x0205u16;
            __t58.bcdDevice_hi = 0x0205u16;
            __t58.driver_info = US_FL_SINGLE_LUN as u64;
            __t58
        },
        {
            let mut __t59: usb_device_id = unsafe { core::mem::zeroed() };
            __t59.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t59.idVendor = 0x04e6u16;
            __t59.idProduct = 0x0007u16;
            __t59.bcdDevice_lo = 0x0100u16;
            __t59.bcdDevice_hi = 0x0200u16;
            __t59.driver_info = US_FL_SINGLE_LUN as u64;
            __t59
        },
        {
            let mut __t60: usb_device_id = unsafe { core::mem::zeroed() };
            __t60.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t60.idVendor = 0x04e6u16;
            __t60.idProduct = 0x0009u16;
            __t60.bcdDevice_lo = 0x0200u16;
            __t60.bcdDevice_hi = 0x0200u16;
            __t60.driver_info = 0i32 as u64;
            __t60
        },
        {
            let mut __t61: usb_device_id = unsafe { core::mem::zeroed() };
            __t61.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t61.idVendor = 0x04e6u16;
            __t61.idProduct = 0x000au16;
            __t61.bcdDevice_lo = 0x0200u16;
            __t61.bcdDevice_hi = 0x0200u16;
            __t61.driver_info = 0i32 as u64;
            __t61
        },
        {
            let mut __t62: usb_device_id = unsafe { core::mem::zeroed() };
            __t62.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t62.idVendor = 0x04e6u16;
            __t62.idProduct = 0x000bu16;
            __t62.bcdDevice_lo = 0x0100u16;
            __t62.bcdDevice_hi = 0x0100u16;
            __t62.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t62
        },
        {
            let mut __t63: usb_device_id = unsafe { core::mem::zeroed() };
            __t63.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t63.idVendor = 0x04e6u16;
            __t63.idProduct = 0x000cu16;
            __t63.bcdDevice_lo = 0x0100u16;
            __t63.bcdDevice_hi = 0x0100u16;
            __t63.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t63
        },
        {
            let mut __t64: usb_device_id = unsafe { core::mem::zeroed() };
            __t64.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t64.idVendor = 0x04e6u16;
            __t64.idProduct = 0x000fu16;
            __t64.bcdDevice_lo = 0x0000u16;
            __t64.bcdDevice_hi = 39321u16;
            __t64.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t64
        },
        {
            let mut __t65: usb_device_id = unsafe { core::mem::zeroed() };
            __t65.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t65.idVendor = 0x04e6u16;
            __t65.idProduct = 0x0101u16;
            __t65.bcdDevice_lo = 0x0200u16;
            __t65.bcdDevice_hi = 0x0200u16;
            __t65.driver_info = 0i32 as u64;
            __t65
        },
        {
            let mut __t66: usb_device_id = unsafe { core::mem::zeroed() };
            __t66.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t66.idVendor = 0x04e8u16;
            __t66.idProduct = 0x507cu16;
            __t66.bcdDevice_lo = 0x0220u16;
            __t66.bcdDevice_hi = 0x0220u16;
            __t66.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t66
        },
        {
            let mut __t67: usb_device_id = unsafe { core::mem::zeroed() };
            __t67.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t67.idVendor = 0x04e8u16;
            __t67.idProduct = 0x5122u16;
            __t67.bcdDevice_lo = 0x0000u16;
            __t67.bcdDevice_hi = 39321u16;
            __t67.driver_info = (US_FL_MAX_SECTORS_64 | US_FL_BULK_IGNORE_TAG) as u64;
            __t67
        },
        {
            let mut __t68: usb_device_id = unsafe { core::mem::zeroed() };
            __t68.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t68.idVendor = 0x04e8u16;
            __t68.idProduct = 0x5136u16;
            __t68.bcdDevice_lo = 0x0000u16;
            __t68.bcdDevice_hi = 39321u16;
            __t68.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t68
        },
        {
            let mut __t69: usb_device_id = unsafe { core::mem::zeroed() };
            __t69.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t69.idVendor = 0x04fcu16;
            __t69.idProduct = 32962u16;
            __t69.bcdDevice_lo = 0x0100u16;
            __t69.bcdDevice_hi = 0x0100u16;
            __t69.driver_info = US_FL_BULK32 as u64;
            __t69
        },
        {
            let mut __t70: usb_device_id = unsafe { core::mem::zeroed() };
            __t70.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t70.idVendor = 0x050du16;
            __t70.idProduct = 0x0115u16;
            __t70.bcdDevice_lo = 0x0133u16;
            __t70.bcdDevice_hi = 0x0133u16;
            __t70.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t70
        },
        {
            let mut __t71: usb_device_id = unsafe { core::mem::zeroed() };
            __t71.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t71.idVendor = 0x0525u16;
            __t71.idProduct = 41280u16;
            __t71.bcdDevice_lo = 0x0100u16;
            __t71.bcdDevice_hi = 0x0100u16;
            __t71.driver_info = US_FL_FIX_INQUIRY as u64;
            __t71
        },
        {
            let mut __t72: usb_device_id = unsafe { core::mem::zeroed() };
            __t72.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t72.idVendor = 0x0525u16;
            __t72.idProduct = 42149u16;
            __t72.bcdDevice_lo = 0x0000u16;
            __t72.bcdDevice_hi = 39321u16;
            __t72.driver_info = US_FL_CAPACITY_OK as u64;
            __t72
        },
        {
            let mut __t73: usb_device_id = unsafe { core::mem::zeroed() };
            __t73.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t73.idVendor = 0x052bu16;
            __t73.idProduct = 0x1801u16;
            __t73.bcdDevice_lo = 0x0100u16;
            __t73.bcdDevice_hi = 0x0100u16;
            __t73.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t73
        },
        {
            let mut __t74: usb_device_id = unsafe { core::mem::zeroed() };
            __t74.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t74.idVendor = 0x052bu16;
            __t74.idProduct = 0x1804u16;
            __t74.bcdDevice_lo = 0x0100u16;
            __t74.bcdDevice_hi = 0x0100u16;
            __t74.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t74
        },
        {
            let mut __t75: usb_device_id = unsafe { core::mem::zeroed() };
            __t75.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t75.idVendor = 0x052bu16;
            __t75.idProduct = 0x1807u16;
            __t75.bcdDevice_lo = 0x0100u16;
            __t75.bcdDevice_hi = 0x0100u16;
            __t75.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t75
        },
        {
            let mut __t76: usb_device_id = unsafe { core::mem::zeroed() };
            __t76.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t76.idVendor = 0x052bu16;
            __t76.idProduct = 0x1905u16;
            __t76.bcdDevice_lo = 0x0100u16;
            __t76.bcdDevice_hi = 0x0100u16;
            __t76.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t76
        },
        {
            let mut __t77: usb_device_id = unsafe { core::mem::zeroed() };
            __t77.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t77.idVendor = 0x052bu16;
            __t77.idProduct = 0x1911u16;
            __t77.bcdDevice_lo = 0x0100u16;
            __t77.bcdDevice_hi = 0x0100u16;
            __t77.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t77
        },
        {
            let mut __t78: usb_device_id = unsafe { core::mem::zeroed() };
            __t78.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t78.idVendor = 0x054cu16;
            __t78.idProduct = 0x0010u16;
            __t78.bcdDevice_lo = 0x0106u16;
            __t78.bcdDevice_hi = 0x0450u16;
            __t78.driver_info = (US_FL_SINGLE_LUN | US_FL_NOT_LOCKABLE
                | US_FL_NO_WP_DETECT) as u64;
            __t78
        },
        {
            let mut __t79: usb_device_id = unsafe { core::mem::zeroed() };
            __t79.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t79.idVendor = 0x054cu16;
            __t79.idProduct = 0x0010u16;
            __t79.bcdDevice_lo = 0x0500u16;
            __t79.bcdDevice_hi = 0x0610u16;
            __t79.driver_info = US_FL_SINGLE_LUN as u64;
            __t79
        },
        {
            let mut __t80: usb_device_id = unsafe { core::mem::zeroed() };
            __t80.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t80.idVendor = 0x054cu16;
            __t80.idProduct = 0x0025u16;
            __t80.bcdDevice_lo = 0x0100u16;
            __t80.bcdDevice_hi = 0x0100u16;
            __t80.driver_info = US_FL_SINGLE_LUN as u64;
            __t80
        },
        {
            let mut __t81: usb_device_id = unsafe { core::mem::zeroed() };
            __t81.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t81.idVendor = 0x054cu16;
            __t81.idProduct = 0x002cu16;
            __t81.bcdDevice_lo = 0x0501u16;
            __t81.bcdDevice_hi = 0x2000u16;
            __t81.driver_info = US_FL_SINGLE_LUN as u64;
            __t81
        },
        {
            let mut __t82: usb_device_id = unsafe { core::mem::zeroed() };
            __t82.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t82.idVendor = 0x054cu16;
            __t82.idProduct = 0x002du16;
            __t82.bcdDevice_lo = 0x0100u16;
            __t82.bcdDevice_hi = 0x0100u16;
            __t82.driver_info = US_FL_SINGLE_LUN as u64;
            __t82
        },
        {
            let mut __t83: usb_device_id = unsafe { core::mem::zeroed() };
            __t83.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t83.idVendor = 0x054cu16;
            __t83.idProduct = 0x002eu16;
            __t83.bcdDevice_lo = 0x0106u16;
            __t83.bcdDevice_hi = 0x0310u16;
            __t83.driver_info = US_FL_SINGLE_LUN as u64;
            __t83
        },
        {
            let mut __t84: usb_device_id = unsafe { core::mem::zeroed() };
            __t84.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t84.idVendor = 0x054cu16;
            __t84.idProduct = 0x002eu16;
            __t84.bcdDevice_lo = 0x0500u16;
            __t84.bcdDevice_hi = 0x0500u16;
            __t84.driver_info = US_FL_SINGLE_LUN as u64;
            __t84
        },
        {
            let mut __t85: usb_device_id = unsafe { core::mem::zeroed() };
            __t85.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t85.idVendor = 0x054cu16;
            __t85.idProduct = 0x0032u16;
            __t85.bcdDevice_lo = 0x0000u16;
            __t85.bcdDevice_hi = 39321u16;
            __t85.driver_info = US_FL_SINGLE_LUN as u64;
            __t85
        },
        {
            let mut __t86: usb_device_id = unsafe { core::mem::zeroed() };
            __t86.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t86.idVendor = 0x054cu16;
            __t86.idProduct = 0x0058u16;
            __t86.bcdDevice_lo = 0x0000u16;
            __t86.bcdDevice_hi = 39321u16;
            __t86.driver_info = US_FL_FIX_INQUIRY as u64;
            __t86
        },
        {
            let mut __t87: usb_device_id = unsafe { core::mem::zeroed() };
            __t87.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t87.idVendor = 0x054cu16;
            __t87.idProduct = 0x0069u16;
            __t87.bcdDevice_lo = 0x0000u16;
            __t87.bcdDevice_hi = 39321u16;
            __t87.driver_info = US_FL_SINGLE_LUN as u64;
            __t87
        },
        {
            let mut __t88: usb_device_id = unsafe { core::mem::zeroed() };
            __t88.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t88.idVendor = 0x054cu16;
            __t88.idProduct = 0x006du16;
            __t88.bcdDevice_lo = 0x0000u16;
            __t88.bcdDevice_hi = 39321u16;
            __t88.driver_info = US_FL_FIX_INQUIRY as u64;
            __t88
        },
        {
            let mut __t89: usb_device_id = unsafe { core::mem::zeroed() };
            __t89.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t89.idVendor = 0x054cu16;
            __t89.idProduct = 0x0099u16;
            __t89.bcdDevice_lo = 0x0000u16;
            __t89.bcdDevice_hi = 39321u16;
            __t89.driver_info = US_FL_FIX_INQUIRY as u64;
            __t89
        },
        {
            let mut __t90: usb_device_id = unsafe { core::mem::zeroed() };
            __t90.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t90.idVendor = 0x054cu16;
            __t90.idProduct = 0x016au16;
            __t90.bcdDevice_lo = 0x0000u16;
            __t90.bcdDevice_hi = 39321u16;
            __t90.driver_info = US_FL_FIX_INQUIRY as u64;
            __t90
        },
        {
            let mut __t91: usb_device_id = unsafe { core::mem::zeroed() };
            __t91.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t91.idVendor = 0x054cu16;
            __t91.idProduct = 0x02a5u16;
            __t91.bcdDevice_lo = 0x0100u16;
            __t91.bcdDevice_hi = 0x0100u16;
            __t91.driver_info = US_FL_NO_READ_CAPACITY_16 as u64;
            __t91
        },
        {
            let mut __t92: usb_device_id = unsafe { core::mem::zeroed() };
            __t92.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t92.idVendor = 0x055du16;
            __t92.idProduct = 0x2020u16;
            __t92.bcdDevice_lo = 0x0000u16;
            __t92.bcdDevice_hi = 0x0210u16;
            __t92.driver_info = US_FL_SINGLE_LUN as u64;
            __t92
        },
        {
            let mut __t93: usb_device_id = unsafe { core::mem::zeroed() };
            __t93.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t93.idVendor = 0x057bu16;
            __t93.idProduct = 0x0000u16;
            __t93.bcdDevice_lo = 0x0000u16;
            __t93.bcdDevice_hi = 0x0299u16;
            __t93.driver_info = US_FL_SINGLE_LUN as u64;
            __t93
        },
        {
            let mut __t94: usb_device_id = unsafe { core::mem::zeroed() };
            __t94.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t94.idVendor = 0x057bu16;
            __t94.idProduct = 0x0022u16;
            __t94.bcdDevice_lo = 0x0000u16;
            __t94.bcdDevice_hi = 39321u16;
            __t94.driver_info = 0i32 as u64;
            __t94
        },
        {
            let mut __t95: usb_device_id = unsafe { core::mem::zeroed() };
            __t95.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t95.idVendor = 0x058fu16;
            __t95.idProduct = 0x6387u16;
            __t95.bcdDevice_lo = 0x0141u16;
            __t95.bcdDevice_hi = 0x0141u16;
            __t95.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t95
        },
        {
            let mut __t96: usb_device_id = unsafe { core::mem::zeroed() };
            __t96.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t96.idVendor = 0x0595u16;
            __t96.idProduct = 0x4343u16;
            __t96.bcdDevice_lo = 0x0000u16;
            __t96.bcdDevice_hi = 0x2210u16;
            __t96.driver_info = 0i32 as u64;
            __t96
        },
        {
            let mut __t97: usb_device_id = unsafe { core::mem::zeroed() };
            __t97.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t97.idVendor = 0x059bu16;
            __t97.idProduct = 0x0001u16;
            __t97.bcdDevice_lo = 0x0100u16;
            __t97.bcdDevice_hi = 0x0100u16;
            __t97.driver_info = US_FL_SINGLE_LUN as u64;
            __t97
        },
        {
            let mut __t98: usb_device_id = unsafe { core::mem::zeroed() };
            __t98.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t98.idVendor = 0x059bu16;
            __t98.idProduct = 0x0040u16;
            __t98.bcdDevice_lo = 0x0100u16;
            __t98.bcdDevice_hi = 0x0100u16;
            __t98.driver_info = US_FL_SINGLE_LUN as u64;
            __t98
        },
        {
            let mut __t99: usb_device_id = unsafe { core::mem::zeroed() };
            __t99.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32)) as u16;
            __t99.idVendor = 0x059fu16;
            __t99.idProduct = 0x0643u16;
            __t99.bcdDevice_lo = 0x0000u16;
            __t99.bcdDevice_hi = 0x0000u16;
            __t99.driver_info = US_FL_GO_SLOW as u64;
            __t99
        },
        {
            let mut __t100: usb_device_id = unsafe { core::mem::zeroed() };
            __t100.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t100.idVendor = 0x059fu16;
            __t100.idProduct = 0x0651u16;
            __t100.bcdDevice_lo = 0x0000u16;
            __t100.bcdDevice_hi = 0x0000u16;
            __t100.driver_info = US_FL_NO_WP_DETECT as u64;
            __t100
        },
        {
            let mut __t101: usb_device_id = unsafe { core::mem::zeroed() };
            __t101.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t101.idVendor = 0x05abu16;
            __t101.idProduct = 0x0060u16;
            __t101.bcdDevice_lo = 0x1104u16;
            __t101.bcdDevice_hi = 0x1110u16;
            __t101.driver_info = US_FL_NEED_OVERRIDE as u64;
            __t101
        },
        {
            let mut __t102: usb_device_id = unsafe { core::mem::zeroed() };
            __t102.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t102.idVendor = 0x05acu16;
            __t102.idProduct = 0x1202u16;
            __t102.bcdDevice_lo = 0x0000u16;
            __t102.bcdDevice_hi = 39321u16;
            __t102.driver_info = US_FL_FIX_CAPACITY as u64;
            __t102
        },
        {
            let mut __t103: usb_device_id = unsafe { core::mem::zeroed() };
            __t103.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t103.idVendor = 0x05acu16;
            __t103.idProduct = 0x1203u16;
            __t103.bcdDevice_lo = 0x0000u16;
            __t103.bcdDevice_hi = 39321u16;
            __t103.driver_info = US_FL_FIX_CAPACITY as u64;
            __t103
        },
        {
            let mut __t104: usb_device_id = unsafe { core::mem::zeroed() };
            __t104.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t104.idVendor = 0x05acu16;
            __t104.idProduct = 0x1204u16;
            __t104.bcdDevice_lo = 0x0000u16;
            __t104.bcdDevice_hi = 39321u16;
            __t104.driver_info = (US_FL_FIX_CAPACITY | US_FL_NOT_LOCKABLE) as u64;
            __t104
        },
        {
            let mut __t105: usb_device_id = unsafe { core::mem::zeroed() };
            __t105.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t105.idVendor = 0x05acu16;
            __t105.idProduct = 0x1205u16;
            __t105.bcdDevice_lo = 0x0000u16;
            __t105.bcdDevice_hi = 39321u16;
            __t105.driver_info = US_FL_FIX_CAPACITY as u64;
            __t105
        },
        {
            let mut __t106: usb_device_id = unsafe { core::mem::zeroed() };
            __t106.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t106.idVendor = 0x05acu16;
            __t106.idProduct = 0x120au16;
            __t106.bcdDevice_lo = 0x0000u16;
            __t106.bcdDevice_hi = 39321u16;
            __t106.driver_info = US_FL_FIX_CAPACITY as u64;
            __t106
        },
        {
            let mut __t107: usb_device_id = unsafe { core::mem::zeroed() };
            __t107.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t107.idVendor = 0x05c6u16;
            __t107.idProduct = 0x1000u16;
            __t107.bcdDevice_lo = 0x0000u16;
            __t107.bcdDevice_hi = 39321u16;
            __t107.driver_info = 0i32 as u64;
            __t107
        },
        {
            let mut __t108: usb_device_id = unsafe { core::mem::zeroed() };
            __t108.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t108.idVendor = 0x05dcu16;
            __t108.idProduct = 45058u16;
            __t108.bcdDevice_lo = 0x0000u16;
            __t108.bcdDevice_hi = 0x0113u16;
            __t108.driver_info = US_FL_FIX_INQUIRY as u64;
            __t108
        },
        {
            let mut __t109: usb_device_id = unsafe { core::mem::zeroed() };
            __t109.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t109.idVendor = 0x05e3u16;
            __t109.idProduct = 0x0701u16;
            __t109.bcdDevice_lo = 0x0000u16;
            __t109.bcdDevice_hi = 65535u16;
            __t109.driver_info = (US_FL_GO_SLOW | US_FL_MAX_SECTORS_64
                | US_FL_IGNORE_RESIDUE) as u64;
            __t109
        },
        {
            let mut __t110: usb_device_id = unsafe { core::mem::zeroed() };
            __t110.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t110.idVendor = 0x05e3u16;
            __t110.idProduct = 0x0702u16;
            __t110.bcdDevice_lo = 0x0000u16;
            __t110.bcdDevice_hi = 65535u16;
            __t110.driver_info = (US_FL_GO_SLOW | US_FL_MAX_SECTORS_64
                | US_FL_IGNORE_RESIDUE) as u64;
            __t110
        },
        {
            let mut __t111: usb_device_id = unsafe { core::mem::zeroed() };
            __t111.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t111.idVendor = 0x05e3u16;
            __t111.idProduct = 0x0723u16;
            __t111.bcdDevice_lo = 37969u16;
            __t111.bcdDevice_hi = 37969u16;
            __t111.driver_info = US_FL_SANE_SENSE as u64;
            __t111
        },
        {
            let mut __t112: usb_device_id = unsafe { core::mem::zeroed() };
            __t112.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t112.idVendor = 0x0603u16;
            __t112.idProduct = 34321u16;
            __t112.bcdDevice_lo = 0x0000u16;
            __t112.bcdDevice_hi = 65535u16;
            __t112.driver_info = US_FL_BULK_IGNORE_TAG as u64;
            __t112
        },
        {
            let mut __t113: usb_device_id = unsafe { core::mem::zeroed() };
            __t113.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t113.idVendor = 0x0636u16;
            __t113.idProduct = 0x0003u16;
            __t113.bcdDevice_lo = 0x0000u16;
            __t113.bcdDevice_hi = 39321u16;
            __t113.driver_info = US_FL_FIX_INQUIRY as u64;
            __t113
        },
        {
            let mut __t114: usb_device_id = unsafe { core::mem::zeroed() };
            __t114.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t114.idVendor = 0x0644u16;
            __t114.idProduct = 0x0000u16;
            __t114.bcdDevice_lo = 0x0100u16;
            __t114.bcdDevice_hi = 0x0100u16;
            __t114.driver_info = 0i32 as u64;
            __t114
        },
        {
            let mut __t115: usb_device_id = unsafe { core::mem::zeroed() };
            __t115.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t115.idVendor = 0x066fu16;
            __t115.idProduct = 32768u16;
            __t115.bcdDevice_lo = 0x0001u16;
            __t115.bcdDevice_hi = 0x0001u16;
            __t115.driver_info = US_FL_FIX_CAPACITY as u64;
            __t115
        },
        {
            let mut __t116: usb_device_id = unsafe { core::mem::zeroed() };
            __t116.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t116.idVendor = 0x067bu16;
            __t116.idProduct = 0x1063u16;
            __t116.bcdDevice_lo = 0x0100u16;
            __t116.bcdDevice_hi = 0x0100u16;
            __t116.driver_info = US_FL_BAD_SENSE as u64;
            __t116
        },
        {
            let mut __t117: usb_device_id = unsafe { core::mem::zeroed() };
            __t117.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t117.idVendor = 0x067bu16;
            __t117.idProduct = 0x2317u16;
            __t117.bcdDevice_lo = 0x0001u16;
            __t117.bcdDevice_hi = 0x001u16;
            __t117.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t117
        },
        {
            let mut __t118: usb_device_id = unsafe { core::mem::zeroed() };
            __t118.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t118.idVendor = 0x067bu16;
            __t118.idProduct = 0x2507u16;
            __t118.bcdDevice_lo = 0x0001u16;
            __t118.bcdDevice_hi = 0x0100u16;
            __t118.driver_info = (US_FL_FIX_CAPACITY | US_FL_GO_SLOW) as u64;
            __t118
        },
        {
            let mut __t119: usb_device_id = unsafe { core::mem::zeroed() };
            __t119.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t119.idVendor = 0x067bu16;
            __t119.idProduct = 0x3507u16;
            __t119.bcdDevice_lo = 0x0001u16;
            __t119.bcdDevice_hi = 0x0101u16;
            __t119.driver_info = (US_FL_FIX_CAPACITY | US_FL_GO_SLOW) as u64;
            __t119
        },
        {
            let mut __t120: usb_device_id = unsafe { core::mem::zeroed() };
            __t120.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t120.idVendor = 0x0686u16;
            __t120.idProduct = 0x4011u16;
            __t120.bcdDevice_lo = 0x0001u16;
            __t120.bcdDevice_hi = 0x0001u16;
            __t120.driver_info = 0i32 as u64;
            __t120
        },
        {
            let mut __t121: usb_device_id = unsafe { core::mem::zeroed() };
            __t121.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t121.idVendor = 0x0686u16;
            __t121.idProduct = 0x4017u16;
            __t121.bcdDevice_lo = 0x0001u16;
            __t121.bcdDevice_hi = 0x0001u16;
            __t121.driver_info = 0i32 as u64;
            __t121
        },
        {
            let mut __t122: usb_device_id = unsafe { core::mem::zeroed() };
            __t122.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t122.idVendor = 0x0693u16;
            __t122.idProduct = 0x0005u16;
            __t122.bcdDevice_lo = 0x0100u16;
            __t122.bcdDevice_hi = 0x0100u16;
            __t122.driver_info = 0i32 as u64;
            __t122
        },
        {
            let mut __t123: usb_device_id = unsafe { core::mem::zeroed() };
            __t123.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t123.idVendor = 0x069bu16;
            __t123.idProduct = 0x3004u16;
            __t123.bcdDevice_lo = 0x0001u16;
            __t123.bcdDevice_hi = 0x0001u16;
            __t123.driver_info = US_FL_FIX_CAPACITY as u64;
            __t123
        },
        {
            let mut __t124: usb_device_id = unsafe { core::mem::zeroed() };
            __t124.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t124.idVendor = 0x06cau16;
            __t124.idProduct = 0x2003u16;
            __t124.bcdDevice_lo = 0x0100u16;
            __t124.bcdDevice_hi = 0x0100u16;
            __t124.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t124
        },
        {
            let mut __t125: usb_device_id = unsafe { core::mem::zeroed() };
            __t125.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t125.idVendor = 0x071bu16;
            __t125.idProduct = 0x3203u16;
            __t125.bcdDevice_lo = 0x0000u16;
            __t125.bcdDevice_hi = 0x0000u16;
            __t125.driver_info = (US_FL_NO_WP_DETECT | US_FL_MAX_SECTORS_64
                | US_FL_NO_READ_CAPACITY_16) as u64;
            __t125
        },
        {
            let mut __t126: usb_device_id = unsafe { core::mem::zeroed() };
            __t126.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t126.idVendor = 0x071bu16;
            __t126.idProduct = 0x32bbu16;
            __t126.bcdDevice_lo = 0x0000u16;
            __t126.bcdDevice_hi = 0x0000u16;
            __t126.driver_info = (US_FL_NO_WP_DETECT | US_FL_MAX_SECTORS_64) as u64;
            __t126
        },
        {
            let mut __t127: usb_device_id = unsafe { core::mem::zeroed() };
            __t127.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t127.idVendor = 0x071bu16;
            __t127.idProduct = 0x3203u16;
            __t127.bcdDevice_lo = 0x0100u16;
            __t127.bcdDevice_hi = 0x0100u16;
            __t127.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t127
        },
        {
            let mut __t128: usb_device_id = unsafe { core::mem::zeroed() };
            __t128.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t128.idVendor = 0x0727u16;
            __t128.idProduct = 0x0306u16;
            __t128.bcdDevice_lo = 0x0100u16;
            __t128.bcdDevice_hi = 0x0100u16;
            __t128.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t128
        },
        {
            let mut __t129: usb_device_id = unsafe { core::mem::zeroed() };
            __t129.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t129.idVendor = 0x0781u16;
            __t129.idProduct = 0x0001u16;
            __t129.bcdDevice_lo = 0x0200u16;
            __t129.bcdDevice_hi = 0x0200u16;
            __t129.driver_info = US_FL_SINGLE_LUN as u64;
            __t129
        },
        {
            let mut __t130: usb_device_id = unsafe { core::mem::zeroed() };
            __t130.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t130.idVendor = 0x0781u16;
            __t130.idProduct = 0x0002u16;
            __t130.bcdDevice_lo = 0x0009u16;
            __t130.bcdDevice_hi = 0x0009u16;
            __t130.driver_info = US_FL_FIX_CAPACITY as u64;
            __t130
        },
        {
            let mut __t131: usb_device_id = unsafe { core::mem::zeroed() };
            __t131.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t131.idVendor = 0x0781u16;
            __t131.idProduct = 0x0100u16;
            __t131.bcdDevice_lo = 0x0100u16;
            __t131.bcdDevice_hi = 0x0100u16;
            __t131.driver_info = US_FL_SINGLE_LUN as u64;
            __t131
        },
        {
            let mut __t132: usb_device_id = unsafe { core::mem::zeroed() };
            __t132.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t132.idVendor = 0x07abu16;
            __t132.idProduct = 64717u16;
            __t132.bcdDevice_lo = 0x0000u16;
            __t132.bcdDevice_hi = 39321u16;
            __t132.driver_info = US_FL_FIX_CAPACITY as u64;
            __t132
        },
        {
            let mut __t133: usb_device_id = unsafe { core::mem::zeroed() };
            __t133.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t133.idVendor = 0x07afu16;
            __t133.idProduct = 0x0004u16;
            __t133.bcdDevice_lo = 0x0100u16;
            __t133.bcdDevice_hi = 0x0133u16;
            __t133.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t133
        },
        {
            let mut __t134: usb_device_id = unsafe { core::mem::zeroed() };
            __t134.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t134.idVendor = 0x07afu16;
            __t134.idProduct = 0x0005u16;
            __t134.bcdDevice_lo = 0x0100u16;
            __t134.bcdDevice_hi = 0x0100u16;
            __t134.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t134
        },
        {
            let mut __t135: usb_device_id = unsafe { core::mem::zeroed() };
            __t135.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t135.idVendor = 0x07afu16;
            __t135.idProduct = 0x0006u16;
            __t135.bcdDevice_lo = 0x0100u16;
            __t135.bcdDevice_hi = 0x0100u16;
            __t135.driver_info = US_FL_SINGLE_LUN as u64;
            __t135
        },
        {
            let mut __t136: usb_device_id = unsafe { core::mem::zeroed() };
            __t136.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t136.idVendor = 0x07c4u16;
            __t136.idProduct = 41984u16;
            __t136.bcdDevice_lo = 0x0000u16;
            __t136.bcdDevice_hi = 65535u16;
            __t136.driver_info = (US_FL_FIX_INQUIRY | US_FL_FIX_CAPACITY) as u64;
            __t136
        },
        {
            let mut __t137: usb_device_id = unsafe { core::mem::zeroed() };
            __t137.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t137.idVendor = 0x07c4u16;
            __t137.idProduct = 42149u16;
            __t137.bcdDevice_lo = 0x0000u16;
            __t137.bcdDevice_hi = 65535u16;
            __t137.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_MAX_SECTORS_64) as u64;
            __t137
        },
        {
            let mut __t138: usb_device_id = unsafe { core::mem::zeroed() };
            __t138.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t138.idVendor = 0x07cfu16;
            __t138.idProduct = 0x1001u16;
            __t138.bcdDevice_lo = 0x1000u16;
            __t138.bcdDevice_hi = 39321u16;
            __t138.driver_info = (US_FL_NEED_OVERRIDE | US_FL_FIX_INQUIRY) as u64;
            __t138
        },
        {
            let mut __t139: usb_device_id = unsafe { core::mem::zeroed() };
            __t139.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t139.idVendor = 0x07cfu16;
            __t139.idProduct = 0x1167u16;
            __t139.bcdDevice_lo = 0x0100u16;
            __t139.bcdDevice_hi = 0x0100u16;
            __t139.driver_info = 0i32 as u64;
            __t139
        },
        {
            let mut __t140: usb_device_id = unsafe { core::mem::zeroed() };
            __t140.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t140.idVendor = 0x0839u16;
            __t140.idProduct = 0x000au16;
            __t140.bcdDevice_lo = 0x0001u16;
            __t140.bcdDevice_hi = 0x0001u16;
            __t140.driver_info = US_FL_FIX_INQUIRY as u64;
            __t140
        },
        {
            let mut __t141: usb_device_id = unsafe { core::mem::zeroed() };
            __t141.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t141.idVendor = 0x0840u16;
            __t141.idProduct = 0x0082u16;
            __t141.bcdDevice_lo = 0x0001u16;
            __t141.bcdDevice_hi = 0x0001u16;
            __t141.driver_info = US_FL_FIX_CAPACITY as u64;
            __t141
        },
        {
            let mut __t142: usb_device_id = unsafe { core::mem::zeroed() };
            __t142.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t142.idVendor = 0x0840u16;
            __t142.idProduct = 0x0084u16;
            __t142.bcdDevice_lo = 0x0001u16;
            __t142.bcdDevice_hi = 0x0001u16;
            __t142.driver_info = US_FL_FIX_CAPACITY as u64;
            __t142
        },
        {
            let mut __t143: usb_device_id = unsafe { core::mem::zeroed() };
            __t143.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t143.idVendor = 0x0840u16;
            __t143.idProduct = 0x0085u16;
            __t143.bcdDevice_lo = 0x0001u16;
            __t143.bcdDevice_hi = 0x0001u16;
            __t143.driver_info = US_FL_FIX_CAPACITY as u64;
            __t143
        },
        {
            let mut __t144: usb_device_id = unsafe { core::mem::zeroed() };
            __t144.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t144.idVendor = 0x084bu16;
            __t144.idProduct = 40961u16;
            __t144.bcdDevice_lo = 0x0000u16;
            __t144.bcdDevice_hi = 39321u16;
            __t144.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t144
        },
        {
            let mut __t145: usb_device_id = unsafe { core::mem::zeroed() };
            __t145.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t145.idVendor = 0x084du16;
            __t145.idProduct = 0x0011u16;
            __t145.bcdDevice_lo = 0x0110u16;
            __t145.bcdDevice_hi = 0x0110u16;
            __t145.driver_info = US_FL_BULK32 as u64;
            __t145
        },
        {
            let mut __t146: usb_device_id = unsafe { core::mem::zeroed() };
            __t146.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t146.idVendor = 0x0851u16;
            __t146.idProduct = 0x1542u16;
            __t146.bcdDevice_lo = 0x0002u16;
            __t146.bcdDevice_hi = 0x0002u16;
            __t146.driver_info = 0i32 as u64;
            __t146
        },
        {
            let mut __t147: usb_device_id = unsafe { core::mem::zeroed() };
            __t147.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t147.idVendor = 0x0851u16;
            __t147.idProduct = 0x1543u16;
            __t147.bcdDevice_lo = 0x0200u16;
            __t147.bcdDevice_hi = 0x0200u16;
            __t147.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t147
        },
        {
            let mut __t148: usb_device_id = unsafe { core::mem::zeroed() };
            __t148.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t148.idVendor = 0x085au16;
            __t148.idProduct = 0x0026u16;
            __t148.bcdDevice_lo = 0x0100u16;
            __t148.bcdDevice_hi = 0x0133u16;
            __t148.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t148
        },
        {
            let mut __t149: usb_device_id = unsafe { core::mem::zeroed() };
            __t149.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t149.idVendor = 0x085au16;
            __t149.idProduct = 0x0028u16;
            __t149.bcdDevice_lo = 0x0100u16;
            __t149.bcdDevice_hi = 0x0133u16;
            __t149.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t149
        },
        {
            let mut __t150: usb_device_id = unsafe { core::mem::zeroed() };
            __t150.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t150.idVendor = 0x08bdu16;
            __t150.idProduct = 0x1100u16;
            __t150.bcdDevice_lo = 0x0000u16;
            __t150.bcdDevice_hi = 0x0000u16;
            __t150.driver_info = US_FL_SINGLE_LUN as u64;
            __t150
        },
        {
            let mut __t151: usb_device_id = unsafe { core::mem::zeroed() };
            __t151.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t151.idVendor = 0x08cau16;
            __t151.idProduct = 0x3103u16;
            __t151.bcdDevice_lo = 0x0100u16;
            __t151.bcdDevice_hi = 0x0100u16;
            __t151.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t151
        },
        {
            let mut __t152: usb_device_id = unsafe { core::mem::zeroed() };
            __t152.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t152.idVendor = 0x090au16;
            __t152.idProduct = 0x1001u16;
            __t152.bcdDevice_lo = 0x0100u16;
            __t152.bcdDevice_hi = 0x0100u16;
            __t152.driver_info = US_FL_NEED_OVERRIDE as u64;
            __t152
        },
        {
            let mut __t153: usb_device_id = unsafe { core::mem::zeroed() };
            __t153.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t153.idVendor = 0x090au16;
            __t153.idProduct = 0x1050u16;
            __t153.bcdDevice_lo = 0x0100u16;
            __t153.bcdDevice_hi = 0x0100u16;
            __t153.driver_info = 0i32 as u64;
            __t153
        },
        {
            let mut __t154: usb_device_id = unsafe { core::mem::zeroed() };
            __t154.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t154.idVendor = 0x090au16;
            __t154.idProduct = 0x1200u16;
            __t154.bcdDevice_lo = 0x0000u16;
            __t154.bcdDevice_hi = 39321u16;
            __t154.driver_info = 0i32 as u64;
            __t154
        },
        {
            let mut __t155: usb_device_id = unsafe { core::mem::zeroed() };
            __t155.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t155.idVendor = 0x090cu16;
            __t155.idProduct = 0x1132u16;
            __t155.bcdDevice_lo = 0x0000u16;
            __t155.bcdDevice_hi = 65535u16;
            __t155.driver_info = US_FL_FIX_CAPACITY as u64;
            __t155
        },
        {
            let mut __t156: usb_device_id = unsafe { core::mem::zeroed() };
            __t156.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t156.idVendor = 0x090cu16;
            __t156.idProduct = 0x3350u16;
            __t156.bcdDevice_lo = 0x0000u16;
            __t156.bcdDevice_hi = 65535u16;
            __t156.driver_info = US_FL_BAD_SENSE as u64;
            __t156
        },
        {
            let mut __t157: usb_device_id = unsafe { core::mem::zeroed() };
            __t157.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t157.idVendor = 0x090cu16;
            __t157.idProduct = 0x6000u16;
            __t157.bcdDevice_lo = 0x0100u16;
            __t157.bcdDevice_hi = 0x0100u16;
            __t157.driver_info = US_FL_INITIAL_READ10 as u64;
            __t157
        },
        {
            let mut __t158: usb_device_id = unsafe { core::mem::zeroed() };
            __t158.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t158.idVendor = 0x0951u16;
            __t158.idProduct = 0x1697u16;
            __t158.bcdDevice_lo = 0x0100u16;
            __t158.bcdDevice_hi = 0x0100u16;
            __t158.driver_info = US_FL_NO_WP_DETECT as u64;
            __t158
        },
        {
            let mut __t159: usb_device_id = unsafe { core::mem::zeroed() };
            __t159.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t159.idVendor = 0x0a17u16;
            __t159.idProduct = 0x0004u16;
            __t159.bcdDevice_lo = 0x1000u16;
            __t159.bcdDevice_hi = 0x1000u16;
            __t159.driver_info = US_FL_FIX_INQUIRY as u64;
            __t159
        },
        {
            let mut __t160: usb_device_id = unsafe { core::mem::zeroed() };
            __t160.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t160.idVendor = 0x0aceu16;
            __t160.idProduct = 0x2011u16;
            __t160.bcdDevice_lo = 0x0101u16;
            __t160.bcdDevice_hi = 0x0101u16;
            __t160.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t160
        },
        {
            let mut __t161: usb_device_id = unsafe { core::mem::zeroed() };
            __t161.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t161.idVendor = 0x0aceu16;
            __t161.idProduct = 0x20ffu16;
            __t161.bcdDevice_lo = 0x0101u16;
            __t161.bcdDevice_hi = 0x0101u16;
            __t161.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t161
        },
        {
            let mut __t162: usb_device_id = unsafe { core::mem::zeroed() };
            __t162.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t162.idVendor = 0x0af0u16;
            __t162.idProduct = 0x6971u16;
            __t162.bcdDevice_lo = 0x0000u16;
            __t162.bcdDevice_hi = 39321u16;
            __t162.driver_info = 0i32 as u64;
            __t162
        },
        {
            let mut __t163: usb_device_id = unsafe { core::mem::zeroed() };
            __t163.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t163.idVendor = 0x0af0u16;
            __t163.idProduct = 0x7401u16;
            __t163.bcdDevice_lo = 0x0000u16;
            __t163.bcdDevice_hi = 0x0000u16;
            __t163.driver_info = 0i32 as u64;
            __t163
        },
        {
            let mut __t164: usb_device_id = unsafe { core::mem::zeroed() };
            __t164.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t164.idVendor = 0x0af0u16;
            __t164.idProduct = 0x7501u16;
            __t164.bcdDevice_lo = 0x0000u16;
            __t164.bcdDevice_hi = 0x0000u16;
            __t164.driver_info = 0i32 as u64;
            __t164
        },
        {
            let mut __t165: usb_device_id = unsafe { core::mem::zeroed() };
            __t165.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t165.idVendor = 0x0af0u16;
            __t165.idProduct = 0x7701u16;
            __t165.bcdDevice_lo = 0x0000u16;
            __t165.bcdDevice_hi = 0x0000u16;
            __t165.driver_info = 0i32 as u64;
            __t165
        },
        {
            let mut __t166: usb_device_id = unsafe { core::mem::zeroed() };
            __t166.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t166.idVendor = 0x0af0u16;
            __t166.idProduct = 0x7706u16;
            __t166.bcdDevice_lo = 0x0000u16;
            __t166.bcdDevice_hi = 0x0000u16;
            __t166.driver_info = 0i32 as u64;
            __t166
        },
        {
            let mut __t167: usb_device_id = unsafe { core::mem::zeroed() };
            __t167.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t167.idVendor = 0x0af0u16;
            __t167.idProduct = 0x7901u16;
            __t167.bcdDevice_lo = 0x0000u16;
            __t167.bcdDevice_hi = 0x0000u16;
            __t167.driver_info = 0i32 as u64;
            __t167
        },
        {
            let mut __t168: usb_device_id = unsafe { core::mem::zeroed() };
            __t168.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t168.idVendor = 0x0af0u16;
            __t168.idProduct = 0x7a01u16;
            __t168.bcdDevice_lo = 0x0000u16;
            __t168.bcdDevice_hi = 0x0000u16;
            __t168.driver_info = 0i32 as u64;
            __t168
        },
        {
            let mut __t169: usb_device_id = unsafe { core::mem::zeroed() };
            __t169.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t169.idVendor = 0x0af0u16;
            __t169.idProduct = 0x7a05u16;
            __t169.bcdDevice_lo = 0x0000u16;
            __t169.bcdDevice_hi = 0x0000u16;
            __t169.driver_info = 0i32 as u64;
            __t169
        },
        {
            let mut __t170: usb_device_id = unsafe { core::mem::zeroed() };
            __t170.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t170.idVendor = 0x0af0u16;
            __t170.idProduct = 33536u16;
            __t170.bcdDevice_lo = 0x0000u16;
            __t170.bcdDevice_hi = 0x0000u16;
            __t170.driver_info = 0i32 as u64;
            __t170
        },
        {
            let mut __t171: usb_device_id = unsafe { core::mem::zeroed() };
            __t171.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t171.idVendor = 0x0af0u16;
            __t171.idProduct = 33538u16;
            __t171.bcdDevice_lo = 0x0000u16;
            __t171.bcdDevice_hi = 0x0000u16;
            __t171.driver_info = 0i32 as u64;
            __t171
        },
        {
            let mut __t172: usb_device_id = unsafe { core::mem::zeroed() };
            __t172.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t172.idVendor = 0x0af0u16;
            __t172.idProduct = 33540u16;
            __t172.bcdDevice_lo = 0x0000u16;
            __t172.bcdDevice_hi = 0x0000u16;
            __t172.driver_info = 0i32 as u64;
            __t172
        },
        {
            let mut __t173: usb_device_id = unsafe { core::mem::zeroed() };
            __t173.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t173.idVendor = 0x0af0u16;
            __t173.idProduct = 49408u16;
            __t173.bcdDevice_lo = 0x0000u16;
            __t173.bcdDevice_hi = 0x0000u16;
            __t173.driver_info = 0i32 as u64;
            __t173
        },
        {
            let mut __t174: usb_device_id = unsafe { core::mem::zeroed() };
            __t174.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t174.idVendor = 0x0af0u16;
            __t174.idProduct = 53335u16;
            __t174.bcdDevice_lo = 0x0000u16;
            __t174.bcdDevice_hi = 0x0000u16;
            __t174.driver_info = 0i32 as u64;
            __t174
        },
        {
            let mut __t175: usb_device_id = unsafe { core::mem::zeroed() };
            __t175.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t175.idVendor = 0x0af0u16;
            __t175.idProduct = 53336u16;
            __t175.bcdDevice_lo = 0x0000u16;
            __t175.bcdDevice_hi = 0x0000u16;
            __t175.driver_info = 0i32 as u64;
            __t175
        },
        {
            let mut __t176: usb_device_id = unsafe { core::mem::zeroed() };
            __t176.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t176.idVendor = 0x0af0u16;
            __t176.idProduct = 53591u16;
            __t176.bcdDevice_lo = 0x0000u16;
            __t176.bcdDevice_hi = 0x0000u16;
            __t176.driver_info = 0i32 as u64;
            __t176
        },
        {
            let mut __t177: usb_device_id = unsafe { core::mem::zeroed() };
            __t177.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t177.idVendor = 0x0af0u16;
            __t177.idProduct = 53847u16;
            __t177.bcdDevice_lo = 0x0000u16;
            __t177.bcdDevice_hi = 0x0000u16;
            __t177.driver_info = 0i32 as u64;
            __t177
        },
        {
            let mut __t178: usb_device_id = unsafe { core::mem::zeroed() };
            __t178.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t178.idVendor = 0x0af0u16;
            __t178.idProduct = 54103u16;
            __t178.bcdDevice_lo = 0x0000u16;
            __t178.bcdDevice_hi = 0x0000u16;
            __t178.driver_info = 0i32 as u64;
            __t178
        },
        {
            let mut __t179: usb_device_id = unsafe { core::mem::zeroed() };
            __t179.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t179.idVendor = 0x0bc2u16;
            __t179.idProduct = 0x2300u16;
            __t179.bcdDevice_lo = 0x0000u16;
            __t179.bcdDevice_hi = 39321u16;
            __t179.driver_info = US_FL_WRITE_CACHE as u64;
            __t179
        },
        {
            let mut __t180: usb_device_id = unsafe { core::mem::zeroed() };
            __t180.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t180.idVendor = 0x0bc2u16;
            __t180.idProduct = 0x3010u16;
            __t180.bcdDevice_lo = 0x0000u16;
            __t180.bcdDevice_hi = 0x0000u16;
            __t180.driver_info = US_FL_SANE_SENSE as u64;
            __t180
        },
        {
            let mut __t181: usb_device_id = unsafe { core::mem::zeroed() };
            __t181.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t181.idVendor = 0x0bc2u16;
            __t181.idProduct = 0x3332u16;
            __t181.bcdDevice_lo = 0x0000u16;
            __t181.bcdDevice_hi = 39321u16;
            __t181.driver_info = US_FL_NO_WP_DETECT as u64;
            __t181
        },
        {
            let mut __t182: usb_device_id = unsafe { core::mem::zeroed() };
            __t182.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t182.idVendor = 0x0bdau16;
            __t182.idProduct = 0x1a2bu16;
            __t182.bcdDevice_lo = 0x0000u16;
            __t182.bcdDevice_hi = 65535u16;
            __t182.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t182
        },
        {
            let mut __t183: usb_device_id = unsafe { core::mem::zeroed() };
            __t183.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t183.idVendor = 0x0bdau16;
            __t183.idProduct = 41362u16;
            __t183.bcdDevice_lo = 0x0000u16;
            __t183.bcdDevice_hi = 65535u16;
            __t183.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t183
        },
        {
            let mut __t184: usb_device_id = unsafe { core::mem::zeroed() };
            __t184.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t184.idVendor = 0x0d49u16;
            __t184.idProduct = 0x7310u16;
            __t184.bcdDevice_lo = 0x0000u16;
            __t184.bcdDevice_hi = 39321u16;
            __t184.driver_info = US_FL_SANE_SENSE as u64;
            __t184
        },
        {
            let mut __t185: usb_device_id = unsafe { core::mem::zeroed() };
            __t185.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t185.idVendor = 0x0c45u16;
            __t185.idProduct = 0x1060u16;
            __t185.bcdDevice_lo = 0x0100u16;
            __t185.bcdDevice_hi = 0x0100u16;
            __t185.driver_info = US_FL_SINGLE_LUN as u64;
            __t185
        },
        {
            let mut __t186: usb_device_id = unsafe { core::mem::zeroed() };
            __t186.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t186.idVendor = 0x0d96u16;
            __t186.idProduct = 0x410au16;
            __t186.bcdDevice_lo = 0x0001u16;
            __t186.bcdDevice_hi = 65535u16;
            __t186.driver_info = US_FL_FIX_INQUIRY as u64;
            __t186
        },
        {
            let mut __t187: usb_device_id = unsafe { core::mem::zeroed() };
            __t187.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t187.idVendor = 0x0d96u16;
            __t187.idProduct = 0x5200u16;
            __t187.bcdDevice_lo = 0x0001u16;
            __t187.bcdDevice_hi = 0x0200u16;
            __t187.driver_info = US_FL_FIX_INQUIRY as u64;
            __t187
        },
        {
            let mut __t188: usb_device_id = unsafe { core::mem::zeroed() };
            __t188.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t188.idVendor = 0x0dc4u16;
            __t188.idProduct = 0x0073u16;
            __t188.bcdDevice_lo = 0x0000u16;
            __t188.bcdDevice_hi = 0x0000u16;
            __t188.driver_info = US_FL_FIX_CAPACITY as u64;
            __t188
        },
        {
            let mut __t189: usb_device_id = unsafe { core::mem::zeroed() };
            __t189.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t189.idVendor = 0x0dd8u16;
            __t189.idProduct = 0x1060u16;
            __t189.bcdDevice_lo = 0x0000u16;
            __t189.bcdDevice_hi = 65535u16;
            __t189.driver_info = US_FL_FIX_INQUIRY as u64;
            __t189
        },
        {
            let mut __t190: usb_device_id = unsafe { core::mem::zeroed() };
            __t190.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t190.idVendor = 0x0dd8u16;
            __t190.idProduct = 53762u16;
            __t190.bcdDevice_lo = 0x0000u16;
            __t190.bcdDevice_hi = 39321u16;
            __t190.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t190
        },
        {
            let mut __t191: usb_device_id = unsafe { core::mem::zeroed() };
            __t191.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t191.idVendor = 0x0ddau16;
            __t191.idProduct = 0x0001u16;
            __t191.bcdDevice_lo = 0x0012u16;
            __t191.bcdDevice_hi = 0x0012u16;
            __t191.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t191
        },
        {
            let mut __t192: usb_device_id = unsafe { core::mem::zeroed() };
            __t192.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t192.idVendor = 0x0ddau16;
            __t192.idProduct = 0x0301u16;
            __t192.bcdDevice_lo = 0x0012u16;
            __t192.bcdDevice_hi = 0x0012u16;
            __t192.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t192
        },
        {
            let mut __t193: usb_device_id = unsafe { core::mem::zeroed() };
            __t193.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t193.idVendor = 0x0e21u16;
            __t193.idProduct = 0x0520u16;
            __t193.bcdDevice_lo = 0x0100u16;
            __t193.bcdDevice_hi = 0x0100u16;
            __t193.driver_info = US_FL_NEED_OVERRIDE as u64;
            __t193
        },
        {
            let mut __t194: usb_device_id = unsafe { core::mem::zeroed() };
            __t194.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t194.idVendor = 0x0ed1u16;
            __t194.idProduct = 0x6660u16;
            __t194.bcdDevice_lo = 0x0100u16;
            __t194.bcdDevice_hi = 0x0300u16;
            __t194.driver_info = US_FL_FIX_INQUIRY as u64;
            __t194
        },
        {
            let mut __t195: usb_device_id = unsafe { core::mem::zeroed() };
            __t195.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t195.idVendor = 0x0ea0u16;
            __t195.idProduct = 0x2168u16;
            __t195.bcdDevice_lo = 0x0110u16;
            __t195.bcdDevice_hi = 0x0110u16;
            __t195.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t195
        },
        {
            let mut __t196: usb_device_id = unsafe { core::mem::zeroed() };
            __t196.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t196.idVendor = 0x0ea0u16;
            __t196.idProduct = 0x6828u16;
            __t196.bcdDevice_lo = 0x0110u16;
            __t196.bcdDevice_hi = 0x0110u16;
            __t196.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t196
        },
        {
            let mut __t197: usb_device_id = unsafe { core::mem::zeroed() };
            __t197.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t197.idVendor = 0x0ed1u16;
            __t197.idProduct = 0x7636u16;
            __t197.bcdDevice_lo = 0x0103u16;
            __t197.bcdDevice_hi = 0x0103u16;
            __t197.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_GO_SLOW
                | US_FL_MAX_SECTORS_64) as u64;
            __t197
        },
        {
            let mut __t198: usb_device_id = unsafe { core::mem::zeroed() };
            __t198.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t198.idVendor = 0x0f19u16;
            __t198.idProduct = 0x0103u16;
            __t198.bcdDevice_lo = 0x0100u16;
            __t198.bcdDevice_hi = 0x0100u16;
            __t198.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t198
        },
        {
            let mut __t199: usb_device_id = unsafe { core::mem::zeroed() };
            __t199.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t199.idVendor = 0x0f19u16;
            __t199.idProduct = 0x0105u16;
            __t199.bcdDevice_lo = 0x0100u16;
            __t199.bcdDevice_hi = 0x0100u16;
            __t199.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t199
        },
        {
            let mut __t200: usb_device_id = unsafe { core::mem::zeroed() };
            __t200.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t200.idVendor = 0x0f88u16;
            __t200.idProduct = 0x042eu16;
            __t200.bcdDevice_lo = 0x0100u16;
            __t200.bcdDevice_hi = 0x0100u16;
            __t200.driver_info = US_FL_FIX_CAPACITY as u64;
            __t200
        },
        {
            let mut __t201: usb_device_id = unsafe { core::mem::zeroed() };
            __t201.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t201.idVendor = 0x0fcau16;
            __t201.idProduct = 32772u16;
            __t201.bcdDevice_lo = 0x0201u16;
            __t201.bcdDevice_hi = 0x0201u16;
            __t201.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t201
        },
        {
            let mut __t202: usb_device_id = unsafe { core::mem::zeroed() };
            __t202.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t202.idVendor = 0x0fceu16;
            __t202.idProduct = 53256u16;
            __t202.bcdDevice_lo = 0x0000u16;
            __t202.bcdDevice_hi = 0x0000u16;
            __t202.driver_info = US_FL_NO_WP_DETECT as u64;
            __t202
        },
        {
            let mut __t203: usb_device_id = unsafe { core::mem::zeroed() };
            __t203.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t203.idVendor = 0x0fceu16;
            __t203.idProduct = 53473u16;
            __t203.bcdDevice_lo = 0x0000u16;
            __t203.bcdDevice_hi = 0x0000u16;
            __t203.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t203
        },
        {
            let mut __t204: usb_device_id = unsafe { core::mem::zeroed() };
            __t204.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t204.idVendor = 0x0fceu16;
            __t204.idProduct = 57392u16;
            __t204.bcdDevice_lo = 0x0000u16;
            __t204.bcdDevice_hi = 0x0000u16;
            __t204.driver_info = (US_FL_FIX_CAPACITY | US_FL_IGNORE_RESIDUE) as u64;
            __t204
        },
        {
            let mut __t205: usb_device_id = unsafe { core::mem::zeroed() };
            __t205.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t205.idVendor = 0x0fceu16;
            __t205.idProduct = 57393u16;
            __t205.bcdDevice_lo = 0x0000u16;
            __t205.bcdDevice_hi = 0x0000u16;
            __t205.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_FIX_CAPACITY) as u64;
            __t205
        },
        {
            let mut __t206: usb_device_id = unsafe { core::mem::zeroed() };
            __t206.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t206.idVendor = 0x0fceu16;
            __t206.idProduct = 57490u16;
            __t206.bcdDevice_lo = 0x0000u16;
            __t206.bcdDevice_hi = 0x0000u16;
            __t206.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t206
        },
        {
            let mut __t207: usb_device_id = unsafe { core::mem::zeroed() };
            __t207.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t207.idVendor = 0x1019u16;
            __t207.idProduct = 0x0c55u16;
            __t207.bcdDevice_lo = 0x0000u16;
            __t207.bcdDevice_hi = 0x0110u16;
            __t207.driver_info = 0i32 as u64;
            __t207
        },
        {
            let mut __t208: usb_device_id = unsafe { core::mem::zeroed() };
            __t208.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t208.idVendor = 0x1058u16;
            __t208.idProduct = 0x0704u16;
            __t208.bcdDevice_lo = 0x0000u16;
            __t208.bcdDevice_hi = 39321u16;
            __t208.driver_info = US_FL_SANE_SENSE as u64;
            __t208
        },
        {
            let mut __t209: usb_device_id = unsafe { core::mem::zeroed() };
            __t209.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t209.idVendor = 0x1058u16;
            __t209.idProduct = 0x070au16;
            __t209.bcdDevice_lo = 0x0000u16;
            __t209.bcdDevice_hi = 39321u16;
            __t209.driver_info = US_FL_WRITE_CACHE as u64;
            __t209
        },
        {
            let mut __t210: usb_device_id = unsafe { core::mem::zeroed() };
            __t210.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t210.idVendor = 0x10d6u16;
            __t210.idProduct = 0x2200u16;
            __t210.bcdDevice_lo = 0x0100u16;
            __t210.bcdDevice_hi = 0x0100u16;
            __t210.driver_info = 0i32 as u64;
            __t210
        },
        {
            let mut __t211: usb_device_id = unsafe { core::mem::zeroed() };
            __t211.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t211.idVendor = 0x1186u16;
            __t211.idProduct = 0x3e04u16;
            __t211.bcdDevice_lo = 0x0000u16;
            __t211.bcdDevice_hi = 0x0000u16;
            __t211.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t211
        },
        {
            let mut __t212: usb_device_id = unsafe { core::mem::zeroed() };
            __t212.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t212.idVendor = 0x1199u16;
            __t212.idProduct = 0x0fffu16;
            __t212.bcdDevice_lo = 0x0000u16;
            __t212.bcdDevice_hi = 39321u16;
            __t212.driver_info = 0i32 as u64;
            __t212
        },
        {
            let mut __t213: usb_device_id = unsafe { core::mem::zeroed() };
            __t213.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t213.idVendor = 0x1210u16;
            __t213.idProduct = 0x0003u16;
            __t213.bcdDevice_lo = 0x0100u16;
            __t213.bcdDevice_hi = 0x0100u16;
            __t213.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t213
        },
        {
            let mut __t214: usb_device_id = unsafe { core::mem::zeroed() };
            __t214.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t214.idVendor = 0x12d1u16;
            __t214.idProduct = 0x1001u16;
            __t214.bcdDevice_lo = 0x0000u16;
            __t214.bcdDevice_hi = 0x0000u16;
            __t214.driver_info = 0i32 as u64;
            __t214
        },
        {
            let mut __t215: usb_device_id = unsafe { core::mem::zeroed() };
            __t215.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t215.idVendor = 0x12d1u16;
            __t215.idProduct = 0x1003u16;
            __t215.bcdDevice_lo = 0x0000u16;
            __t215.bcdDevice_hi = 0x0000u16;
            __t215.driver_info = 0i32 as u64;
            __t215
        },
        {
            let mut __t216: usb_device_id = unsafe { core::mem::zeroed() };
            __t216.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t216.idVendor = 0x12d1u16;
            __t216.idProduct = 0x1004u16;
            __t216.bcdDevice_lo = 0x0000u16;
            __t216.bcdDevice_hi = 0x0000u16;
            __t216.driver_info = 0i32 as u64;
            __t216
        },
        {
            let mut __t217: usb_device_id = unsafe { core::mem::zeroed() };
            __t217.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t217.idVendor = 0x12d1u16;
            __t217.idProduct = 0x1401u16;
            __t217.bcdDevice_lo = 0x0000u16;
            __t217.bcdDevice_hi = 0x0000u16;
            __t217.driver_info = 0i32 as u64;
            __t217
        },
        {
            let mut __t218: usb_device_id = unsafe { core::mem::zeroed() };
            __t218.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t218.idVendor = 0x12d1u16;
            __t218.idProduct = 0x1402u16;
            __t218.bcdDevice_lo = 0x0000u16;
            __t218.bcdDevice_hi = 0x0000u16;
            __t218.driver_info = 0i32 as u64;
            __t218
        },
        {
            let mut __t219: usb_device_id = unsafe { core::mem::zeroed() };
            __t219.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t219.idVendor = 0x12d1u16;
            __t219.idProduct = 0x1403u16;
            __t219.bcdDevice_lo = 0x0000u16;
            __t219.bcdDevice_hi = 0x0000u16;
            __t219.driver_info = 0i32 as u64;
            __t219
        },
        {
            let mut __t220: usb_device_id = unsafe { core::mem::zeroed() };
            __t220.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t220.idVendor = 0x12d1u16;
            __t220.idProduct = 0x1404u16;
            __t220.bcdDevice_lo = 0x0000u16;
            __t220.bcdDevice_hi = 0x0000u16;
            __t220.driver_info = 0i32 as u64;
            __t220
        },
        {
            let mut __t221: usb_device_id = unsafe { core::mem::zeroed() };
            __t221.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t221.idVendor = 0x12d1u16;
            __t221.idProduct = 0x1405u16;
            __t221.bcdDevice_lo = 0x0000u16;
            __t221.bcdDevice_hi = 0x0000u16;
            __t221.driver_info = 0i32 as u64;
            __t221
        },
        {
            let mut __t222: usb_device_id = unsafe { core::mem::zeroed() };
            __t222.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t222.idVendor = 0x12d1u16;
            __t222.idProduct = 0x1406u16;
            __t222.bcdDevice_lo = 0x0000u16;
            __t222.bcdDevice_hi = 0x0000u16;
            __t222.driver_info = 0i32 as u64;
            __t222
        },
        {
            let mut __t223: usb_device_id = unsafe { core::mem::zeroed() };
            __t223.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t223.idVendor = 0x12d1u16;
            __t223.idProduct = 0x1407u16;
            __t223.bcdDevice_lo = 0x0000u16;
            __t223.bcdDevice_hi = 0x0000u16;
            __t223.driver_info = 0i32 as u64;
            __t223
        },
        {
            let mut __t224: usb_device_id = unsafe { core::mem::zeroed() };
            __t224.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t224.idVendor = 0x12d1u16;
            __t224.idProduct = 0x1408u16;
            __t224.bcdDevice_lo = 0x0000u16;
            __t224.bcdDevice_hi = 0x0000u16;
            __t224.driver_info = 0i32 as u64;
            __t224
        },
        {
            let mut __t225: usb_device_id = unsafe { core::mem::zeroed() };
            __t225.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t225.idVendor = 0x12d1u16;
            __t225.idProduct = 0x1409u16;
            __t225.bcdDevice_lo = 0x0000u16;
            __t225.bcdDevice_hi = 0x0000u16;
            __t225.driver_info = 0i32 as u64;
            __t225
        },
        {
            let mut __t226: usb_device_id = unsafe { core::mem::zeroed() };
            __t226.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t226.idVendor = 0x12d1u16;
            __t226.idProduct = 0x140au16;
            __t226.bcdDevice_lo = 0x0000u16;
            __t226.bcdDevice_hi = 0x0000u16;
            __t226.driver_info = 0i32 as u64;
            __t226
        },
        {
            let mut __t227: usb_device_id = unsafe { core::mem::zeroed() };
            __t227.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t227.idVendor = 0x12d1u16;
            __t227.idProduct = 0x140bu16;
            __t227.bcdDevice_lo = 0x0000u16;
            __t227.bcdDevice_hi = 0x0000u16;
            __t227.driver_info = 0i32 as u64;
            __t227
        },
        {
            let mut __t228: usb_device_id = unsafe { core::mem::zeroed() };
            __t228.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t228.idVendor = 0x12d1u16;
            __t228.idProduct = 0x140cu16;
            __t228.bcdDevice_lo = 0x0000u16;
            __t228.bcdDevice_hi = 0x0000u16;
            __t228.driver_info = 0i32 as u64;
            __t228
        },
        {
            let mut __t229: usb_device_id = unsafe { core::mem::zeroed() };
            __t229.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t229.idVendor = 0x12d1u16;
            __t229.idProduct = 0x140du16;
            __t229.bcdDevice_lo = 0x0000u16;
            __t229.bcdDevice_hi = 0x0000u16;
            __t229.driver_info = 0i32 as u64;
            __t229
        },
        {
            let mut __t230: usb_device_id = unsafe { core::mem::zeroed() };
            __t230.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t230.idVendor = 0x12d1u16;
            __t230.idProduct = 0x140eu16;
            __t230.bcdDevice_lo = 0x0000u16;
            __t230.bcdDevice_hi = 0x0000u16;
            __t230.driver_info = 0i32 as u64;
            __t230
        },
        {
            let mut __t231: usb_device_id = unsafe { core::mem::zeroed() };
            __t231.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t231.idVendor = 0x12d1u16;
            __t231.idProduct = 0x140fu16;
            __t231.bcdDevice_lo = 0x0000u16;
            __t231.bcdDevice_hi = 0x0000u16;
            __t231.driver_info = 0i32 as u64;
            __t231
        },
        {
            let mut __t232: usb_device_id = unsafe { core::mem::zeroed() };
            __t232.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t232.idVendor = 0x12d1u16;
            __t232.idProduct = 0x1410u16;
            __t232.bcdDevice_lo = 0x0000u16;
            __t232.bcdDevice_hi = 0x0000u16;
            __t232.driver_info = 0i32 as u64;
            __t232
        },
        {
            let mut __t233: usb_device_id = unsafe { core::mem::zeroed() };
            __t233.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t233.idVendor = 0x12d1u16;
            __t233.idProduct = 0x1411u16;
            __t233.bcdDevice_lo = 0x0000u16;
            __t233.bcdDevice_hi = 0x0000u16;
            __t233.driver_info = 0i32 as u64;
            __t233
        },
        {
            let mut __t234: usb_device_id = unsafe { core::mem::zeroed() };
            __t234.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t234.idVendor = 0x12d1u16;
            __t234.idProduct = 0x1412u16;
            __t234.bcdDevice_lo = 0x0000u16;
            __t234.bcdDevice_hi = 0x0000u16;
            __t234.driver_info = 0i32 as u64;
            __t234
        },
        {
            let mut __t235: usb_device_id = unsafe { core::mem::zeroed() };
            __t235.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t235.idVendor = 0x12d1u16;
            __t235.idProduct = 0x1413u16;
            __t235.bcdDevice_lo = 0x0000u16;
            __t235.bcdDevice_hi = 0x0000u16;
            __t235.driver_info = 0i32 as u64;
            __t235
        },
        {
            let mut __t236: usb_device_id = unsafe { core::mem::zeroed() };
            __t236.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t236.idVendor = 0x12d1u16;
            __t236.idProduct = 0x1414u16;
            __t236.bcdDevice_lo = 0x0000u16;
            __t236.bcdDevice_hi = 0x0000u16;
            __t236.driver_info = 0i32 as u64;
            __t236
        },
        {
            let mut __t237: usb_device_id = unsafe { core::mem::zeroed() };
            __t237.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t237.idVendor = 0x12d1u16;
            __t237.idProduct = 0x1415u16;
            __t237.bcdDevice_lo = 0x0000u16;
            __t237.bcdDevice_hi = 0x0000u16;
            __t237.driver_info = 0i32 as u64;
            __t237
        },
        {
            let mut __t238: usb_device_id = unsafe { core::mem::zeroed() };
            __t238.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t238.idVendor = 0x12d1u16;
            __t238.idProduct = 0x1416u16;
            __t238.bcdDevice_lo = 0x0000u16;
            __t238.bcdDevice_hi = 0x0000u16;
            __t238.driver_info = 0i32 as u64;
            __t238
        },
        {
            let mut __t239: usb_device_id = unsafe { core::mem::zeroed() };
            __t239.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t239.idVendor = 0x12d1u16;
            __t239.idProduct = 0x1417u16;
            __t239.bcdDevice_lo = 0x0000u16;
            __t239.bcdDevice_hi = 0x0000u16;
            __t239.driver_info = 0i32 as u64;
            __t239
        },
        {
            let mut __t240: usb_device_id = unsafe { core::mem::zeroed() };
            __t240.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t240.idVendor = 0x12d1u16;
            __t240.idProduct = 0x1418u16;
            __t240.bcdDevice_lo = 0x0000u16;
            __t240.bcdDevice_hi = 0x0000u16;
            __t240.driver_info = 0i32 as u64;
            __t240
        },
        {
            let mut __t241: usb_device_id = unsafe { core::mem::zeroed() };
            __t241.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t241.idVendor = 0x12d1u16;
            __t241.idProduct = 0x1419u16;
            __t241.bcdDevice_lo = 0x0000u16;
            __t241.bcdDevice_hi = 0x0000u16;
            __t241.driver_info = 0i32 as u64;
            __t241
        },
        {
            let mut __t242: usb_device_id = unsafe { core::mem::zeroed() };
            __t242.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t242.idVendor = 0x12d1u16;
            __t242.idProduct = 0x141au16;
            __t242.bcdDevice_lo = 0x0000u16;
            __t242.bcdDevice_hi = 0x0000u16;
            __t242.driver_info = 0i32 as u64;
            __t242
        },
        {
            let mut __t243: usb_device_id = unsafe { core::mem::zeroed() };
            __t243.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t243.idVendor = 0x12d1u16;
            __t243.idProduct = 0x141bu16;
            __t243.bcdDevice_lo = 0x0000u16;
            __t243.bcdDevice_hi = 0x0000u16;
            __t243.driver_info = 0i32 as u64;
            __t243
        },
        {
            let mut __t244: usb_device_id = unsafe { core::mem::zeroed() };
            __t244.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t244.idVendor = 0x12d1u16;
            __t244.idProduct = 0x141cu16;
            __t244.bcdDevice_lo = 0x0000u16;
            __t244.bcdDevice_hi = 0x0000u16;
            __t244.driver_info = 0i32 as u64;
            __t244
        },
        {
            let mut __t245: usb_device_id = unsafe { core::mem::zeroed() };
            __t245.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t245.idVendor = 0x12d1u16;
            __t245.idProduct = 0x141du16;
            __t245.bcdDevice_lo = 0x0000u16;
            __t245.bcdDevice_hi = 0x0000u16;
            __t245.driver_info = 0i32 as u64;
            __t245
        },
        {
            let mut __t246: usb_device_id = unsafe { core::mem::zeroed() };
            __t246.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t246.idVendor = 0x12d1u16;
            __t246.idProduct = 0x141eu16;
            __t246.bcdDevice_lo = 0x0000u16;
            __t246.bcdDevice_hi = 0x0000u16;
            __t246.driver_info = 0i32 as u64;
            __t246
        },
        {
            let mut __t247: usb_device_id = unsafe { core::mem::zeroed() };
            __t247.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t247.idVendor = 0x12d1u16;
            __t247.idProduct = 0x141fu16;
            __t247.bcdDevice_lo = 0x0000u16;
            __t247.bcdDevice_hi = 0x0000u16;
            __t247.driver_info = 0i32 as u64;
            __t247
        },
        {
            let mut __t248: usb_device_id = unsafe { core::mem::zeroed() };
            __t248.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t248.idVendor = 0x12d1u16;
            __t248.idProduct = 0x1420u16;
            __t248.bcdDevice_lo = 0x0000u16;
            __t248.bcdDevice_hi = 0x0000u16;
            __t248.driver_info = 0i32 as u64;
            __t248
        },
        {
            let mut __t249: usb_device_id = unsafe { core::mem::zeroed() };
            __t249.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t249.idVendor = 0x12d1u16;
            __t249.idProduct = 0x1421u16;
            __t249.bcdDevice_lo = 0x0000u16;
            __t249.bcdDevice_hi = 0x0000u16;
            __t249.driver_info = 0i32 as u64;
            __t249
        },
        {
            let mut __t250: usb_device_id = unsafe { core::mem::zeroed() };
            __t250.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t250.idVendor = 0x12d1u16;
            __t250.idProduct = 0x1422u16;
            __t250.bcdDevice_lo = 0x0000u16;
            __t250.bcdDevice_hi = 0x0000u16;
            __t250.driver_info = 0i32 as u64;
            __t250
        },
        {
            let mut __t251: usb_device_id = unsafe { core::mem::zeroed() };
            __t251.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t251.idVendor = 0x12d1u16;
            __t251.idProduct = 0x1423u16;
            __t251.bcdDevice_lo = 0x0000u16;
            __t251.bcdDevice_hi = 0x0000u16;
            __t251.driver_info = 0i32 as u64;
            __t251
        },
        {
            let mut __t252: usb_device_id = unsafe { core::mem::zeroed() };
            __t252.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t252.idVendor = 0x12d1u16;
            __t252.idProduct = 0x1424u16;
            __t252.bcdDevice_lo = 0x0000u16;
            __t252.bcdDevice_hi = 0x0000u16;
            __t252.driver_info = 0i32 as u64;
            __t252
        },
        {
            let mut __t253: usb_device_id = unsafe { core::mem::zeroed() };
            __t253.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t253.idVendor = 0x12d1u16;
            __t253.idProduct = 0x1425u16;
            __t253.bcdDevice_lo = 0x0000u16;
            __t253.bcdDevice_hi = 0x0000u16;
            __t253.driver_info = 0i32 as u64;
            __t253
        },
        {
            let mut __t254: usb_device_id = unsafe { core::mem::zeroed() };
            __t254.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t254.idVendor = 0x12d1u16;
            __t254.idProduct = 0x1426u16;
            __t254.bcdDevice_lo = 0x0000u16;
            __t254.bcdDevice_hi = 0x0000u16;
            __t254.driver_info = 0i32 as u64;
            __t254
        },
        {
            let mut __t255: usb_device_id = unsafe { core::mem::zeroed() };
            __t255.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t255.idVendor = 0x12d1u16;
            __t255.idProduct = 0x1427u16;
            __t255.bcdDevice_lo = 0x0000u16;
            __t255.bcdDevice_hi = 0x0000u16;
            __t255.driver_info = 0i32 as u64;
            __t255
        },
        {
            let mut __t256: usb_device_id = unsafe { core::mem::zeroed() };
            __t256.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t256.idVendor = 0x12d1u16;
            __t256.idProduct = 0x1428u16;
            __t256.bcdDevice_lo = 0x0000u16;
            __t256.bcdDevice_hi = 0x0000u16;
            __t256.driver_info = 0i32 as u64;
            __t256
        },
        {
            let mut __t257: usb_device_id = unsafe { core::mem::zeroed() };
            __t257.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t257.idVendor = 0x12d1u16;
            __t257.idProduct = 0x1429u16;
            __t257.bcdDevice_lo = 0x0000u16;
            __t257.bcdDevice_hi = 0x0000u16;
            __t257.driver_info = 0i32 as u64;
            __t257
        },
        {
            let mut __t258: usb_device_id = unsafe { core::mem::zeroed() };
            __t258.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t258.idVendor = 0x12d1u16;
            __t258.idProduct = 0x142au16;
            __t258.bcdDevice_lo = 0x0000u16;
            __t258.bcdDevice_hi = 0x0000u16;
            __t258.driver_info = 0i32 as u64;
            __t258
        },
        {
            let mut __t259: usb_device_id = unsafe { core::mem::zeroed() };
            __t259.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t259.idVendor = 0x12d1u16;
            __t259.idProduct = 0x142bu16;
            __t259.bcdDevice_lo = 0x0000u16;
            __t259.bcdDevice_hi = 0x0000u16;
            __t259.driver_info = 0i32 as u64;
            __t259
        },
        {
            let mut __t260: usb_device_id = unsafe { core::mem::zeroed() };
            __t260.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t260.idVendor = 0x12d1u16;
            __t260.idProduct = 0x142cu16;
            __t260.bcdDevice_lo = 0x0000u16;
            __t260.bcdDevice_hi = 0x0000u16;
            __t260.driver_info = 0i32 as u64;
            __t260
        },
        {
            let mut __t261: usb_device_id = unsafe { core::mem::zeroed() };
            __t261.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t261.idVendor = 0x12d1u16;
            __t261.idProduct = 0x142du16;
            __t261.bcdDevice_lo = 0x0000u16;
            __t261.bcdDevice_hi = 0x0000u16;
            __t261.driver_info = 0i32 as u64;
            __t261
        },
        {
            let mut __t262: usb_device_id = unsafe { core::mem::zeroed() };
            __t262.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t262.idVendor = 0x12d1u16;
            __t262.idProduct = 0x142eu16;
            __t262.bcdDevice_lo = 0x0000u16;
            __t262.bcdDevice_hi = 0x0000u16;
            __t262.driver_info = 0i32 as u64;
            __t262
        },
        {
            let mut __t263: usb_device_id = unsafe { core::mem::zeroed() };
            __t263.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t263.idVendor = 0x12d1u16;
            __t263.idProduct = 0x142fu16;
            __t263.bcdDevice_lo = 0x0000u16;
            __t263.bcdDevice_hi = 0x0000u16;
            __t263.driver_info = 0i32 as u64;
            __t263
        },
        {
            let mut __t264: usb_device_id = unsafe { core::mem::zeroed() };
            __t264.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t264.idVendor = 0x12d1u16;
            __t264.idProduct = 0x1430u16;
            __t264.bcdDevice_lo = 0x0000u16;
            __t264.bcdDevice_hi = 0x0000u16;
            __t264.driver_info = 0i32 as u64;
            __t264
        },
        {
            let mut __t265: usb_device_id = unsafe { core::mem::zeroed() };
            __t265.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t265.idVendor = 0x12d1u16;
            __t265.idProduct = 0x1431u16;
            __t265.bcdDevice_lo = 0x0000u16;
            __t265.bcdDevice_hi = 0x0000u16;
            __t265.driver_info = 0i32 as u64;
            __t265
        },
        {
            let mut __t266: usb_device_id = unsafe { core::mem::zeroed() };
            __t266.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t266.idVendor = 0x12d1u16;
            __t266.idProduct = 0x1432u16;
            __t266.bcdDevice_lo = 0x0000u16;
            __t266.bcdDevice_hi = 0x0000u16;
            __t266.driver_info = 0i32 as u64;
            __t266
        },
        {
            let mut __t267: usb_device_id = unsafe { core::mem::zeroed() };
            __t267.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t267.idVendor = 0x12d1u16;
            __t267.idProduct = 0x1433u16;
            __t267.bcdDevice_lo = 0x0000u16;
            __t267.bcdDevice_hi = 0x0000u16;
            __t267.driver_info = 0i32 as u64;
            __t267
        },
        {
            let mut __t268: usb_device_id = unsafe { core::mem::zeroed() };
            __t268.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t268.idVendor = 0x12d1u16;
            __t268.idProduct = 0x1434u16;
            __t268.bcdDevice_lo = 0x0000u16;
            __t268.bcdDevice_hi = 0x0000u16;
            __t268.driver_info = 0i32 as u64;
            __t268
        },
        {
            let mut __t269: usb_device_id = unsafe { core::mem::zeroed() };
            __t269.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t269.idVendor = 0x12d1u16;
            __t269.idProduct = 0x1435u16;
            __t269.bcdDevice_lo = 0x0000u16;
            __t269.bcdDevice_hi = 0x0000u16;
            __t269.driver_info = 0i32 as u64;
            __t269
        },
        {
            let mut __t270: usb_device_id = unsafe { core::mem::zeroed() };
            __t270.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t270.idVendor = 0x12d1u16;
            __t270.idProduct = 0x1436u16;
            __t270.bcdDevice_lo = 0x0000u16;
            __t270.bcdDevice_hi = 0x0000u16;
            __t270.driver_info = 0i32 as u64;
            __t270
        },
        {
            let mut __t271: usb_device_id = unsafe { core::mem::zeroed() };
            __t271.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t271.idVendor = 0x12d1u16;
            __t271.idProduct = 0x1437u16;
            __t271.bcdDevice_lo = 0x0000u16;
            __t271.bcdDevice_hi = 0x0000u16;
            __t271.driver_info = 0i32 as u64;
            __t271
        },
        {
            let mut __t272: usb_device_id = unsafe { core::mem::zeroed() };
            __t272.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t272.idVendor = 0x12d1u16;
            __t272.idProduct = 0x1438u16;
            __t272.bcdDevice_lo = 0x0000u16;
            __t272.bcdDevice_hi = 0x0000u16;
            __t272.driver_info = 0i32 as u64;
            __t272
        },
        {
            let mut __t273: usb_device_id = unsafe { core::mem::zeroed() };
            __t273.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t273.idVendor = 0x12d1u16;
            __t273.idProduct = 0x1439u16;
            __t273.bcdDevice_lo = 0x0000u16;
            __t273.bcdDevice_hi = 0x0000u16;
            __t273.driver_info = 0i32 as u64;
            __t273
        },
        {
            let mut __t274: usb_device_id = unsafe { core::mem::zeroed() };
            __t274.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t274.idVendor = 0x12d1u16;
            __t274.idProduct = 0x143au16;
            __t274.bcdDevice_lo = 0x0000u16;
            __t274.bcdDevice_hi = 0x0000u16;
            __t274.driver_info = 0i32 as u64;
            __t274
        },
        {
            let mut __t275: usb_device_id = unsafe { core::mem::zeroed() };
            __t275.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t275.idVendor = 0x12d1u16;
            __t275.idProduct = 0x143bu16;
            __t275.bcdDevice_lo = 0x0000u16;
            __t275.bcdDevice_hi = 0x0000u16;
            __t275.driver_info = 0i32 as u64;
            __t275
        },
        {
            let mut __t276: usb_device_id = unsafe { core::mem::zeroed() };
            __t276.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t276.idVendor = 0x12d1u16;
            __t276.idProduct = 0x143cu16;
            __t276.bcdDevice_lo = 0x0000u16;
            __t276.bcdDevice_hi = 0x0000u16;
            __t276.driver_info = 0i32 as u64;
            __t276
        },
        {
            let mut __t277: usb_device_id = unsafe { core::mem::zeroed() };
            __t277.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t277.idVendor = 0x12d1u16;
            __t277.idProduct = 0x143du16;
            __t277.bcdDevice_lo = 0x0000u16;
            __t277.bcdDevice_hi = 0x0000u16;
            __t277.driver_info = 0i32 as u64;
            __t277
        },
        {
            let mut __t278: usb_device_id = unsafe { core::mem::zeroed() };
            __t278.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t278.idVendor = 0x12d1u16;
            __t278.idProduct = 0x143eu16;
            __t278.bcdDevice_lo = 0x0000u16;
            __t278.bcdDevice_hi = 0x0000u16;
            __t278.driver_info = 0i32 as u64;
            __t278
        },
        {
            let mut __t279: usb_device_id = unsafe { core::mem::zeroed() };
            __t279.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t279.idVendor = 0x12d1u16;
            __t279.idProduct = 0x143fu16;
            __t279.bcdDevice_lo = 0x0000u16;
            __t279.bcdDevice_hi = 0x0000u16;
            __t279.driver_info = 0i32 as u64;
            __t279
        },
        {
            let mut __t280: usb_device_id = unsafe { core::mem::zeroed() };
            __t280.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t280.idVendor = 0x132bu16;
            __t280.idProduct = 0x000bu16;
            __t280.bcdDevice_lo = 0x0001u16;
            __t280.bcdDevice_hi = 0x0001u16;
            __t280.driver_info = 0i32 as u64;
            __t280
        },
        {
            let mut __t281: usb_device_id = unsafe { core::mem::zeroed() };
            __t281.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t281.idVendor = 0x1370u16;
            __t281.idProduct = 0x6828u16;
            __t281.bcdDevice_lo = 0x0110u16;
            __t281.bcdDevice_hi = 0x0110u16;
            __t281.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t281
        },
        {
            let mut __t282: usb_device_id = unsafe { core::mem::zeroed() };
            __t282.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t282.idVendor = 0x13fdu16;
            __t282.idProduct = 0x3609u16;
            __t282.bcdDevice_lo = 0x0209u16;
            __t282.bcdDevice_hi = 0x0209u16;
            __t282.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t282
        },
        {
            let mut __t283: usb_device_id = unsafe { core::mem::zeroed() };
            __t283.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t283.idVendor = 0x13feu16;
            __t283.idProduct = 0x3600u16;
            __t283.bcdDevice_lo = 0x0100u16;
            __t283.bcdDevice_hi = 0x0100u16;
            __t283.driver_info = US_FL_BULK_IGNORE_TAG as u64;
            __t283
        },
        {
            let mut __t284: usb_device_id = unsafe { core::mem::zeroed() };
            __t284.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t284.idVendor = 0x14cdu16;
            __t284.idProduct = 0x6600u16;
            __t284.bcdDevice_lo = 0x0201u16;
            __t284.bcdDevice_hi = 0x0201u16;
            __t284.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t284
        },
        {
            let mut __t285: usb_device_id = unsafe { core::mem::zeroed() };
            __t285.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t285.idVendor = 0x152du16;
            __t285.idProduct = 0x0567u16;
            __t285.bcdDevice_lo = 0x0114u16;
            __t285.bcdDevice_hi = 0x0117u16;
            __t285.driver_info = US_FL_BROKEN_FUA as u64;
            __t285
        },
        {
            let mut __t286: usb_device_id = unsafe { core::mem::zeroed() };
            __t286.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t286.idVendor = 0x152du16;
            __t286.idProduct = 0x0578u16;
            __t286.bcdDevice_lo = 0x0000u16;
            __t286.bcdDevice_hi = 39321u16;
            __t286.driver_info = US_FL_BROKEN_FUA as u64;
            __t286
        },
        {
            let mut __t287: usb_device_id = unsafe { core::mem::zeroed() };
            __t287.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t287.idVendor = 0x152du16;
            __t287.idProduct = 0x2329u16;
            __t287.bcdDevice_lo = 0x0100u16;
            __t287.bcdDevice_hi = 0x0100u16;
            __t287.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_SANE_SENSE) as u64;
            __t287
        },
        {
            let mut __t288: usb_device_id = unsafe { core::mem::zeroed() };
            __t288.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t288.idVendor = 0x152du16;
            __t288.idProduct = 0x2566u16;
            __t288.bcdDevice_lo = 0x0114u16;
            __t288.bcdDevice_hi = 0x0114u16;
            __t288.driver_info = US_FL_BROKEN_FUA as u64;
            __t288
        },
        {
            let mut __t289: usb_device_id = unsafe { core::mem::zeroed() };
            __t289.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t289.idVendor = 0x152du16;
            __t289.idProduct = 0x2567u16;
            __t289.bcdDevice_lo = 0x0117u16;
            __t289.bcdDevice_hi = 0x0117u16;
            __t289.driver_info = US_FL_BROKEN_FUA as u64;
            __t289
        },
        {
            let mut __t290: usb_device_id = unsafe { core::mem::zeroed() };
            __t290.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t290.idVendor = 0x152du16;
            __t290.idProduct = 38241u16;
            __t290.bcdDevice_lo = 0x0000u16;
            __t290.bcdDevice_hi = 39321u16;
            __t290.driver_info = US_FL_NO_REPORT_OPCODES as u64;
            __t290
        },
        {
            let mut __t291: usb_device_id = unsafe { core::mem::zeroed() };
            __t291.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t291.idVendor = 0x1645u16;
            __t291.idProduct = 0x0007u16;
            __t291.bcdDevice_lo = 0x0100u16;
            __t291.bcdDevice_hi = 0x0133u16;
            __t291.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t291
        },
        {
            let mut __t292: usb_device_id = unsafe { core::mem::zeroed() };
            __t292.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t292.idVendor = 0x1652u16;
            __t292.idProduct = 0x6600u16;
            __t292.bcdDevice_lo = 0x0201u16;
            __t292.bcdDevice_hi = 0x0201u16;
            __t292.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t292
        },
        {
            let mut __t293: usb_device_id = unsafe { core::mem::zeroed() };
            __t293.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t293.idVendor = 0x174cu16;
            __t293.idProduct = 0x55aau16;
            __t293.bcdDevice_lo = 0x0100u16;
            __t293.bcdDevice_hi = 0x0100u16;
            __t293.driver_info = US_FL_NEEDS_CAP16 as u64;
            __t293
        },
        {
            let mut __t294: usb_device_id = unsafe { core::mem::zeroed() };
            __t294.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t294.idVendor = 0x177fu16;
            __t294.idProduct = 0x0400u16;
            __t294.bcdDevice_lo = 0x0000u16;
            __t294.bcdDevice_hi = 0x0000u16;
            __t294.driver_info = (US_FL_BULK_IGNORE_TAG | US_FL_MAX_SECTORS_64) as u64;
            __t294
        },
        {
            let mut __t295: usb_device_id = unsafe { core::mem::zeroed() };
            __t295.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t295.idVendor = 0x1822u16;
            __t295.idProduct = 0x0001u16;
            __t295.bcdDevice_lo = 0x0000u16;
            __t295.bcdDevice_hi = 39321u16;
            __t295.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t295
        },
        {
            let mut __t296: usb_device_id = unsafe { core::mem::zeroed() };
            __t296.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t296.idVendor = 0x1908u16;
            __t296.idProduct = 0x1315u16;
            __t296.bcdDevice_lo = 0x0000u16;
            __t296.bcdDevice_hi = 0x0000u16;
            __t296.driver_info = US_FL_BAD_SENSE as u64;
            __t296
        },
        {
            let mut __t297: usb_device_id = unsafe { core::mem::zeroed() };
            __t297.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t297.idVendor = 0x1908u16;
            __t297.idProduct = 0x1320u16;
            __t297.bcdDevice_lo = 0x0000u16;
            __t297.bcdDevice_hi = 0x0000u16;
            __t297.driver_info = US_FL_BAD_SENSE as u64;
            __t297
        },
        {
            let mut __t298: usb_device_id = unsafe { core::mem::zeroed() };
            __t298.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t298.idVendor = 0x1908u16;
            __t298.idProduct = 0x3335u16;
            __t298.bcdDevice_lo = 0x0200u16;
            __t298.bcdDevice_hi = 0x0200u16;
            __t298.driver_info = US_FL_NO_READ_DISC_INFO as u64;
            __t298
        },
        {
            let mut __t299: usb_device_id = unsafe { core::mem::zeroed() };
            __t299.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t299.idVendor = 0x1949u16;
            __t299.idProduct = 0x0004u16;
            __t299.bcdDevice_lo = 0x0000u16;
            __t299.bcdDevice_hi = 39321u16;
            __t299.driver_info = US_FL_SENSE_AFTER_SYNC as u64;
            __t299
        },
        {
            let mut __t300: usb_device_id = unsafe { core::mem::zeroed() };
            __t300.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t300.idVendor = 0x19d2u16;
            __t300.idProduct = 0x1225u16;
            __t300.bcdDevice_lo = 0x0000u16;
            __t300.bcdDevice_hi = 65535u16;
            __t300.driver_info = US_FL_SINGLE_LUN as u64;
            __t300
        },
        {
            let mut __t301: usb_device_id = unsafe { core::mem::zeroed() };
            __t301.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t301.idVendor = 0x1b1cu16;
            __t301.idProduct = 0x1ab5u16;
            __t301.bcdDevice_lo = 0x0200u16;
            __t301.bcdDevice_hi = 0x0200u16;
            __t301.driver_info = US_FL_INITIAL_READ10 as u64;
            __t301
        },
        {
            let mut __t302: usb_device_id = unsafe { core::mem::zeroed() };
            __t302.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t302.idVendor = 0x1de1u16;
            __t302.idProduct = 49410u16;
            __t302.bcdDevice_lo = 0x0000u16;
            __t302.bcdDevice_hi = 65535u16;
            __t302.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t302
        },
        {
            let mut __t303: usb_device_id = unsafe { core::mem::zeroed() };
            __t303.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t303.idVendor = 0x1e68u16;
            __t303.idProduct = 0x001bu16;
            __t303.bcdDevice_lo = 0x0000u16;
            __t303.bcdDevice_hi = 0x0000u16;
            __t303.driver_info = (US_FL_IGNORE_RESIDUE | US_FL_SANE_SENSE) as u64;
            __t303
        },
        {
            let mut __t304: usb_device_id = unsafe { core::mem::zeroed() };
            __t304.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t304.idVendor = 0x1e74u16;
            __t304.idProduct = 0x4621u16;
            __t304.bcdDevice_lo = 0x0000u16;
            __t304.bcdDevice_hi = 0x0000u16;
            __t304.driver_info = (US_FL_BULK_IGNORE_TAG | US_FL_MAX_SECTORS_64) as u64;
            __t304
        },
        {
            let mut __t305: usb_device_id = unsafe { core::mem::zeroed() };
            __t305.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t305.idVendor = 0x1fc9u16;
            __t305.idProduct = 0x0117u16;
            __t305.bcdDevice_lo = 0x0100u16;
            __t305.bcdDevice_hi = 0x0100u16;
            __t305.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t305
        },
        {
            let mut __t306: usb_device_id = unsafe { core::mem::zeroed() };
            __t306.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t306.idVendor = 0x2027u16;
            __t306.idProduct = 40961u16;
            __t306.bcdDevice_lo = 0x0000u16;
            __t306.bcdDevice_hi = 39321u16;
            __t306.driver_info = US_FL_SCM_MULT_TARG as u64;
            __t306
        },
        {
            let mut __t307: usb_device_id = unsafe { core::mem::zeroed() };
            __t307.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t307.idVendor = 0x2109u16;
            __t307.idProduct = 0x0715u16;
            __t307.bcdDevice_lo = 0x0000u16;
            __t307.bcdDevice_hi = 39321u16;
            __t307.driver_info = US_FL_IGNORE_UAS as u64;
            __t307
        },
        {
            let mut __t308: usb_device_id = unsafe { core::mem::zeroed() };
            __t308.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t308.idVendor = 0x2116u16;
            __t308.idProduct = 0x0320u16;
            __t308.bcdDevice_lo = 0x0001u16;
            __t308.bcdDevice_hi = 0x0001u16;
            __t308.driver_info = US_FL_FIX_CAPACITY as u64;
            __t308
        },
        {
            let mut __t309: usb_device_id = unsafe { core::mem::zeroed() };
            __t309.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t309.idVendor = 0x22b8u16;
            __t309.idProduct = 0x3010u16;
            __t309.bcdDevice_lo = 0x0001u16;
            __t309.bcdDevice_hi = 0x0001u16;
            __t309.driver_info = (US_FL_FIX_CAPACITY | US_FL_IGNORE_RESIDUE) as u64;
            __t309
        },
        {
            let mut __t310: usb_device_id = unsafe { core::mem::zeroed() };
            __t310.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t310.idVendor = 0x22b8u16;
            __t310.idProduct = 0x6426u16;
            __t310.bcdDevice_lo = 0x0101u16;
            __t310.bcdDevice_hi = 0x0101u16;
            __t310.driver_info = (US_FL_FIX_INQUIRY | US_FL_FIX_CAPACITY
                | US_FL_BULK_IGNORE_TAG) as u64;
            __t310
        },
        {
            let mut __t311: usb_device_id = unsafe { core::mem::zeroed() };
            __t311.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t311.idVendor = 0x2735u16;
            __t311.idProduct = 0x100bu16;
            __t311.bcdDevice_lo = 0x0000u16;
            __t311.bcdDevice_hi = 39321u16;
            __t311.driver_info = US_FL_GO_SLOW as u64;
            __t311
        },
        {
            let mut __t312: usb_device_id = unsafe { core::mem::zeroed() };
            __t312.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t312.idVendor = 0x2ca3u16;
            __t312.idProduct = 0x0031u16;
            __t312.bcdDevice_lo = 0x0000u16;
            __t312.bcdDevice_hi = 39321u16;
            __t312.driver_info = US_FL_NO_ATA_1X as u64;
            __t312
        },
        {
            let mut __t313: usb_device_id = unsafe { core::mem::zeroed() };
            __t313.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t313.idVendor = 0x3340u16;
            __t313.idProduct = 65535u16;
            __t313.bcdDevice_lo = 0x0000u16;
            __t313.bcdDevice_hi = 0x0000u16;
            __t313.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t313
        },
        {
            let mut __t314: usb_device_id = unsafe { core::mem::zeroed() };
            __t314.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t314.idVendor = 0x357du16;
            __t314.idProduct = 0x7788u16;
            __t314.bcdDevice_lo = 0x0114u16;
            __t314.bcdDevice_hi = 0x0114u16;
            __t314.driver_info = (US_FL_BROKEN_FUA | US_FL_IGNORE_UAS) as u64;
            __t314
        },
        {
            let mut __t315: usb_device_id = unsafe { core::mem::zeroed() };
            __t315.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t315.idVendor = 0x4102u16;
            __t315.idProduct = 0x1020u16;
            __t315.bcdDevice_lo = 0x0100u16;
            __t315.bcdDevice_hi = 0x0100u16;
            __t315.driver_info = US_FL_IGNORE_RESIDUE as u64;
            __t315
        },
        {
            let mut __t316: usb_device_id = unsafe { core::mem::zeroed() };
            __t316.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t316.idVendor = 0x4102u16;
            __t316.idProduct = 0x1059u16;
            __t316.bcdDevice_lo = 0x0000u16;
            __t316.bcdDevice_hi = 0x0000u16;
            __t316.driver_info = US_FL_MAX_SECTORS_64 as u64;
            __t316
        },
        {
            let mut __t317: usb_device_id = unsafe { core::mem::zeroed() };
            __t317.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t317.idVendor = 0x4146u16;
            __t317.idProduct = 47617u16;
            __t317.bcdDevice_lo = 0x0100u16;
            __t317.bcdDevice_hi = 0x0100u16;
            __t317.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t317
        },
        {
            let mut __t318: usb_device_id = unsafe { core::mem::zeroed() };
            __t318.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t318.idVendor = 0x4971u16;
            __t318.idProduct = 32804u16;
            __t318.bcdDevice_lo = 0x0000u16;
            __t318.bcdDevice_hi = 39321u16;
            __t318.driver_info = US_FL_ALWAYS_SYNC as u64;
            __t318
        },
        {
            let mut __t319: usb_device_id = unsafe { core::mem::zeroed() };
            __t319.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t319.idVendor = 49745u16;
            __t319.idProduct = 0x4003u16;
            __t319.bcdDevice_lo = 0x0100u16;
            __t319.bcdDevice_hi = 0x0100u16;
            __t319.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t319
        },
        {
            let mut __t320: usb_device_id = unsafe { core::mem::zeroed() };
            __t320.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t320.idVendor = 58807u16;
            __t320.idProduct = 0x0811u16;
            __t320.bcdDevice_lo = 0x0100u16;
            __t320.bcdDevice_hi = 0x0100u16;
            __t320.driver_info = US_FL_IGNORE_DEVICE as u64;
            __t320
        },
        {
            let mut __t321: usb_device_id = unsafe { core::mem::zeroed() };
            __t321.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t321.idVendor = 60678u16;
            __t321.idProduct = 0x4500u16;
            __t321.bcdDevice_lo = 0x0001u16;
            __t321.bcdDevice_hi = 0x0001u16;
            __t321.driver_info = US_FL_CAPACITY_HEURISTICS as u64;
            __t321
        },
        {
            let mut __t322: usb_device_id = unsafe { core::mem::zeroed() };
            __t322.match_flags = (0x0001i32 | 0x0002i32 | (0x0004i32 | 0x0008i32))
                as u16;
            __t322.idVendor = 60688u16;
            __t322.idProduct = 0x7636u16;
            __t322.bcdDevice_lo = 0x0001u16;
            __t322.bcdDevice_hi = 0x0001u16;
            __t322.driver_info = US_FL_NOT_LOCKABLE as u64;
            __t322
        },
        {
            let mut __t323: usb_device_id = unsafe { core::mem::zeroed() };
            __t323.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t323.bInterfaceClass = 8u8;
            __t323.bInterfaceSubClass = 0x01u8;
            __t323.bInterfaceProtocol = 0x01u8;
            __t323
        },
        {
            let mut __t324: usb_device_id = unsafe { core::mem::zeroed() };
            __t324.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t324.bInterfaceClass = 8u8;
            __t324.bInterfaceSubClass = 0x02u8;
            __t324.bInterfaceProtocol = 0x01u8;
            __t324
        },
        {
            let mut __t325: usb_device_id = unsafe { core::mem::zeroed() };
            __t325.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t325.bInterfaceClass = 8u8;
            __t325.bInterfaceSubClass = 0x03u8;
            __t325.bInterfaceProtocol = 0x01u8;
            __t325
        },
        {
            let mut __t326: usb_device_id = unsafe { core::mem::zeroed() };
            __t326.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t326.bInterfaceClass = 8u8;
            __t326.bInterfaceSubClass = 0x04u8;
            __t326.bInterfaceProtocol = 0x01u8;
            __t326
        },
        {
            let mut __t327: usb_device_id = unsafe { core::mem::zeroed() };
            __t327.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t327.bInterfaceClass = 8u8;
            __t327.bInterfaceSubClass = 0x05u8;
            __t327.bInterfaceProtocol = 0x01u8;
            __t327
        },
        {
            let mut __t328: usb_device_id = unsafe { core::mem::zeroed() };
            __t328.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t328.bInterfaceClass = 8u8;
            __t328.bInterfaceSubClass = 0x06u8;
            __t328.bInterfaceProtocol = 0x01u8;
            __t328
        },
        {
            let mut __t329: usb_device_id = unsafe { core::mem::zeroed() };
            __t329.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t329.bInterfaceClass = 8u8;
            __t329.bInterfaceSubClass = 0x01u8;
            __t329.bInterfaceProtocol = 0x00u8;
            __t329
        },
        {
            let mut __t330: usb_device_id = unsafe { core::mem::zeroed() };
            __t330.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t330.bInterfaceClass = 8u8;
            __t330.bInterfaceSubClass = 0x02u8;
            __t330.bInterfaceProtocol = 0x00u8;
            __t330
        },
        {
            let mut __t331: usb_device_id = unsafe { core::mem::zeroed() };
            __t331.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t331.bInterfaceClass = 8u8;
            __t331.bInterfaceSubClass = 0x03u8;
            __t331.bInterfaceProtocol = 0x00u8;
            __t331
        },
        {
            let mut __t332: usb_device_id = unsafe { core::mem::zeroed() };
            __t332.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t332.bInterfaceClass = 8u8;
            __t332.bInterfaceSubClass = 0x04u8;
            __t332.bInterfaceProtocol = 0x00u8;
            __t332
        },
        {
            let mut __t333: usb_device_id = unsafe { core::mem::zeroed() };
            __t333.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t333.bInterfaceClass = 8u8;
            __t333.bInterfaceSubClass = 0x05u8;
            __t333.bInterfaceProtocol = 0x00u8;
            __t333
        },
        {
            let mut __t334: usb_device_id = unsafe { core::mem::zeroed() };
            __t334.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t334.bInterfaceClass = 8u8;
            __t334.bInterfaceSubClass = 0x06u8;
            __t334.bInterfaceProtocol = 0x00u8;
            __t334
        },
        {
            let mut __t335: usb_device_id = unsafe { core::mem::zeroed() };
            __t335.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t335.bInterfaceClass = 8u8;
            __t335.bInterfaceSubClass = 0x01u8;
            __t335.bInterfaceProtocol = 0x50u8;
            __t335
        },
        {
            let mut __t336: usb_device_id = unsafe { core::mem::zeroed() };
            __t336.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t336.bInterfaceClass = 8u8;
            __t336.bInterfaceSubClass = 0x02u8;
            __t336.bInterfaceProtocol = 0x50u8;
            __t336
        },
        {
            let mut __t337: usb_device_id = unsafe { core::mem::zeroed() };
            __t337.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t337.bInterfaceClass = 8u8;
            __t337.bInterfaceSubClass = 0x03u8;
            __t337.bInterfaceProtocol = 0x50u8;
            __t337
        },
        {
            let mut __t338: usb_device_id = unsafe { core::mem::zeroed() };
            __t338.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t338.bInterfaceClass = 8u8;
            __t338.bInterfaceSubClass = 0x04u8;
            __t338.bInterfaceProtocol = 0x50u8;
            __t338
        },
        {
            let mut __t339: usb_device_id = unsafe { core::mem::zeroed() };
            __t339.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t339.bInterfaceClass = 8u8;
            __t339.bInterfaceSubClass = 0x05u8;
            __t339.bInterfaceProtocol = 0x50u8;
            __t339
        },
        {
            let mut __t340: usb_device_id = unsafe { core::mem::zeroed() };
            __t340.match_flags = (0x0080i32 | 0x0100i32 | 0x0200i32) as u16;
            __t340.bInterfaceClass = 8u8;
            __t340.bInterfaceSubClass = 0x06u8;
            __t340.bInterfaceProtocol = 0x50u8;
            __t340
        },
        {
            let mut __t341: usb_device_id = unsafe { core::mem::zeroed() };
            __t341
        },
    ],
);

/// The table of devices to ignore
#[repr(C)]
#[derive(Clone, Copy)]
struct ignore_entry {
    vid: u16,
    pid: u16,
    bcdmin: u16,
    bcdmax: u16,
}

/// Terminating entry
static ignore_ids: [ignore_entry; 1] = [
    {
        let mut __t0: ignore_entry = unsafe { core::mem::zeroed() };
        __t0
    },
];

/// Return an error if a device is in the ignore_ids list
#[unsafe(no_mangle)]
extern "C" fn usb_usual_ignore_device(intf: *mut usb_interface) -> i32 {
    let mut udev: *mut usb_device = core::ptr::null_mut();
    let mut vid: u32 = 0;
    let mut pid: u32 = 0;
    let mut bcd: u32 = 0;
    let mut p: *const ignore_entry = core::ptr::null();
    udev = interface_to_usbdev!(intf);
    vid = unsafe { ((*udev).descriptor.idVendor as u16) as u32 };
    pid = unsafe { ((*udev).descriptor.idProduct as u16) as u32 };
    bcd = unsafe { ((*udev).descriptor.bcdDevice as u16) as u32 };
    p = core::ptr::addr_of!(ignore_ids) as *const ignore_entry;
    while (unsafe { (*p).vid }) != 0 {
        if (unsafe { (*p).vid as u32 }) == vid && (unsafe { (*p).pid as u32 }) == pid
            && (unsafe { (*p).bcdmin as u32 }) <= bcd
            && (unsafe { (*p).bcdmax as u32 }) >= bcd {
            return ENXIO.wrapping_neg();
        }
        p = p.wrapping_offset(1 as isize);
    }
    0
}
