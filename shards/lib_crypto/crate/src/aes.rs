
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
//! gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-alias-function-attribute
//! SPDX-License-Identifier: GPL-2.0
//!
//! Copyright (C) 2017-2019 Linaro Ltd <ard.biesheuvel@linaro.org>
//! Copyright 2026 Google LLC
//! small_const_nbits(n) is true precisely when it is known at compile-time
//! that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
//! various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
//! of size 0 are very rare, and a compile-time-known-size 0 is most likely
//! a sign of error. They will be handled correctly by the bit/bitmap APIs,
//! but using the out-of-line functions, so that the inline implementations
//! can unconditionally dereference the pointer(s).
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
//! Internal kernel timer frequency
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
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
//! Operation not permitted
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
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
//! 4th level page in 5-level paging case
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
//! restart by calling sys_restart_syscall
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
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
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
//! SCHED_ISO: reserved but not implemented yet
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
//! no-op
//! Algorithm masks and types.
//! When an algorithm uses another algorithm (e.g., if it's an instance of a
//! template), these are the flags that should always be set on the "outer"
//! algorithm if any "inner" algorithm has them set.
//! struct skcipher_alg_common - common properties of skcipher_alg
//! @min_keysize: Minimum key size supported by the transformation. This is the
//! 		 smallest key length supported by this transformation algorithm.
//! 		 This must be set to one of the pre-defined values as this is
//! 		 not hardware specific. Possible values for this field can be
//! 		 found via git grep "_MIN_KEY_SIZE" include/crypto/
//! @max_keysize: Maximum key size supported by the transformation. This is the
//! 		 largest key length supported by this transformation algorithm.
//! 		 This must be set to one of the pre-defined values as this is
//! 		 not hardware specific. Possible values for this field can be
//! 		 found via git grep "_MAX_KEY_SIZE" include/crypto/
//! @ivsize: IV size applicable for transformation. The consumer must provide an
//! 	    IV of exactly that size to perform the encrypt or decrypt operation.
//! @chunksize: Equal to the block size except for stream ciphers such as
//! 	       CTR where it is set to the underlying block size.
//! @statesize: Size of the internal state for the algorithm.
//! @base: Definition of a generic crypto algorithm.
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
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! Generic info of form tag = "info"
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
// gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-aligned-function-attribute
// gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Type-Attributes.html#index-aligned-type-attribute
// gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-aligned-variable-attribute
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
// Format: <modname>__<counter>_<line>_<fn>
// Format: __<prefix>__<iid><id>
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
// No such file or directory
// Argument list too long
// Try again
// Out of memory
// Bad address
// Device or resource busy
// Text file busy
// Operation not supported on transport endpoint
// Operation now in progress
// Operation Canceled
// IS_ERR_VALUE - Detect an error pointer.
// @x: The pointer to check.
//
// Like IS_ERR(), but does not generate a compiler warning if result is unused.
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "sse"
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "popcnt" POPCNT instruction
// "aes" AES instructions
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
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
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
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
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
// signal notifications exist
// rescheduling necessary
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
// disable sas during sighandling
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
// kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
// kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
// and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
// SLUB directly allocates requests fitting in to an order-1 page
// (PAGE_SIZE*2).  Larger requests are passed to the page allocator.
// Maximum size for which we actually use a slab cache
// Define gfp bits that should not be set for KMALLOC_NORMAL.
// Set if the algorithm supports virtual addresses.
// Miscellaneous stuff.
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
// per-IO, return -EAGAIN if operation would block
// per-IO O_APPEND
// per-IO negation of O_APPEND
// Atomic Write
// buffered IO that drops the cache after reading or writing data
// mask of flags supported by the kernel
// Set the IDR flag and the IDR_FREE tag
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
const AES_BLOCK_SIZE: i32 = 16i32;

/// Maximum AES-GCM associated data length in bytes
macro_rules! AES_GCM_MAX_AD_LEN {
    () => {
        (1u64 << 61i32).wrapping_sub(1)
    };
}

/// Maximum AES-GCM en/decrypted data length in bytes
macro_rules! AES_GCM_MAX_DATA_LEN {
    () => {
        (1u64 << 36i32).wrapping_sub(32)
    };
}

const AES_KEYSIZE_128: i32 = 16i32;

const AES_KEYSIZE_192: i32 = 24i32;

const AES_KEYSIZE_256: i32 = 32i32;

const BITS_PER_LONG: i32 = 64i32;

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

const EBADMSG: i32 = 74i32;

const EINVAL: i32 = 22i32;

const EOVERFLOW: i32 = 75i32;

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

/// MXCSR will be initialized
macro_rules! KFPU_MXCSR {
    () => {
        _BITUL!(1i32)
    };
}

const L1_CACHE_BYTES: i32 = 1i32 << 6i32;

macro_rules! REQUIRED_MASK_BIT_SET {
    ($x:expr) => {
        (if ($x) >> 5i32 == 0 {
            0x0700a169
        } else if ($x) >> 5i32 == 1 {
            0x20000000
        } else if ($x) >> 5i32 == 3 {
            0x02308000
        } else {
            0
        }) & 1u32 << (($x) & 31)
    };
}

const U32_MAX: u32 = !0u32 as u32;

const U64_MAX: u64 = !0u64 as u64;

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

/// __get_unaligned_t - read an unaligned value from memory.
/// @type:	the type to load from the pointer.
/// @ptr:	the pointer to load from.
///
/// Use memcpy to affect an unaligned type sized load avoiding undefined behavior
/// from approaches like type punning that require -fno-strict-aliasing in order
/// to be correct. As type may be const, use __unqual_scalar_typeof to map to a
/// non-const type - you can't memcpy into a const type. The
/// __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
/// expression rather than type, a pointer is used to avoid warnings about mixing
/// the use of 0 and NULL. The void* cast silences ubsan warnings.
macro_rules! __get_unaligned_t {
    ($ptr:expr) => {
        {
            let mut __v: u64;
            let __get_unaligned_ctrl_type: Option<&u64> = None;
            let mut __get_unaligned_val: u64 = 0u64;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<u64>() as u64) as usize,
                )
            };
            __v = __get_unaligned_val;
            __v
        }
    };
}

/// __get_unaligned_t - read an unaligned value from memory.
/// @type:	the type to load from the pointer.
/// @ptr:	the pointer to load from.
///
/// Use memcpy to affect an unaligned type sized load avoiding undefined behavior
/// from approaches like type punning that require -fno-strict-aliasing in order
/// to be correct. As type may be const, use __unqual_scalar_typeof to map to a
/// non-const type - you can't memcpy into a const type. The
/// __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
/// expression rather than type, a pointer is used to avoid warnings about mixing
/// the use of 0 and NULL. The void* cast silences ubsan warnings.
macro_rules! __get_unaligned_t__3 {
    ($type:ty, $ptr:expr) => {
        {
            let mut __v: $type;
            let __get_unaligned_ctrl_type: Option<&u32> = None;
            let mut __get_unaligned_val: $type = 0u32;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (($ptr) as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<$type>() as u64) as usize,
                )
            };
            __v = __get_unaligned_val;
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

/// __put_unaligned_t - write an unaligned value to memory.
/// @type:	the type of the value to store.
/// @val:	the value to store.
/// @ptr:	the pointer to store to.
///
/// Use memcpy to affect an unaligned type sized store avoiding undefined
/// behavior from approaches like type punning that require -fno-strict-aliasing
/// in order to be correct. The void* cast silences ubsan warnings.
macro_rules! __put_unaligned_t__2 {
    ($val:expr, $ptr:expr) => {
        let mut __put_unaligned_val: u64 = $val;
        unsafe {
            core::ptr::copy_nonoverlapping(
                core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                (($ptr) as *mut ()) as *mut u8,
                (core::mem::size_of::<u64>() as u64) as usize,
            )
        };
    };
}

/// __put_unaligned_t - write an unaligned value to memory.
/// @type:	the type of the value to store.
/// @val:	the value to store.
/// @ptr:	the pointer to store to.
///
/// Use memcpy to affect an unaligned type sized store avoiding undefined
/// behavior from approaches like type punning that require -fno-strict-aliasing
/// in order to be correct. The void* cast silences ubsan warnings.
macro_rules! __put_unaligned_t {
    ($type:ty, $val:expr, $ptr:expr) => {
        let mut __put_unaligned_val: $type = $val;
        unsafe {
            core::ptr::copy_nonoverlapping(
                core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                ($ptr) as *mut u8,
                (core::mem::size_of::<$type>() as u64) as usize,
            )
        };
    };
}

/// This looks more complex than it should be. But we need to
/// get the type for the ~ right in round_down (it needs to be
/// as wide as the result!), and we want to evaluate the macro
/// arguments just once each.
macro_rules! __round_mask {
    ($y:expr) => {
        $y.wrapping_sub(1) as u64
    };
}

macro_rules! __swab16 {
    ($x:expr) => {
        unsafe { __slate_intrinsic_1a0c079c71348b00(($x) as u16) as u16 }
    };
}

macro_rules! __swab32 {
    ($x:expr) => {
        unsafe { __slate_intrinsic_e94e9cf815168b51(($x) as u32) as u32 }
    };
}

macro_rules! __swab64 {
    ($x:expr) => {
        unsafe { __slate_intrinsic_5c27152fac4a123f(($x) as u64) as u64 }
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

macro_rules! boot_cpu_has {
    ($bit:expr) => {
        cpu_has!(core::ptr::addr_of_mut!(boot_cpu_data), $bit)
    };
}

macro_rules! cpu_has {
    ($c:expr, $bit:expr) => {
        {
            let __v: i32 = if 1i32 != 0i32 && REQUIRED_MASK_BIT_SET!($bit) != 0 {
                1i32
            } else {
                test_cpu_cap!($c, $bit) as i32
            };
            __v
        }
    };
}

macro_rules! get_unaligned {
    ($ptr:expr) => {
        __get_unaligned_t!($ptr)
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

macro_rules! put_unaligned {
    ($val:expr, $ptr:expr) => {
        __put_unaligned_t__2!($val, $ptr);
    };
}

/// round_down - round down to next specified power of 2
/// @x: the value to round
/// @y: multiple to round down to (must be a power of 2)
///
/// Rounds @x down to next multiple of @y (which must be a power of 2).
/// To perform arbitrary rounding down, use rounddown() below.
macro_rules! round_down {
    ($x:expr, $y:expr) => {
        ($x) & !__round_mask!($y)
    };
}

/// static_assert - check integer constant expression at build time
/// @expr: expression to be checked
///
/// static_assert() is a wrapper for the C11 _Static_assert, with a
/// little macro magic to make the message optional (defaulting to the
/// stringification of the tested expression).
///
/// Contrary to BUILD_BUG_ON(), static_assert() can be used at global
/// scope, but requires the expression to be an integer constant
/// expression (i.e., it is not enough that __builtin_constant_p() is
/// true for expr).
///
/// Also note that BUILD_BUG_ON() fails the build if the condition is
/// true, while static_assert() fails the build if the expression is
/// false.
macro_rules! static_assert {
    () => {};
}

macro_rules! static_branch_enable {
    ($x:expr) => {
        unsafe { static_key_enable(core::ptr::addr_of_mut!((*$x).key)) };
    };
}

macro_rules! test_cpu_cap {
    ($c:expr, $bit:expr) => {
        arch_test_bit(
            ($bit) as u64,
            unsafe {
                ((*$c).__slate_anon_9.x86_capability.as_mut_ptr() as *mut u64)
                    as *const u64
            },
        )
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
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut boot_cpu_data: cpuinfo_x86;
    fn panic(arg0: *const u8, ...);
    fn __bad_size_call_parameter();
    fn static_key_enable(arg0: *mut static_key);
    fn ____wrong_branch_error() -> bool;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn __compiletime_assert_57();
    fn ghash_preparekey(arg0: *mut ghash_key, arg1: *const u8);
    fn ghash_update(arg0: *mut ghash_ctx, arg1: *const u8, arg2: u64);
    fn ghash_final(arg0: *mut ghash_ctx, arg1: *mut u8);
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn __crypto_xor(arg0: *mut u8, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn __crypto_memneq(arg0: *const (), arg1: *const (), arg2: u64) -> u64;
    fn kernel_fpu_begin_mask(arg0: u32);
    fn kernel_fpu_end();
    fn irq_fpu_usable() -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_368();
    fn __compiletime_assert_393();
    fn aes128_expandkey_aesni(arg0: *mut u32, arg1: *mut u32, arg2: *const u8);
    fn aes256_expandkey_aesni(arg0: *mut u32, arg1: *mut u32, arg2: *const u8);
    fn aes_encrypt_aesni(arg0: *const u32, arg1: i32, arg2: *mut u8, arg3: *const u8);
    fn aes_decrypt_aesni(arg0: *const u32, arg1: i32, arg2: *mut u8, arg3: *const u8);
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __compiletime_assert_454();
    fn __compiletime_assert_459();
    fn __compiletime_assert_489();
    fn __compiletime_assert_510();
    fn __compiletime_assert_516();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.bswap.i16"]
    fn __slate_intrinsic_1a0c079c71348b00(arg0: u16) -> u16;
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.bswap.i64"]
    fn __slate_intrinsic_5c27152fac4a123f(arg0: u64) -> u64;
    #[link_name = "llvm.bswap.i32"]
    fn __slate_intrinsic_e94e9cf815168b51(arg0: u32) -> u32;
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
fn be32_add_cpu(var: *mut u32, val: u32) {
    unsafe {
        *var = __swab32!(__swab32!(*var as u32).wrapping_add(val)) as u32;
    }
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
struct lockdep_map {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
}

#[inline(always)]
fn arch_static_branch_jump__const5(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1:jmp {2}\n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0} + {1} - . \n\t.popsection \n\t",
            sym have_aes,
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
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits98U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits99U0,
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
fn rol32(word: u32, shift: u32) -> u32 {
    word << (shift & 31) | word >> (shift.wrapping_neg() & 31)
}

fn ror32(word: u32, shift: u32) -> u32 {
    word >> (shift & 31) | word << (shift.wrapping_neg() & 31)
}

fn memzero_explicit(s: *mut (), count: u64) {
    unsafe { memset(s, 0i32, count) };
    unsafe {
        core::arch::asm!("\n# {0:r}", in(reg) s, options(nostack, att_syntax));
    }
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

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct leaf_0x0_0 {
    __slate_bits_0: __slate_bits::__SlateBits120U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct leaf_0x1_0 {
    __slate_bits_0: __slate_bits::__SlateBits121U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct leaf_parse_info {
    nr_entries: u32,
}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct cpuid_leaves {
    leaf_0x0_0: [leaf_0x0_0; 1],
    leaf_0x0_0_info: leaf_parse_info,
    leaf_0x1_0: [leaf_0x1_0; 1],
    leaf_0x1_0_info: leaf_parse_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpuid_table {
    leaves: cpuid_leaves,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpuinfo_topology {
    apicid: u32,
    initial_apicid: u32,
    pkg_id: u32,
    die_id: u32,
    cu_id: u32,
    core_id: u32,
    logical_pkg_id: u32,
    logical_die_id: u32,
    logical_core_id: u32,
    amd_node_id: u32,
    llc_id: u32,
    l2c_id: u32,
    __slate_anon_12: __SlateRecord_processor_h_111,
    cpu_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpuinfo_x86 {
    __slate_anon_0: __SlateRecord_processor_h_136,
    x86_stepping: u8,
    __slate_anon_2: __SlateRecord_processor_h_154,
    x86_tlbsize: i32,
    vmx_capability: [u32; 5],
    x86_virt_bits: u8,
    x86_phys_bits: u8,
    extended_cpuid_level: u32,
    cpuid_level: i32,
    __slate_anon_9: __SlateRecord_processor_h_177,
    x86_vendor_id: [u8; 16],
    x86_model_id: [u8; 64],
    topo: cpuinfo_topology,
    cpuid: cpuid_table,
    x86_cache_size: u32,
    x86_cache_alignment: i32,
    x86_cache_max_rmid: i32,
    x86_cache_occ_scale: i32,
    x86_cache_mbm_width_offset: i32,
    x86_power: i32,
    loops_per_jiffy: u64,
    ppin: u64,
    x86_clflush_size: u16,
    booted_cores: u16,
    cpu_index: u16,
    smt_active: bool,
    microcode: u32,
    x86_cache_bits: u8,
    __slate_bits_0: __slate_bits::__SlateBits119U0,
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
    __slate_bits_0: __slate_bits::__SlateBits109U0,
    pkru: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_111 {
    hw_cpu_type: u32,
    __slate_anon_1: __SlateRecord_processor_h_113,
    __slate_anon_2: __SlateRecord_processor_h_119,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_113 {
    __slate_bits_0: __slate_bits::__SlateBits128U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_119 {
    __slate_bits_0: __slate_bits::__SlateBits129U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_136 {
    __slate_anon_0: __SlateRecord_processor_h_142,
    x86_vfm: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_142 {
    x86_model: u8,
    x86: u8,
    x86_vendor: u8,
    x86_reserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_154 {
    intel_platform_id: u8,
    amd_unused: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_processor_h_177 {
    x86_capability: [u32; 24],
    x86_capability_alignment: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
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
struct pollfd {}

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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct refcount_struct {
    refs: __SlateRecord_types_h_188,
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
struct mutex_waiter {}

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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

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
struct sigpending {
    list: list_head,
    signal: __SlateRecord_signal_h_23,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_event {
    __slate_anon_0: __SlateRecord_rseq_types_h_38,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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
struct rseq_data {
    usrptr: *mut rseq,
    len: u32,
    sig: u32,
    event: rseq_event,
    ids: rseq_ids,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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
struct load_weight {
    weight: u64,
    inv_weight: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_file {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
    __slate_bits_0: __slate_bits::__SlateBits282U0,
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
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
}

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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct delayed_work {
    work: work_struct,
    timer: timer_list,
    wq: *mut workqueue_struct,
    cpu: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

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
struct vm_struct {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobes_state {
    xol_area: *mut xol_area,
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
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits396U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
union aes_enckey_arch {
    rndkeys: [u32; 60],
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
union aes_invkey_arch {
    inv_rndkeys: [u32; 60],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_enckey {
    len: u32,
    nrounds: u32,
    padding: [u32; 2],
    k: aes_enckey_arch,
}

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
struct aes_key {
    __slate_anon_0: aes_enckey,
    inv_k: aes_invkey_arch,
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
struct crypto_aes_ctx {
    key_enc: [u32; 60],
    key_dec: [u32; 60],
    key_length: u32,
}

fn aes_check_keylen(keylen: u64) -> i32 {
    match keylen {
        16 | 24 | 32 => {}
        _ => {
            return EINVAL.wrapping_neg();
        }
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_aes_h_363 {
    enc_key: *const aes_enckey,
    full_key: *const aes_key,
}

static aes_sbox: __SlateAlign64<[u8; 256]> = __SlateAlign64(
    [
        0x63u8, 0x7cu8, 0x77u8, 0x7bu8, 242u8, 0x6bu8, 0x6fu8, 197u8, 0x30u8, 0x01u8,
        0x67u8, 0x2bu8, 254u8, 215u8, 171u8, 0x76u8, 202u8, 130u8, 201u8, 0x7du8, 250u8,
        0x59u8, 0x47u8, 240u8, 173u8, 212u8, 162u8, 175u8, 156u8, 164u8, 0x72u8, 192u8,
        183u8, 253u8, 147u8, 0x26u8, 0x36u8, 0x3fu8, 247u8, 204u8, 0x34u8, 165u8, 229u8,
        241u8, 0x71u8, 216u8, 0x31u8, 0x15u8, 0x04u8, 199u8, 0x23u8, 195u8, 0x18u8,
        150u8, 0x05u8, 154u8, 0x07u8, 0x12u8, 128u8, 226u8, 235u8, 0x27u8, 178u8, 0x75u8,
        0x09u8, 131u8, 0x2cu8, 0x1au8, 0x1bu8, 0x6eu8, 0x5au8, 160u8, 0x52u8, 0x3bu8,
        214u8, 179u8, 0x29u8, 227u8, 0x2fu8, 132u8, 0x53u8, 209u8, 0x00u8, 237u8, 0x20u8,
        252u8, 177u8, 0x5bu8, 0x6au8, 203u8, 190u8, 0x39u8, 0x4au8, 0x4cu8, 0x58u8,
        207u8, 208u8, 239u8, 170u8, 251u8, 0x43u8, 0x4du8, 0x33u8, 133u8, 0x45u8, 249u8,
        0x02u8, 0x7fu8, 0x50u8, 0x3cu8, 159u8, 168u8, 0x51u8, 163u8, 0x40u8, 143u8,
        146u8, 157u8, 0x38u8, 245u8, 188u8, 182u8, 218u8, 0x21u8, 0x10u8, 255u8, 243u8,
        210u8, 205u8, 0x0cu8, 0x13u8, 236u8, 0x5fu8, 151u8, 0x44u8, 0x17u8, 196u8, 167u8,
        0x7eu8, 0x3du8, 0x64u8, 0x5du8, 0x19u8, 0x73u8, 0x60u8, 129u8, 0x4fu8, 220u8,
        0x22u8, 0x2au8, 144u8, 136u8, 0x46u8, 238u8, 184u8, 0x14u8, 222u8, 0x5eu8,
        0x0bu8, 219u8, 224u8, 0x32u8, 0x3au8, 0x0au8, 0x49u8, 0x06u8, 0x24u8, 0x5cu8,
        194u8, 211u8, 172u8, 0x62u8, 145u8, 149u8, 228u8, 0x79u8, 231u8, 200u8, 0x37u8,
        0x6du8, 141u8, 213u8, 0x4eu8, 169u8, 0x6cu8, 0x56u8, 244u8, 234u8, 0x65u8,
        0x7au8, 174u8, 0x08u8, 186u8, 0x78u8, 0x25u8, 0x2eu8, 0x1cu8, 166u8, 180u8,
        198u8, 232u8, 221u8, 0x74u8, 0x1fu8, 0x4bu8, 189u8, 139u8, 138u8, 0x70u8, 0x3eu8,
        181u8, 0x66u8, 0x48u8, 0x03u8, 246u8, 0x0eu8, 0x61u8, 0x35u8, 0x57u8, 185u8,
        134u8, 193u8, 0x1du8, 158u8, 225u8, 248u8, 152u8, 0x11u8, 0x69u8, 217u8, 142u8,
        148u8, 155u8, 0x1eu8, 135u8, 233u8, 206u8, 0x55u8, 0x28u8, 223u8, 140u8, 161u8,
        137u8, 0x0du8, 191u8, 230u8, 0x42u8, 0x68u8, 0x41u8, 153u8, 0x2du8, 0x0fu8,
        176u8, 0x54u8, 187u8, 0x16u8,
    ],
);

static aes_inv_sbox: __SlateAlign64<[u8; 256]> = __SlateAlign64(
    [
        0x52u8, 0x09u8, 0x6au8, 213u8, 0x30u8, 0x36u8, 165u8, 0x38u8, 191u8, 0x40u8,
        163u8, 158u8, 129u8, 243u8, 215u8, 251u8, 0x7cu8, 227u8, 0x39u8, 130u8, 155u8,
        0x2fu8, 255u8, 135u8, 0x34u8, 142u8, 0x43u8, 0x44u8, 196u8, 222u8, 233u8, 203u8,
        0x54u8, 0x7bu8, 148u8, 0x32u8, 166u8, 194u8, 0x23u8, 0x3du8, 238u8, 0x4cu8,
        149u8, 0x0bu8, 0x42u8, 250u8, 195u8, 0x4eu8, 0x08u8, 0x2eu8, 161u8, 0x66u8,
        0x28u8, 217u8, 0x24u8, 178u8, 0x76u8, 0x5bu8, 162u8, 0x49u8, 0x6du8, 139u8,
        209u8, 0x25u8, 0x72u8, 248u8, 246u8, 0x64u8, 134u8, 0x68u8, 152u8, 0x16u8, 212u8,
        164u8, 0x5cu8, 204u8, 0x5du8, 0x65u8, 182u8, 146u8, 0x6cu8, 0x70u8, 0x48u8,
        0x50u8, 253u8, 237u8, 185u8, 218u8, 0x5eu8, 0x15u8, 0x46u8, 0x57u8, 167u8, 141u8,
        157u8, 132u8, 144u8, 216u8, 171u8, 0x00u8, 140u8, 188u8, 211u8, 0x0au8, 247u8,
        228u8, 0x58u8, 0x05u8, 184u8, 179u8, 0x45u8, 0x06u8, 208u8, 0x2cu8, 0x1eu8,
        143u8, 202u8, 0x3fu8, 0x0fu8, 0x02u8, 193u8, 175u8, 189u8, 0x03u8, 0x01u8,
        0x13u8, 138u8, 0x6bu8, 0x3au8, 145u8, 0x11u8, 0x41u8, 0x4fu8, 0x67u8, 220u8,
        234u8, 151u8, 242u8, 207u8, 206u8, 240u8, 180u8, 230u8, 0x73u8, 150u8, 172u8,
        0x74u8, 0x22u8, 231u8, 173u8, 0x35u8, 133u8, 226u8, 249u8, 0x37u8, 232u8, 0x1cu8,
        0x75u8, 223u8, 0x6eu8, 0x47u8, 241u8, 0x1au8, 0x71u8, 0x1du8, 0x29u8, 197u8,
        137u8, 0x6fu8, 183u8, 0x62u8, 0x0eu8, 170u8, 0x18u8, 190u8, 0x1bu8, 252u8,
        0x56u8, 0x3eu8, 0x4bu8, 198u8, 210u8, 0x79u8, 0x20u8, 154u8, 219u8, 192u8, 254u8,
        0x78u8, 205u8, 0x5au8, 244u8, 0x1fu8, 221u8, 168u8, 0x33u8, 136u8, 0x07u8, 199u8,
        0x31u8, 177u8, 0x12u8, 0x10u8, 0x59u8, 0x27u8, 128u8, 236u8, 0x5fu8, 0x60u8,
        0x51u8, 0x7fu8, 169u8, 0x19u8, 181u8, 0x4au8, 0x0du8, 0x2du8, 229u8, 0x7au8,
        159u8, 147u8, 201u8, 156u8, 239u8, 160u8, 224u8, 0x3bu8, 0x4du8, 174u8, 0x2au8,
        245u8, 176u8, 200u8, 235u8, 187u8, 0x3cu8, 131u8, 0x53u8, 153u8, 0x61u8, 0x17u8,
        0x2bu8, 0x04u8, 0x7eu8, 186u8, 0x77u8, 214u8, 0x26u8, 225u8, 0x69u8, 0x14u8,
        0x63u8, 0x55u8, 0x21u8, 0x0cu8, 0x7du8,
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_cmac_key {
    aes: aes_enckey,
    k_final: [__SlateRecord_aes_cbc_macs_h_22; 2],
}

fn aes_cmac_zeroize_key(key: *mut aes_cmac_key) {
    memzero_explicit(key as *mut (), core::mem::size_of::<aes_cmac_key>() as u64);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_cmac_ctx {
    key: *const aes_cmac_key,
    partial_len: u64,
    h: [u8; 16],
}

impl aes_cmac_ctx {
    const ZERO: Self = Self {
        key: core::ptr::null(),
        partial_len: 0u64,
        h: [0u8; 16],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_aes_cbc_macs_h_22 {
    b: [u8; 16],
    w: [u64; 2],
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cmac_preparekey")]
extern "C" fn aes_cmac_preparekey(
    key: *mut aes_cmac_key,
    in_key: *const u8,
    key_len: u64,
) -> i32 {
    let mut hi: u64 = 0;
    let mut lo: u64 = 0;
    let mut mask: u64 = 0;
    let mut err: i32 = 0;
    // Prepare the AES key.
    err = aes_prepareenckey(
        unsafe { core::ptr::addr_of_mut!((*key).aes) },
        in_key,
        key_len,
    );
    if err != 0 {
        return err;
    }
    // Prepare the subkeys K1 and K2 by encrypting the all-zeroes block,
    // then multiplying by 'x' and 'x^2' (respectively) in GF(2^128).
    // Reference: NIST SP 800-38B, Section 6.1 "Subkey Generation".
    unsafe {
        memset(
            (*(*key).k_final.as_mut_ptr().wrapping_offset(0 as isize)).b.as_mut_ptr()
                as *mut (),
            0i32,
            AES_BLOCK_SIZE as u64,
        )
    };
    unsafe {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: core::ptr::addr_of_mut!((*key).aes) as *const aes_enckey,
            },
            (*(*key).k_final.as_mut_ptr().wrapping_offset(0 as isize)).b.as_mut_ptr(),
            (*(*key).k_final.as_mut_ptr().wrapping_offset(0 as isize)).b.as_mut_ptr()
                as *const u8,
        )
    };
    hi = unsafe {
        __swab64!(
            *(*(*key).k_final.as_mut_ptr().wrapping_offset(0 as isize)).w
                .as_mut_ptr()
                .wrapping_offset(0 as isize) as u64
        )
    };
    lo = unsafe {
        __swab64!(
            *(*(*key).k_final.as_mut_ptr().wrapping_offset(0 as isize)).w
                .as_mut_ptr()
                .wrapping_offset(1 as isize) as u64
        )
    };
    for i in 0i32..2i32 {
        mask = ((hi as i64) >> 63i32 & 0x87) as u64;
        hi = hi << 1i32 ^ lo >> 63i32;
        lo = lo << 1i32 ^ mask;
        unsafe {
            *(*(*key).k_final.as_mut_ptr().wrapping_offset(i as isize)).w
                .as_mut_ptr()
                .wrapping_offset(0 as isize) = __swab64!(hi) as u64;
            *(*(*key).k_final.as_mut_ptr().wrapping_offset(i as isize)).w
                .as_mut_ptr()
                .wrapping_offset(1 as isize) = __swab64!(lo) as u64;
        }
    }
    0
}

fn aes_cmac_init(ctx: &mut aes_cmac_ctx, key: *const aes_cmac_key) {
    let mut __slate_compound_0: aes_cmac_ctx = unsafe { core::mem::zeroed() };
    *ctx = unsafe {
        *{
            __slate_compound_0 = aes_cmac_ctx {
                key: key,
                ..aes_cmac_ctx::ZERO
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        }
    };
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cmac_update")]
extern "C" fn aes_cmac_update(
    ctx: *mut aes_cmac_ctx,
    mut data: *const u8,
    mut data_len: u64,
) {
    let mut enc_before: bool = false;
    let mut nblocks: u64 = 0;
    if (unsafe { (*ctx).partial_len }) != 0 {
        // XOR data into a pending block.
        let mut __v0: u64;
        let __UNIQUE_ID_x__452: u64 = data_len;
        let __UNIQUE_ID_y__453: u64 = (AES_BLOCK_SIZE as u64)
            .wrapping_sub(unsafe { (*ctx).partial_len });
        __v0 = if __UNIQUE_ID_x__452 < __UNIQUE_ID_y__453 {
            __UNIQUE_ID_x__452
        } else {
            __UNIQUE_ID_y__453
        };
        let l: u64 = __v0;
        crypto_xor(
            unsafe {
                (*ctx).h.as_mut_ptr().wrapping_offset((*ctx).partial_len as isize)
            },
            data,
            l as u32,
        );
        data = data.wrapping_offset(l as isize);
        data_len = data_len.wrapping_sub(l);
        unsafe {
            (*ctx).partial_len = (*ctx).partial_len.wrapping_add(l);
        }
        if data_len == 0 {
            // Either the pending block hasn't been filled yet, or
            // no more data was given so it's not yet known whether
            // the block is the final block.
            return;
        }
        // Pending block has been filled and isn't the final block.
        enc_before = true;
    }
    nblocks = data_len / (AES_BLOCK_SIZE as u64);
    data_len %= AES_BLOCK_SIZE as u64;
    if nblocks == 0 {
        // 0 additional full blocks, then optionally a partial block
        if enc_before {
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).h.as_mut_ptr(),
                    (*ctx).h.as_mut_ptr() as *const u8,
                )
            };
        }
        crypto_xor(unsafe { (*ctx).h.as_mut_ptr() }, data, data_len as u32);
        unsafe {
            (*ctx).partial_len = data_len;
        }
    } else {
        if data_len != 0 {
            // 1 or more additional full blocks, then a partial block
            unsafe {
                aes_cbcmac_blocks(
                    (*ctx).h.as_mut_ptr(),
                    core::ptr::addr_of!((*(*ctx).key).aes),
                    data,
                    nblocks,
                    enc_before,
                    true,
                )
            }; // enc_after=
            data = data
                .wrapping_offset(nblocks.wrapping_mul(AES_BLOCK_SIZE as u64) as isize);
            crypto_xor(unsafe { (*ctx).h.as_mut_ptr() }, data, data_len as u32);
            unsafe {
                (*ctx).partial_len = data_len;
            }
        } else {
            // 1 or more additional full blocks only.  Encryption of the
            // last block is delayed until it's known whether it's the final
            // block in the message or not.
            unsafe {
                aes_cbcmac_blocks(
                    (*ctx).h.as_mut_ptr(),
                    core::ptr::addr_of!((*(*ctx).key).aes),
                    data,
                    nblocks,
                    enc_before,
                    false,
                )
            }; // enc_after=
            unsafe {
                (*ctx).partial_len = AES_BLOCK_SIZE as u64;
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_cbcmac_ctx {
    key: *const aes_enckey,
    partial_len: u64,
    h: [u8; 16],
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cbcmac_update")]
extern "C" fn aes_cbcmac_update(
    ctx: *mut aes_cbcmac_ctx,
    mut data: *const u8,
    mut data_len: u64,
) {
    let mut enc_before: bool = false;
    let mut nblocks: u64 = 0;
    if (unsafe { (*ctx).partial_len }) != 0 {
        let mut __v0: u64;
        let __UNIQUE_ID_x__457: u64 = data_len;
        let __UNIQUE_ID_y__458: u64 = (AES_BLOCK_SIZE as u64)
            .wrapping_sub(unsafe { (*ctx).partial_len });
        __v0 = if __UNIQUE_ID_x__457 < __UNIQUE_ID_y__458 {
            __UNIQUE_ID_x__457
        } else {
            __UNIQUE_ID_y__458
        };
        let l: u64 = __v0;
        crypto_xor(
            unsafe {
                (*ctx).h.as_mut_ptr().wrapping_offset((*ctx).partial_len as isize)
            },
            data,
            l as u32,
        );
        data = data.wrapping_offset(l as isize);
        data_len = data_len.wrapping_sub(l);
        unsafe {
            (*ctx).partial_len = (*ctx).partial_len.wrapping_add(l);
        }
        if (unsafe { (*ctx).partial_len }) < (AES_BLOCK_SIZE as u64) {
            return;
        }
        enc_before = true;
    }
    nblocks = data_len / (AES_BLOCK_SIZE as u64);
    data_len %= AES_BLOCK_SIZE as u64;
    if nblocks == 0 {
        if enc_before {
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: (*ctx).key,
                    },
                    (*ctx).h.as_mut_ptr(),
                    (*ctx).h.as_mut_ptr() as *const u8,
                )
            };
        }
    } else {
        unsafe {
            aes_cbcmac_blocks(
                (*ctx).h.as_mut_ptr(),
                (*ctx).key,
                data,
                nblocks,
                enc_before,
                true,
            )
        }; // enc_after=
        data = data
            .wrapping_offset(nblocks.wrapping_mul(AES_BLOCK_SIZE as u64) as isize);
    }
    crypto_xor(unsafe { (*ctx).h.as_mut_ptr() }, data, data_len as u32);
    unsafe {
        (*ctx).partial_len = data_len;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_gf128hash_h_28 {
    bytes: [u8; 16],
    __slate_anon_1: __SlateRecord_gf128hash_h_30,
}

impl __SlateRecord_gf128hash_h_28 {
    const ZERO: Self = Self {
        bytes: [0u8; 16],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_gf128hash_h_30 {
    lo: u64,
    hi: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_ccm_key {
    aes: aes_enckey,
    authtag_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_ccm_ctx {
    key: *const aes_ccm_key,
    mac: [u8; 16],
    ctr: [u8; 16],
    keystream: [u8; 16],
    s0: [u8; 16],
    ad_remaining: u64,
    data_remaining: u64,
    partial_len: u32,
    ad_padded: bool,
}

impl aes_ccm_ctx {
    const ZERO: Self = Self {
        key: core::ptr::null(),
        mac: [0u8; 16],
        ctr: [0u8; 16],
        keystream: [0u8; 16],
        s0: [0u8; 16],
        ad_remaining: 0u64,
        data_remaining: 0u64,
        partial_len: 0u32,
        ad_padded: false,
    };
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_init")]
extern "C" fn aes_ccm_init(
    ctx: *mut aes_ccm_ctx,
    data_len: u64,
    ad_len: u64,
    nonce: *const u8,
    nonce_len: u64,
    key: *const aes_ccm_key,
) -> i32 {
    // This is the value L defined in the CCM specification.  It determines
    // the maximum allowed message length, and it is itself determined by
    // the nonce length.  They are inversely related, i.e. the longer the
    // nonce the smaller the maximum message length is.
    let l: u32 = 15u64.wrapping_sub(nonce_len) as u32;
    if unlikely__2!(nonce_len < 7 || nonce_len > 13) != 0 {
        return EINVAL.wrapping_neg();
    }
    // Thus 2 <= l <= 8.
    // Check whether data_len can be represented in 'l' bytes.
    if unlikely__2!(data_len > U64_MAX >> 64u32.wrapping_sub(8u32.wrapping_mul(l)))
        != 0 {
        return EOVERFLOW.wrapping_neg();
    }
    unsafe {
        (*ctx).key = key;
        (*ctx).ad_remaining = ad_len;
        (*ctx).data_remaining = data_len;
        (*ctx).ad_padded = false;
    }
    // Initialize the zero-th counter block to:
    //
    // 	L - 1 || nonce || 0
    //
    // ... and the zero-th CBC-MAC block to:
    //
    // 	Flags || nonce || data_len
    unsafe {
        *((*ctx).ctr.as_mut_ptr().wrapping_offset(8 as isize) as *mut u64) = 0;
        *((*ctx).mac.as_mut_ptr().wrapping_offset(8 as isize) as *mut u64) = __swab64!(
            data_len
        ) as u64;
        *(*ctx).ctr.as_mut_ptr().wrapping_offset(0 as isize) = l.wrapping_sub(1) as u8;
        *(*ctx).mac.as_mut_ptr().wrapping_offset(0 as isize) = (((if ad_len != 0 {
            0x40i32
        } else {
            0i32
        }) as u64) | (*key).authtag_len.wrapping_sub(2) / 2 << 3i32
            | (l.wrapping_sub(1) as u64)) as u8;
    }
    unsafe {
        memcpy(
            (*ctx).ctr.as_mut_ptr().wrapping_offset(1 as isize) as *mut (),
            nonce as *const (),
            nonce_len,
        )
    }; // Overlapping store
    unsafe {
        memcpy(
            (*ctx).mac.as_mut_ptr().wrapping_offset(1 as isize) as *mut (),
            nonce as *const (),
            nonce_len,
        )
    }; // Overlapping store
    // Generate S_0 by encrypting the counter (this is used to encrypt the
    // auth tag later), and encrypt the zero-th CBC-MAC block.
    unsafe {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: core::ptr::addr_of!((*key).aes),
            },
            (*ctx).s0.as_mut_ptr(),
            (*ctx).ctr.as_mut_ptr() as *const u8,
        )
    };
    unsafe {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: core::ptr::addr_of!((*key).aes),
            },
            (*ctx).mac.as_mut_ptr(),
            (*ctx).mac.as_mut_ptr() as *const u8,
        )
    };
    // Increment the counter from 0 to 1.
    unsafe {
        *(*ctx).ctr.as_mut_ptr().wrapping_offset(15 as isize) = 1;
    }
    if ad_len != 0 {
        // Update CBC-MAC with the associated data length, represented
        // using either 2, 6, or 10 bytes depending on the length.
        if likely!(ad_len < 0xff00) != 0 {
            unsafe {
                *((*ctx).mac.as_mut_ptr().wrapping_offset(0 as isize) as *mut u16) = ((*((*ctx).mac
                    .as_mut_ptr()
                    .wrapping_offset(0 as isize) as *mut u16) as i32)
                    ^ ((__swab16!(ad_len) as u16) as i32)) as u16;
                (*ctx).partial_len = 2;
            }
        } else {
            if ad_len <= (U32_MAX as u64) {
                let p: *mut u32 = unsafe {
                    (*ctx).mac.as_mut_ptr().wrapping_offset(2 as isize) as *mut u32
                };
                unsafe {
                    *((*ctx).mac.as_mut_ptr().wrapping_offset(0 as isize) as *mut u16) = ((*((*ctx).mac
                        .as_mut_ptr()
                        .wrapping_offset(0 as isize) as *mut u16) as i32)
                        ^ ((__swab16!(0xfffei32) as u16) as i32)) as u16;
                }
                let mut __v0: u32;
                let __get_unaligned_ctrl_type: Option<&u32> = None;
                let mut __get_unaligned_val: u32 = 0;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (p as *mut ()) as *const u8,
                        core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                        (core::mem::size_of::<u32>() as u64) as usize,
                    )
                };
                __v0 = __get_unaligned_val;
                let mut __put_unaligned_val: u32 = __v0 ^ (__swab32!(ad_len) as u32);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                        (p as *mut ()) as *mut u8,
                        (core::mem::size_of::<u32>() as u64) as usize,
                    )
                };
                unsafe {
                    (*ctx).partial_len = 6;
                }
            } else {
                let p: *mut u64 = unsafe {
                    (*ctx).mac.as_mut_ptr().wrapping_offset(2 as isize) as *mut u64
                };
                unsafe {
                    *((*ctx).mac.as_mut_ptr().wrapping_offset(0 as isize) as *mut u16) = ((*((*ctx).mac
                        .as_mut_ptr()
                        .wrapping_offset(0 as isize) as *mut u16) as i32)
                        ^ ((__swab16!(0xffffi32) as u16) as i32)) as u16;
                }
                let mut __v1: u64;
                let __get_unaligned_ctrl_type: Option<&u64> = None;
                let mut __get_unaligned_val: u64 = 0;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (p as *mut ()) as *const u8,
                        core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                        (core::mem::size_of::<u64>() as u64) as usize,
                    )
                };
                __v1 = __get_unaligned_val;
                let mut __put_unaligned_val: u64 = __v1 ^ (__swab64!(ad_len) as u64);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        core::ptr::addr_of_mut!(__put_unaligned_val) as *const u8,
                        (p as *mut ()) as *mut u8,
                        (core::mem::size_of::<u64>() as u64) as usize,
                    )
                };
                unsafe {
                    (*ctx).partial_len = 10;
                }
            }
        }
    } else {
        unsafe {
            (*ctx).partial_len = 0;
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_auth_update")]
extern "C" fn aes_ccm_auth_update(
    ctx: *mut aes_ccm_ctx,
    mut ad: *const u8,
    mut len: u64,
) {
    let mut partial_len: u64 = unsafe { (*ctx).partial_len as u64 };
    let mut enc_before: bool = false;
    let mut nblocks: u64 = 0;
    let __ret_warn_on: i32 = unsafe { (*ctx).ad_padded as i32 };
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "506: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 506b - ., 3; .popsection\n# {0}",
                const 506i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ccm_auth_update_0,
                sym __slate_asm_string_aes_ccm_auth_update_1,
                const 1878i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "507: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 507b - ., 4; .popsection\n# {0}",
                const 507i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // We could warn on len > ad_remaining here, but underflow will be
    // caught by the != 0 check at the end anyway.  (It's a u64, so it isn't
    // going to underflow all the way back to 0.)
    unsafe {
        (*ctx).ad_remaining = (*ctx).ad_remaining.wrapping_sub(len);
    }
    if partial_len != 0 {
        let mut __v2: u64;
        let __UNIQUE_ID_x__508: u64 = len;
        let __UNIQUE_ID_y__509: u64 = (AES_BLOCK_SIZE as u64).wrapping_sub(partial_len);
        __v2 = if __UNIQUE_ID_x__508 < __UNIQUE_ID_y__509 {
            __UNIQUE_ID_x__508
        } else {
            __UNIQUE_ID_y__509
        };
        let n: u64 = __v2;
        crypto_xor(
            unsafe { (*ctx).mac.as_mut_ptr().wrapping_offset(partial_len as isize) },
            ad,
            n as u32,
        );
        ad = ad.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
        partial_len = partial_len.wrapping_add(n);
        if partial_len < (AES_BLOCK_SIZE as u64) {
            unsafe {
                (*ctx).partial_len = partial_len as u32;
            }
            return;
        }
        enc_before = true;
    }
    nblocks = len / (AES_BLOCK_SIZE as u64);
    len %= AES_BLOCK_SIZE as u64;
    if nblocks == 0 {
        if enc_before {
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).mac.as_mut_ptr(),
                    (*ctx).mac.as_mut_ptr() as *const u8,
                )
            };
        }
    } else {
        unsafe {
            aes_cbcmac_blocks(
                (*ctx).mac.as_mut_ptr(),
                core::ptr::addr_of!((*(*ctx).key).aes),
                ad,
                nblocks,
                enc_before,
                true,
            )
        }; // enc_after=
        ad = ad.wrapping_offset(nblocks.wrapping_mul(AES_BLOCK_SIZE as u64) as isize);
    }
    crypto_xor(unsafe { (*ctx).mac.as_mut_ptr() }, ad, len as u32);
    unsafe {
        (*ctx).partial_len = len as u32;
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
union __SlateRecord_aes_gcm_h_47 {
    ctr: [u8; 16],
    ctr32: [u32; 4],
}

impl __SlateRecord_aes_gcm_h_47 {
    const ZERO: Self = Self {
        ctr: [0u8; 16],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

fn crypto_gcm_check_authsize(authsize: u64) -> i32 {
    match authsize {
        4 | 8 | 12..=16 => {}
        _ => {
            return EINVAL.wrapping_neg();
        }
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct polyval_elem {
    __slate_anon_0: __SlateRecord_gf128hash_h_28,
}

impl polyval_elem {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_gf128hash_h_28::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ghash_key {
    h: polyval_elem,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ghash_ctx {
    key: *const ghash_key,
    acc: polyval_elem,
    partial: u64,
}

impl ghash_ctx {
    const ZERO: Self = Self {
        key: core::ptr::null(),
        acc: polyval_elem::ZERO,
        partial: 0u64,
    };
}

fn ghash_init(ctx: *mut ghash_ctx, key: *const ghash_key) {
    let mut __slate_compound_0: ghash_ctx = unsafe { core::mem::zeroed() };
    unsafe {
        *ctx = *{
            __slate_compound_0 = {
                let mut __t0: ghash_ctx = core::mem::zeroed();
                __t0.key = key;
                __t0
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        };
    }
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

fn ghash(key: *const ghash_key, data: *const u8, len: u64, out: *mut u8) {
    let mut ctx: ghash_ctx = ghash_ctx::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ctx) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    ghash_init(core::ptr::addr_of_mut!(ctx), key);
    unsafe { ghash_update(core::ptr::addr_of_mut!(ctx), data, len) };
    unsafe { ghash_final(core::ptr::addr_of_mut!(ctx), out) };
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
struct aes_gcm_key {
    aes: aes_enckey,
    ghash: ghash_key,
    authtag_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct aes_gcm_ctx {
    key: *const aes_gcm_key,
    ghash: ghash_ctx,
    __slate_anon_2: __SlateRecord_aes_gcm_h_47,
    keystream: [u8; 16],
    j0_enc: [u8; 16],
    ad_len: u64,
    data_len: u64,
}

impl aes_gcm_ctx {
    const ZERO: Self = Self {
        key: core::ptr::null(),
        ghash: ghash_ctx::ZERO,
        __slate_anon_2: __SlateRecord_aes_gcm_h_47::ZERO,
        keystream: [0u8; 16],
        j0_enc: [0u8; 16],
        ad_len: 0u64,
        data_len: 0u64,
    };
}

fn get_unaligned_le32(p: *const ()) -> u32 {
    (__get_unaligned_t__3!(u32, p) as u32) as u32
}

fn put_unaligned_le32(val: u32, p: *mut ()) {
    __put_unaligned_t!(u32, (val as u32) as u32, p);
}

fn crypto_xor(dst: *mut u8, src: *const u8, mut size: u32) {
    if IS_ENABLED__2!() != 0 && unsafe { __slate_intrinsic_1c5364fcd9da51fe(size) }
        && (size as u64) % (core::mem::size_of::<u64>() as u64) == 0 {
        let mut d: *mut u64 = dst as *mut u64;
        let mut s: *mut u64 = src as *mut u64;
        let mut l: u64 = 0;
        while size > 0 {
            let mut __v0: u64;
            let __get_unaligned_ctrl_type: Option<&u64> = None;
            let mut __get_unaligned_val: u64 = 0;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (d as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<u64>() as u64) as usize,
                )
            };
            __v0 = __get_unaligned_val;
            l = __v0
                ^ get_unaligned!(
                    {
                        let __v2: *mut u64 = s;
                        s = __v2.wrapping_offset(1 as isize);
                        __v2
                    }
                );
            put_unaligned!(
                l,
                {
                    let __v3: *mut u64 = d;
                    d = __v3.wrapping_offset(1 as isize);
                    __v3
                }
            );
            size = (size as u64).wrapping_sub(core::mem::size_of::<u64>() as u64) as u32;
        }
    } else {
        unsafe { __crypto_xor(dst, dst as *const u8, src, size) };
    }
}

fn crypto_xor_cpy(dst: *mut u8, src1: *const u8, src2: *const u8, mut size: u32) {
    if IS_ENABLED__2!() != 0 && unsafe { __slate_intrinsic_1c5364fcd9da51fe(size) }
        && (size as u64) % (core::mem::size_of::<u64>() as u64) == 0 {
        let mut d: *mut u64 = dst as *mut u64;
        let mut s1: *mut u64 = src1 as *mut u64;
        let mut s2: *mut u64 = src2 as *mut u64;
        let mut l: u64 = 0;
        while size > 0 {
            let mut __v0: u64;
            let __get_unaligned_ctrl_type: Option<&u64> = None;
            let mut __get_unaligned_val: u64 = 0;
            let __v1: *mut u64 = s1;
            s1 = __v1.wrapping_offset(1 as isize);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (__v1 as *mut ()) as *const u8,
                    core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
                    (core::mem::size_of::<u64>() as u64) as usize,
                )
            };
            __v0 = __get_unaligned_val;
            l = __v0
                ^ get_unaligned!(
                    {
                        let __v3: *mut u64 = s2;
                        s2 = __v3.wrapping_offset(1 as isize);
                        __v3
                    }
                );
            put_unaligned!(
                l,
                {
                    let __v4: *mut u64 = d;
                    d = __v4.wrapping_offset(1 as isize);
                    __v4
                }
            );
            size = (size as u64).wrapping_sub(core::mem::size_of::<u64>() as u64) as u32;
        }
    } else {
        unsafe { __crypto_xor(dst, src1, src2, size) };
    }
}

fn crypto_memneq(a: *const (), b: *const (), size: u64) -> i32 {
    ((unsafe { __crypto_memneq(a, b, size) }) != 0) as i32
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
struct rhash_head {
    next: *mut rhash_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct iovec {
    iov_base: *mut (),
    iov_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kvec {
    iov_base: *mut (),
    iov_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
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
struct list_lru_one {
    list: list_head,
    nr_items: i64,
    lock: spinlock,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct list_lru_node {
    lru: list_lru_one,
    nr_items: __SlateRecord_types_h_195,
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

fn kernel_fpu_begin() {
    // Any 64-bit code that uses 387 instructions must explicitly request
    // KFPU_387.
    unsafe { kernel_fpu_begin_mask(KFPU_MXCSR!() as u32) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_capability_h_24 {
    val: u64,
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_cputime_atomic {
    utime: __SlateRecord_types_h_195,
    stime: __SlateRecord_types_h_195,
    sum_exec_runtime: __SlateRecord_types_h_195,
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
    __slate_bits_0: __slate_bits::__SlateBits285U0,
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
        unsafe { __compiletime_assert_368() };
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

fn rlimit(limit: u32) -> u64 {
    task_rlimit(get_current() as *const task_struct, limit)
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
struct rcu_sync {
    gp_state: i32,
    gp_count: i32,
    gp_wait: wait_queue_head,
    cb_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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
struct posix_acl {}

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
struct io_uring_cmd {}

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
struct ns_common {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
        unsafe { __compiletime_assert_393() };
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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

const HRTIMER_MODE_ABS: u32 = 0;

#[repr(C, align(8))]
struct __SlateAlign8<T>(T);

unsafe impl<T> Sync for __SlateAlign8<T> {}

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(C, align(64))]
struct __SlateAlign64<T>(T);

unsafe impl<T> Sync for __SlateAlign64<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits282U0 {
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
    pub struct __SlateBits285U0 {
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
    pub struct __SlateBits70U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits99U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits109U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits626U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits570U0 {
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
    pub struct __SlateBits98U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits396U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits128U0 {
        #[bits(24)]
        pub intel_native_model_id: u32,
        #[bits(8)]
        pub intel_type: u32,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits129U0 {
        #[bits(16)]
        pub amd_num_processors: u32,
        #[bits(8)]
        pub amd_power_eff_ranking: u32,
        #[bits(4)]
        pub amd_native_model_id: u32,
        #[bits(4)]
        pub amd_type: u32,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits120U0 {
        pub bytes: [u8; 16],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits121U0 {
        pub bytes: [u8; 16],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits119U0 {
        #[bits(1)]
        pub initialized: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits99U0 {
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

impl __slate_bits::__SlateBits98U0 {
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

impl __slate_bits::__SlateBits120U0 {
    const fn __get_max_std_leaf(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 32) as u32
    }
    const fn __set_max_std_leaf(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 32, value as u128)
    }
    const fn __get_cpu_vendorid_0(&self) -> u32 {
        bitint::load_bits(&self.bytes, 32, 32) as u32
    }
    const fn __set_cpu_vendorid_0(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 32, 32, value as u128)
    }
    const fn __get_cpu_vendorid_2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 64, 32) as u32
    }
    const fn __set_cpu_vendorid_2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 64, 32, value as u128)
    }
    const fn __get_cpu_vendorid_1(&self) -> u32 {
        bitint::load_bits(&self.bytes, 96, 32) as u32
    }
    const fn __set_cpu_vendorid_1(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 96, 32, value as u128)
    }
}

impl __slate_bits::__SlateBits121U0 {
    const fn __get_stepping(&self) -> u32 {
        bitint::load_bits(&self.bytes, 0, 4) as u32
    }
    const fn __set_stepping(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_base_model(&self) -> u32 {
        bitint::load_bits(&self.bytes, 4, 4) as u32
    }
    const fn __set_base_model(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 4, 4, value as u128)
    }
    const fn __get_base_family_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 8, 4) as u32
    }
    const fn __set_base_family_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 8, 4, value as u128)
    }
    const fn __get_cpu_type(&self) -> u32 {
        bitint::load_bits(&self.bytes, 12, 2) as u32
    }
    const fn __set_cpu_type(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 12, 2, value as u128)
    }
    const fn __get_ext_model(&self) -> u32 {
        bitint::load_bits(&self.bytes, 16, 4) as u32
    }
    const fn __set_ext_model(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 16, 4, value as u128)
    }
    const fn __get_ext_family(&self) -> u32 {
        bitint::load_bits(&self.bytes, 20, 8) as u32
    }
    const fn __set_ext_family(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 20, 8, value as u128)
    }
    const fn __get_brand_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 32, 8) as u32
    }
    const fn __set_brand_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 32, 8, value as u128)
    }
    const fn __get_clflush_size(&self) -> u32 {
        bitint::load_bits(&self.bytes, 40, 8) as u32
    }
    const fn __set_clflush_size(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 40, 8, value as u128)
    }
    const fn __get_n_logical_cpu(&self) -> u32 {
        bitint::load_bits(&self.bytes, 48, 8) as u32
    }
    const fn __set_n_logical_cpu(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 48, 8, value as u128)
    }
    const fn __get_local_apic_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 56, 8) as u32
    }
    const fn __set_local_apic_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 56, 8, value as u128)
    }
    const fn __get_sse3(&self) -> u32 {
        bitint::load_bits(&self.bytes, 64, 1) as u32
    }
    const fn __set_sse3(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 64, 1, value as u128)
    }
    const fn __get_pclmulqdq(&self) -> u32 {
        bitint::load_bits(&self.bytes, 65, 1) as u32
    }
    const fn __set_pclmulqdq(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 65, 1, value as u128)
    }
    const fn __get_dtes64(&self) -> u32 {
        bitint::load_bits(&self.bytes, 66, 1) as u32
    }
    const fn __set_dtes64(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 66, 1, value as u128)
    }
    const fn __get_monitor(&self) -> u32 {
        bitint::load_bits(&self.bytes, 67, 1) as u32
    }
    const fn __set_monitor(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 67, 1, value as u128)
    }
    const fn __get_dscpl(&self) -> u32 {
        bitint::load_bits(&self.bytes, 68, 1) as u32
    }
    const fn __set_dscpl(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 68, 1, value as u128)
    }
    const fn __get_vmx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 69, 1) as u32
    }
    const fn __set_vmx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 69, 1, value as u128)
    }
    const fn __get_smx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 70, 1) as u32
    }
    const fn __set_smx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 70, 1, value as u128)
    }
    const fn __get_est(&self) -> u32 {
        bitint::load_bits(&self.bytes, 71, 1) as u32
    }
    const fn __set_est(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 71, 1, value as u128)
    }
    const fn __get_tm2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 72, 1) as u32
    }
    const fn __set_tm2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 72, 1, value as u128)
    }
    const fn __get_ssse3(&self) -> u32 {
        bitint::load_bits(&self.bytes, 73, 1) as u32
    }
    const fn __set_ssse3(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 73, 1, value as u128)
    }
    const fn __get_cntxt_id(&self) -> u32 {
        bitint::load_bits(&self.bytes, 74, 1) as u32
    }
    const fn __set_cntxt_id(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 74, 1, value as u128)
    }
    const fn __get_sdbg(&self) -> u32 {
        bitint::load_bits(&self.bytes, 75, 1) as u32
    }
    const fn __set_sdbg(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 75, 1, value as u128)
    }
    const fn __get_fma(&self) -> u32 {
        bitint::load_bits(&self.bytes, 76, 1) as u32
    }
    const fn __set_fma(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 76, 1, value as u128)
    }
    const fn __get_cx16(&self) -> u32 {
        bitint::load_bits(&self.bytes, 77, 1) as u32
    }
    const fn __set_cx16(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 77, 1, value as u128)
    }
    const fn __get_xtpr_update(&self) -> u32 {
        bitint::load_bits(&self.bytes, 78, 1) as u32
    }
    const fn __set_xtpr_update(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 78, 1, value as u128)
    }
    const fn __get_pdcm(&self) -> u32 {
        bitint::load_bits(&self.bytes, 79, 1) as u32
    }
    const fn __set_pdcm(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 79, 1, value as u128)
    }
    const fn __get_pcid(&self) -> u32 {
        bitint::load_bits(&self.bytes, 81, 1) as u32
    }
    const fn __set_pcid(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 81, 1, value as u128)
    }
    const fn __get_dca(&self) -> u32 {
        bitint::load_bits(&self.bytes, 82, 1) as u32
    }
    const fn __set_dca(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 82, 1, value as u128)
    }
    const fn __get_sse4_1(&self) -> u32 {
        bitint::load_bits(&self.bytes, 83, 1) as u32
    }
    const fn __set_sse4_1(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 83, 1, value as u128)
    }
    const fn __get_sse4_2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 84, 1) as u32
    }
    const fn __set_sse4_2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 84, 1, value as u128)
    }
    const fn __get_x2apic(&self) -> u32 {
        bitint::load_bits(&self.bytes, 85, 1) as u32
    }
    const fn __set_x2apic(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 85, 1, value as u128)
    }
    const fn __get_movbe(&self) -> u32 {
        bitint::load_bits(&self.bytes, 86, 1) as u32
    }
    const fn __set_movbe(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 86, 1, value as u128)
    }
    const fn __get_popcnt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 87, 1) as u32
    }
    const fn __set_popcnt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 87, 1, value as u128)
    }
    const fn __get_tsc_deadline_timer(&self) -> u32 {
        bitint::load_bits(&self.bytes, 88, 1) as u32
    }
    const fn __set_tsc_deadline_timer(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 88, 1, value as u128)
    }
    const fn __get_aes(&self) -> u32 {
        bitint::load_bits(&self.bytes, 89, 1) as u32
    }
    const fn __set_aes(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 89, 1, value as u128)
    }
    const fn __get_xsave(&self) -> u32 {
        bitint::load_bits(&self.bytes, 90, 1) as u32
    }
    const fn __set_xsave(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 90, 1, value as u128)
    }
    const fn __get_osxsave(&self) -> u32 {
        bitint::load_bits(&self.bytes, 91, 1) as u32
    }
    const fn __set_osxsave(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 91, 1, value as u128)
    }
    const fn __get_avx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 92, 1) as u32
    }
    const fn __set_avx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 92, 1, value as u128)
    }
    const fn __get_f16c(&self) -> u32 {
        bitint::load_bits(&self.bytes, 93, 1) as u32
    }
    const fn __set_f16c(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 93, 1, value as u128)
    }
    const fn __get_rdrand(&self) -> u32 {
        bitint::load_bits(&self.bytes, 94, 1) as u32
    }
    const fn __set_rdrand(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 94, 1, value as u128)
    }
    const fn __get_guest_status(&self) -> u32 {
        bitint::load_bits(&self.bytes, 95, 1) as u32
    }
    const fn __set_guest_status(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 95, 1, value as u128)
    }
    const fn __get_fpu(&self) -> u32 {
        bitint::load_bits(&self.bytes, 96, 1) as u32
    }
    const fn __set_fpu(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 96, 1, value as u128)
    }
    const fn __get_vme(&self) -> u32 {
        bitint::load_bits(&self.bytes, 97, 1) as u32
    }
    const fn __set_vme(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 97, 1, value as u128)
    }
    const fn __get_de(&self) -> u32 {
        bitint::load_bits(&self.bytes, 98, 1) as u32
    }
    const fn __set_de(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 98, 1, value as u128)
    }
    const fn __get_pse(&self) -> u32 {
        bitint::load_bits(&self.bytes, 99, 1) as u32
    }
    const fn __set_pse(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 99, 1, value as u128)
    }
    const fn __get_tsc(&self) -> u32 {
        bitint::load_bits(&self.bytes, 100, 1) as u32
    }
    const fn __set_tsc(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 100, 1, value as u128)
    }
    const fn __get_msr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 101, 1) as u32
    }
    const fn __set_msr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 101, 1, value as u128)
    }
    const fn __get_pae(&self) -> u32 {
        bitint::load_bits(&self.bytes, 102, 1) as u32
    }
    const fn __set_pae(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 102, 1, value as u128)
    }
    const fn __get_mce(&self) -> u32 {
        bitint::load_bits(&self.bytes, 103, 1) as u32
    }
    const fn __set_mce(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 103, 1, value as u128)
    }
    const fn __get_cx8(&self) -> u32 {
        bitint::load_bits(&self.bytes, 104, 1) as u32
    }
    const fn __set_cx8(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 104, 1, value as u128)
    }
    const fn __get_apic(&self) -> u32 {
        bitint::load_bits(&self.bytes, 105, 1) as u32
    }
    const fn __set_apic(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 105, 1, value as u128)
    }
    const fn __get_sep(&self) -> u32 {
        bitint::load_bits(&self.bytes, 107, 1) as u32
    }
    const fn __set_sep(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 107, 1, value as u128)
    }
    const fn __get_mtrr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 108, 1) as u32
    }
    const fn __set_mtrr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 108, 1, value as u128)
    }
    const fn __get_pge(&self) -> u32 {
        bitint::load_bits(&self.bytes, 109, 1) as u32
    }
    const fn __set_pge(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 109, 1, value as u128)
    }
    const fn __get_mca(&self) -> u32 {
        bitint::load_bits(&self.bytes, 110, 1) as u32
    }
    const fn __set_mca(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 110, 1, value as u128)
    }
    const fn __get_cmov(&self) -> u32 {
        bitint::load_bits(&self.bytes, 111, 1) as u32
    }
    const fn __set_cmov(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 111, 1, value as u128)
    }
    const fn __get_pat(&self) -> u32 {
        bitint::load_bits(&self.bytes, 112, 1) as u32
    }
    const fn __set_pat(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 112, 1, value as u128)
    }
    const fn __get_pse36(&self) -> u32 {
        bitint::load_bits(&self.bytes, 113, 1) as u32
    }
    const fn __set_pse36(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 113, 1, value as u128)
    }
    const fn __get_psn(&self) -> u32 {
        bitint::load_bits(&self.bytes, 114, 1) as u32
    }
    const fn __set_psn(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 114, 1, value as u128)
    }
    const fn __get_clflush(&self) -> u32 {
        bitint::load_bits(&self.bytes, 115, 1) as u32
    }
    const fn __set_clflush(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 115, 1, value as u128)
    }
    const fn __get_ds(&self) -> u32 {
        bitint::load_bits(&self.bytes, 117, 1) as u32
    }
    const fn __set_ds(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 117, 1, value as u128)
    }
    const fn __get_acpi(&self) -> u32 {
        bitint::load_bits(&self.bytes, 118, 1) as u32
    }
    const fn __set_acpi(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 118, 1, value as u128)
    }
    const fn __get_mmx(&self) -> u32 {
        bitint::load_bits(&self.bytes, 119, 1) as u32
    }
    const fn __set_mmx(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 119, 1, value as u128)
    }
    const fn __get_fxsr(&self) -> u32 {
        bitint::load_bits(&self.bytes, 120, 1) as u32
    }
    const fn __set_fxsr(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 120, 1, value as u128)
    }
    const fn __get_sse(&self) -> u32 {
        bitint::load_bits(&self.bytes, 121, 1) as u32
    }
    const fn __set_sse(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 121, 1, value as u128)
    }
    const fn __get_sse2(&self) -> u32 {
        bitint::load_bits(&self.bytes, 122, 1) as u32
    }
    const fn __set_sse2(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 122, 1, value as u128)
    }
    const fn __get_selfsnoop(&self) -> u32 {
        bitint::load_bits(&self.bytes, 123, 1) as u32
    }
    const fn __set_selfsnoop(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 123, 1, value as u128)
    }
    const fn __get_htt(&self) -> u32 {
        bitint::load_bits(&self.bytes, 124, 1) as u32
    }
    const fn __set_htt(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 124, 1, value as u128)
    }
    const fn __get_tm(&self) -> u32 {
        bitint::load_bits(&self.bytes, 125, 1) as u32
    }
    const fn __set_tm(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 125, 1, value as u128)
    }
    const fn __get_ia64(&self) -> u32 {
        bitint::load_bits(&self.bytes, 126, 1) as u32
    }
    const fn __set_ia64(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 126, 1, value as u128)
    }
    const fn __get_pbe(&self) -> u32 {
        bitint::load_bits(&self.bytes, 127, 1) as u32
    }
    const fn __set_pbe(&mut self, value: u32) {
        bitint::store_bits(&mut self.bytes, 127, 1, value as u128)
    }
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
    __slate_bits_0: __slate_bits::__SlateBits626U0,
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
    __slate_bits_0: __slate_bits::__SlateBits570U0,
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

#[unsafe(link_section = ".init.rodata")]
static fips_test_data: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x66u8, 0x69u8, 0x70u8, 0x73u8, 0x20u8, 0x74u8, 0x65u8, 0x73u8, 0x74u8, 0x20u8,
        0x64u8, 0x61u8, 0x74u8, 0x61u8, 0x00u8, 0x00u8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_ad: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x66u8, 0x69u8, 0x70u8, 0x73u8, 0x20u8, 0x74u8, 0x65u8, 0x73u8, 0x74u8, 0x20u8,
        0x61u8, 0x64u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_iv: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x66u8, 0x69u8, 0x70u8, 0x73u8, 0x20u8, 0x74u8, 0x65u8, 0x73u8, 0x74u8, 0x20u8,
        0x69u8, 0x76u8, 0x00u8, 0x00u8, 0x00u8, 0x00u8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_key: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x66u8, 0x69u8, 0x70u8, 0x73u8, 0x20u8, 0x74u8, 0x65u8, 0x73u8, 0x74u8, 0x20u8,
        0x6bu8, 0x65u8, 0x79u8, 0x00u8, 0x00u8, 0x00u8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_cmac_value: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        197u8, 136u8, 0x28u8, 0x55u8, 215u8, 0x2cu8, 0x00u8, 182u8, 0x6au8, 167u8, 252u8,
        130u8, 144u8, 129u8, 207u8, 0x18u8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_ecb_ctext: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x47u8, 0x76u8, 0x48u8, 175u8, 0x1bu8, 216u8, 0x4cu8, 230u8, 181u8, 167u8,
        0x20u8, 141u8, 0x64u8, 136u8, 188u8, 0x3fu8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_cbc_ctext: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        200u8, 0x7du8, 0x7cu8, 0x25u8, 186u8, 0x15u8, 247u8, 225u8, 0x08u8, 160u8, 208u8,
        0x7au8, 0x20u8, 0x37u8, 175u8, 0x5eu8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_cbc_cts_ctext: __SlateAlign16<[u8; 32]> = __SlateAlign16(
    [
        0x36u8, 142u8, 0x37u8, 180u8, 0x78u8, 226u8, 136u8, 0x59u8, 213u8, 232u8, 0x17u8,
        0x65u8, 0x5cu8, 161u8, 0x25u8, 230u8, 200u8, 0x7du8, 0x7cu8, 0x25u8, 186u8,
        0x15u8, 247u8, 225u8, 0x08u8, 160u8, 208u8, 0x7au8, 0x20u8, 0x37u8, 175u8, 0x5eu8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_ctr_ctext: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        149u8, 244u8, 244u8, 0x7au8, 200u8, 162u8, 0x53u8, 0x73u8, 0x53u8, 143u8, 149u8,
        252u8, 0x18u8, 254u8, 0x58u8, 0x2fu8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_gcm_ctext_and_tag: __SlateAlign16<[u8; 32]> = __SlateAlign16(
    [
        0x12u8, 0x0cu8, 0x5du8, 0x03u8, 0x32u8, 147u8, 0x13u8, 0x44u8, 0x06u8, 0x35u8,
        0x26u8, 157u8, 224u8, 234u8, 188u8, 226u8, 0x30u8, 169u8, 164u8, 0x15u8, 197u8,
        0x3du8, 179u8, 249u8, 0x30u8, 130u8, 223u8, 156u8, 216u8, 196u8, 0x3fu8, 0x2fu8,
    ],
);

#[unsafe(link_section = ".init.rodata")]
static fips_test_aes_ccm_ctext_and_tag: __SlateAlign16<[u8; 32]> = __SlateAlign16(
    [
        0x11u8, 142u8, 0x01u8, 203u8, 181u8, 0x22u8, 0x6du8, 180u8, 0x66u8, 152u8, 151u8,
        0x1du8, 0x35u8, 0x53u8, 0x78u8, 221u8, 209u8, 197u8, 255u8, 182u8, 144u8, 207u8,
        177u8, 242u8, 135u8, 153u8, 214u8, 0x1eu8, 213u8, 209u8, 237u8, 0x63u8,
    ],
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_crypto_aes_sbox_441: *mut () = core::ptr::addr_of!(aes_sbox.0)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_crypto_aes_inv_sbox_442: *mut () = core::ptr::addr_of!(aes_inv_sbox.0)
    as *mut ();

/// aes_enc_tab[i] contains MixColumn([SubByte(i), 0, 0, 0]).
#[unsafe(no_mangle)]
static aes_enc_tab: __SlateAlign64<[u32; 256]> = __SlateAlign64(
    [
        0xa56363c6u32, 0x847c7cf8u32, 0x997777eeu32, 0x8d7b7bf6u32, 0x0df2f2ffu32,
        0xbd6b6bd6u32, 0xb16f6fdeu32, 0x54c5c591u32, 0x50303060u32, 0x03010102u32,
        0xa96767ceu32, 0x7d2b2b56u32, 0x19fefee7u32, 0x62d7d7b5u32, 0xe6abab4du32,
        0x9a7676ecu32, 0x45caca8fu32, 0x9d82821fu32, 0x40c9c989u32, 0x877d7dfau32,
        0x15fafaefu32, 0xeb5959b2u32, 0xc947478eu32, 0x0bf0f0fbu32, 0xecadad41u32,
        0x67d4d4b3u32, 0xfda2a25fu32, 0xeaafaf45u32, 0xbf9c9c23u32, 0xf7a4a453u32,
        0x967272e4u32, 0x5bc0c09bu32, 0xc2b7b775u32, 0x1cfdfde1u32, 0xae93933du32,
        0x6a26264cu32, 0x5a36366cu32, 0x413f3f7eu32, 0x02f7f7f5u32, 0x4fcccc83u32,
        0x5c343468u32, 0xf4a5a551u32, 0x34e5e5d1u32, 0x08f1f1f9u32, 0x937171e2u32,
        0x73d8d8abu32, 0x53313162u32, 0x3f15152au32, 0x0c040408u32, 0x52c7c795u32,
        0x65232346u32, 0x5ec3c39du32, 0x28181830u32, 0xa1969637u32, 0x0f05050au32,
        0xb59a9a2fu32, 0x0907070eu32, 0x36121224u32, 0x9b80801bu32, 0x3de2e2dfu32,
        0x26ebebcdu32, 0x6927274eu32, 0xcdb2b27fu32, 0x9f7575eau32, 0x1b090912u32,
        0x9e83831du32, 0x742c2c58u32, 0x2e1a1a34u32, 0x2d1b1b36u32, 0xb26e6edcu32,
        0xee5a5ab4u32, 0xfba0a05bu32, 0xf65252a4u32, 0x4d3b3b76u32, 0x61d6d6b7u32,
        0xceb3b37du32, 0x7b292952u32, 0x3ee3e3ddu32, 0x712f2f5eu32, 0x97848413u32,
        0xf55353a6u32, 0x68d1d1b9u32, 0x00000000u32, 0x2cededc1u32, 0x60202040u32,
        0x1ffcfce3u32, 0xc8b1b179u32, 0xed5b5bb6u32, 0xbe6a6ad4u32, 0x46cbcb8du32,
        0xd9bebe67u32, 0x4b393972u32, 0xde4a4a94u32, 0xd44c4c98u32, 0xe85858b0u32,
        0x4acfcf85u32, 0x6bd0d0bbu32, 0x2aefefc5u32, 0xe5aaaa4fu32, 0x16fbfbedu32,
        0xc5434386u32, 0xd74d4d9au32, 0x55333366u32, 0x94858511u32, 0xcf45458au32,
        0x10f9f9e9u32, 0x06020204u32, 0x817f7ffeu32, 0xf05050a0u32, 0x443c3c78u32,
        0xba9f9f25u32, 0xe3a8a84bu32, 0xf35151a2u32, 0xfea3a35du32, 0xc0404080u32,
        0x8a8f8f05u32, 0xad92923fu32, 0xbc9d9d21u32, 0x48383870u32, 0x04f5f5f1u32,
        0xdfbcbc63u32, 0xc1b6b677u32, 0x75dadaafu32, 0x63212142u32, 0x30101020u32,
        0x1affffe5u32, 0x0ef3f3fdu32, 0x6dd2d2bfu32, 0x4ccdcd81u32, 0x140c0c18u32,
        0x35131326u32, 0x2fececc3u32, 0xe15f5fbeu32, 0xa2979735u32, 0xcc444488u32,
        0x3917172eu32, 0x57c4c493u32, 0xf2a7a755u32, 0x827e7efcu32, 0x473d3d7au32,
        0xac6464c8u32, 0xe75d5dbau32, 0x2b191932u32, 0x957373e6u32, 0xa06060c0u32,
        0x98818119u32, 0xd14f4f9eu32, 0x7fdcdca3u32, 0x66222244u32, 0x7e2a2a54u32,
        0xab90903bu32, 0x8388880bu32, 0xca46468cu32, 0x29eeeec7u32, 0xd3b8b86bu32,
        0x3c141428u32, 0x79dedea7u32, 0xe25e5ebcu32, 0x1d0b0b16u32, 0x76dbdbadu32,
        0x3be0e0dbu32, 0x56323264u32, 0x4e3a3a74u32, 0x1e0a0a14u32, 0xdb494992u32,
        0x0a06060cu32, 0x6c242448u32, 0xe45c5cb8u32, 0x5dc2c29fu32, 0x6ed3d3bdu32,
        0xefacac43u32, 0xa66262c4u32, 0xa8919139u32, 0xa4959531u32, 0x37e4e4d3u32,
        0x8b7979f2u32, 0x32e7e7d5u32, 0x43c8c88bu32, 0x5937376eu32, 0xb76d6ddau32,
        0x8c8d8d01u32, 0x64d5d5b1u32, 0xd24e4e9cu32, 0xe0a9a949u32, 0xb46c6cd8u32,
        0xfa5656acu32, 0x07f4f4f3u32, 0x25eaeacfu32, 0xaf6565cau32, 0x8e7a7af4u32,
        0xe9aeae47u32, 0x18080810u32, 0xd5baba6fu32, 0x887878f0u32, 0x6f25254au32,
        0x722e2e5cu32, 0x241c1c38u32, 0xf1a6a657u32, 0xc7b4b473u32, 0x51c6c697u32,
        0x23e8e8cbu32, 0x7cdddda1u32, 0x9c7474e8u32, 0x211f1f3eu32, 0xdd4b4b96u32,
        0xdcbdbd61u32, 0x868b8b0du32, 0x858a8a0fu32, 0x907070e0u32, 0x423e3e7cu32,
        0xc4b5b571u32, 0xaa6666ccu32, 0xd8484890u32, 0x05030306u32, 0x01f6f6f7u32,
        0x120e0e1cu32, 0xa36161c2u32, 0x5f35356au32, 0xf95757aeu32, 0xd0b9b969u32,
        0x91868617u32, 0x58c1c199u32, 0x271d1d3au32, 0xb99e9e27u32, 0x38e1e1d9u32,
        0x13f8f8ebu32, 0xb398982bu32, 0x33111122u32, 0xbb6969d2u32, 0x70d9d9a9u32,
        0x898e8e07u32, 0xa7949433u32, 0xb69b9b2du32, 0x221e1e3cu32, 0x92878715u32,
        0x20e9e9c9u32, 0x49cece87u32, 0xff5555aau32, 0x78282850u32, 0x7adfdfa5u32,
        0x8f8c8c03u32, 0xf8a1a159u32, 0x80898909u32, 0x170d0d1au32, 0xdabfbf65u32,
        0x31e6e6d7u32, 0xc6424284u32, 0xb86868d0u32, 0xc3414182u32, 0xb0999929u32,
        0x772d2d5au32, 0x110f0f1eu32, 0xcbb0b07bu32, 0xfc5454a8u32, 0xd6bbbb6du32,
        0x3a16162cu32,
    ],
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_enc_tab_443: *mut () = core::ptr::addr_of!(aes_enc_tab.0)
    as *mut ();

/// aes_dec_tab[i] contains InvMixColumn([InvSubByte(i), 0, 0, 0]).
#[unsafe(no_mangle)]
static aes_dec_tab: __SlateAlign64<[u32; 256]> = __SlateAlign64(
    [
        0x50a7f451u32, 0x5365417eu32, 0xc3a4171au32, 0x965e273au32, 0xcb6bab3bu32,
        0xf1459d1fu32, 0xab58faacu32, 0x9303e34bu32, 0x55fa3020u32, 0xf66d76adu32,
        0x9176cc88u32, 0x254c02f5u32, 0xfcd7e54fu32, 0xd7cb2ac5u32, 0x80443526u32,
        0x8fa362b5u32, 0x495ab1deu32, 0x671bba25u32, 0x980eea45u32, 0xe1c0fe5du32,
        0x02752fc3u32, 0x12f04c81u32, 0xa397468du32, 0xc6f9d36bu32, 0xe75f8f03u32,
        0x959c9215u32, 0xeb7a6dbfu32, 0xda595295u32, 0x2d83bed4u32, 0xd3217458u32,
        0x2969e049u32, 0x44c8c98eu32, 0x6a89c275u32, 0x78798ef4u32, 0x6b3e5899u32,
        0xdd71b927u32, 0xb64fe1beu32, 0x17ad88f0u32, 0x66ac20c9u32, 0xb43ace7du32,
        0x184adf63u32, 0x82311ae5u32, 0x60335197u32, 0x457f5362u32, 0xe07764b1u32,
        0x84ae6bbbu32, 0x1ca081feu32, 0x942b08f9u32, 0x58684870u32, 0x19fd458fu32,
        0x876cde94u32, 0xb7f87b52u32, 0x23d373abu32, 0xe2024b72u32, 0x578f1fe3u32,
        0x2aab5566u32, 0x0728ebb2u32, 0x03c2b52fu32, 0x9a7bc586u32, 0xa50837d3u32,
        0xf2872830u32, 0xb2a5bf23u32, 0xba6a0302u32, 0x5c8216edu32, 0x2b1ccf8au32,
        0x92b479a7u32, 0xf0f207f3u32, 0xa1e2694eu32, 0xcdf4da65u32, 0xd5be0506u32,
        0x1f6234d1u32, 0x8afea6c4u32, 0x9d532e34u32, 0xa055f3a2u32, 0x32e18a05u32,
        0x75ebf6a4u32, 0x39ec830bu32, 0xaaef6040u32, 0x069f715eu32, 0x51106ebdu32,
        0xf98a213eu32, 0x3d06dd96u32, 0xae053eddu32, 0x46bde64du32, 0xb58d5491u32,
        0x055dc471u32, 0x6fd40604u32, 0xff155060u32, 0x24fb9819u32, 0x97e9bdd6u32,
        0xcc434089u32, 0x779ed967u32, 0xbd42e8b0u32, 0x888b8907u32, 0x385b19e7u32,
        0xdbeec879u32, 0x470a7ca1u32, 0xe90f427cu32, 0xc91e84f8u32, 0x00000000u32,
        0x83868009u32, 0x48ed2b32u32, 0xac70111eu32, 0x4e725a6cu32, 0xfbff0efdu32,
        0x5638850fu32, 0x1ed5ae3du32, 0x27392d36u32, 0x64d90f0au32, 0x21a65c68u32,
        0xd1545b9bu32, 0x3a2e3624u32, 0xb1670a0cu32, 0x0fe75793u32, 0xd296eeb4u32,
        0x9e919b1bu32, 0x4fc5c080u32, 0xa220dc61u32, 0x694b775au32, 0x161a121cu32,
        0x0aba93e2u32, 0xe52aa0c0u32, 0x43e0223cu32, 0x1d171b12u32, 0x0b0d090eu32,
        0xadc78bf2u32, 0xb9a8b62du32, 0xc8a91e14u32, 0x8519f157u32, 0x4c0775afu32,
        0xbbdd99eeu32, 0xfd607fa3u32, 0x9f2601f7u32, 0xbcf5725cu32, 0xc53b6644u32,
        0x347efb5bu32, 0x7629438bu32, 0xdcc623cbu32, 0x68fcedb6u32, 0x63f1e4b8u32,
        0xcadc31d7u32, 0x10856342u32, 0x40229713u32, 0x2011c684u32, 0x7d244a85u32,
        0xf83dbbd2u32, 0x1132f9aeu32, 0x6da129c7u32, 0x4b2f9e1du32, 0xf330b2dcu32,
        0xec52860du32, 0xd0e3c177u32, 0x6c16b32bu32, 0x99b970a9u32, 0xfa489411u32,
        0x2264e947u32, 0xc48cfca8u32, 0x1a3ff0a0u32, 0xd82c7d56u32, 0xef903322u32,
        0xc74e4987u32, 0xc1d138d9u32, 0xfea2ca8cu32, 0x360bd498u32, 0xcf81f5a6u32,
        0x28de7aa5u32, 0x268eb7dau32, 0xa4bfad3fu32, 0xe49d3a2cu32, 0x0d927850u32,
        0x9bcc5f6au32, 0x62467e54u32, 0xc2138df6u32, 0xe8b8d890u32, 0x5ef7392eu32,
        0xf5afc382u32, 0xbe805d9fu32, 0x7c93d069u32, 0xa92dd56fu32, 0xb31225cfu32,
        0x3b99acc8u32, 0xa77d1810u32, 0x6e639ce8u32, 0x7bbb3bdbu32, 0x097826cdu32,
        0xf418596eu32, 0x01b79aecu32, 0xa89a4f83u32, 0x656e95e6u32, 0x7ee6ffaau32,
        0x08cfbc21u32, 0xe6e815efu32, 0xd99be7bau32, 0xce366f4au32, 0xd4099feau32,
        0xd67cb029u32, 0xafb2a431u32, 0x31233f2au32, 0x3094a5c6u32, 0xc066a235u32,
        0x37bc4e74u32, 0xa6ca82fcu32, 0xb0d090e0u32, 0x15d8a733u32, 0x4a9804f1u32,
        0xf7daec41u32, 0x0e50cd7fu32, 0x2ff69117u32, 0x8dd64d76u32, 0x4db0ef43u32,
        0x544daaccu32, 0xdf0496e4u32, 0xe3b5d19eu32, 0x1b886a4cu32, 0xb81f2cc1u32,
        0x7f516546u32, 0x04ea5e9du32, 0x5d358c01u32, 0x737487fau32, 0x2e410bfbu32,
        0x5a1d67b3u32, 0x52d2db92u32, 0x335610e9u32, 0x1347d66du32, 0x8c61d79au32,
        0x7a0ca137u32, 0x8e14f859u32, 0x893c13ebu32, 0xee27a9ceu32, 0x35c961b7u32,
        0xede51ce1u32, 0x3cb1477au32, 0x59dfd29cu32, 0x3f73f255u32, 0x79ce1418u32,
        0xbf37c773u32, 0xeacdf753u32, 0x5baafd5fu32, 0x146f3ddfu32, 0x86db4478u32,
        0x81f3afcau32, 0x3ec468b9u32, 0x2c342438u32, 0x5f40a3c2u32, 0x72c31d16u32,
        0x0c25e2bcu32, 0x8b493c28u32, 0x41950dffu32, 0x7101a839u32, 0xdeb30c08u32,
        0x9ce4b4d8u32, 0x90c15664u32, 0x6184cb7bu32, 0x70b632d5u32, 0x745c6c48u32,
        0x4257b8d0u32,
    ],
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_dec_tab_444: *mut () = core::ptr::addr_of!(aes_dec_tab.0)
    as *mut ();

/// Prefetch data into L1 cache.  @mem should be cacheline-aligned.
#[inline(always)]
fn aes_prefetch(mem: *const (), len: u64) {
    let mut i: u64 = 0;
    while i < len {
        unsafe {
            core::ptr::read_volatile(
                ((mem as *const u8).wrapping_offset(i as isize) as *const ())
                    as *const u8,
            )
        };
        i = i.wrapping_add(L1_CACHE_BYTES as u64);
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
}

fn mul_by_x(w: u32) -> u32 {
    let x: u32 = w & 0x7f7f7f7f;
    let y: u32 = w & 0x80808080;
    // multiply by polynomial 'x' (0b10) in GF(2^8)
    x << 1i32 ^ (y >> 7i32).wrapping_mul(0x1b)
}

fn mul_by_x2(w: u32) -> u32 {
    let x: u32 = w & 0x3f3f3f3f;
    let y: u32 = w & 0x80808080;
    let z: u32 = w & 0x40404040;
    // multiply by polynomial 'x^2' (0b100) in GF(2^8)
    x << 2i32 ^ (y >> 7i32).wrapping_mul(0x36) ^ (z >> 6i32).wrapping_mul(0x1b)
}

fn mix_columns(x: u32) -> u32 {
    // Perform the following matrix multiplication in GF(2^8)
    //
    // | 0x2 0x3 0x1 0x1 |   | x[0] |
    // | 0x1 0x2 0x3 0x1 |   | x[1] |
    // | 0x1 0x1 0x2 0x3 | x | x[2] |
    // | 0x3 0x1 0x1 0x2 |   | x[3] |
    let y: u32 = mul_by_x(x) ^ ror32(x, 16u32);
    y ^ ror32(x ^ y, 8u32)
}

fn inv_mix_columns(x: u32) -> u32 {
    // Perform the following matrix multiplication in GF(2^8)
    //
    // | 0xe 0xb 0xd 0x9 |   | x[0] |
    // | 0x9 0xe 0xb 0xd |   | x[1] |
    // | 0xd 0x9 0xe 0xb | x | x[2] |
    // | 0xb 0xd 0x9 0xe |   | x[3] |
    //
    // which can conveniently be reduced to
    //
    // | 0x2 0x3 0x1 0x1 |   | 0x5 0x0 0x4 0x0 |   | x[0] |
    // | 0x1 0x2 0x3 0x1 |   | 0x0 0x5 0x0 0x4 |   | x[1] |
    // | 0x1 0x1 0x2 0x3 | x | 0x4 0x0 0x5 0x0 | x | x[2] |
    // | 0x3 0x1 0x1 0x2 |   | 0x0 0x4 0x0 0x5 |   | x[3] |
    let y: u32 = mul_by_x2(x);
    mix_columns(x ^ y ^ ror32(y, 16u32))
}

fn subw(r#in: u32) -> u32 {
    ((aes_sbox.0[(r#in & 0xff) as usize] as i32)
        ^ (aes_sbox.0[(r#in >> 8i32 & 0xff) as usize] as i32) << 8i32
        ^ (aes_sbox.0[(r#in >> 16i32 & 0xff) as usize] as i32) << 16i32
        ^ (aes_sbox.0[(r#in >> 24i32 & 0xff) as usize] as i32) << 24i32) as u32
}

fn aes_expandkey_generic(
    rndkeys: *mut u32,
    inv_rndkeys: *mut u32,
    in_key: *const u8,
    key_len: i32,
) {
    let kwords: u32 = ((key_len as u64) / (core::mem::size_of::<u32>() as u64)) as u32;
    let mut rc: u32 = 0;
    let mut i: u32 = 0;
    let mut j: u32 = 0;
    i = 0;
    while i < kwords {
        unsafe {
            *rndkeys.wrapping_offset(i as isize) = get_unaligned_le32(
                in_key
                    .wrapping_offset(
                        (i as u64).wrapping_mul(core::mem::size_of::<u32>() as u64)
                            as isize,
                    ) as *const (),
            );
        }
        i = i.wrapping_add(1);
    }
    i = 0;
    rc = 1;
    while i < 10 {
        let rki: *mut u32 = rndkeys.wrapping_offset(i.wrapping_mul(kwords) as isize);
        let rko: *mut u32 = rki.wrapping_offset(kwords as isize);
        unsafe {
            *rko.wrapping_offset(0 as isize) = ror32(
                subw(*rki.wrapping_offset(kwords.wrapping_sub(1) as isize)),
                8u32,
            ) ^ rc ^ *rki.wrapping_offset(0 as isize);
            *rko.wrapping_offset(1 as isize) = *rko.wrapping_offset(0 as isize)
                ^ *rki.wrapping_offset(1 as isize);
            *rko.wrapping_offset(2 as isize) = *rko.wrapping_offset(1 as isize)
                ^ *rki.wrapping_offset(2 as isize);
            *rko.wrapping_offset(3 as isize) = *rko.wrapping_offset(2 as isize)
                ^ *rki.wrapping_offset(3 as isize);
        }
        if key_len == AES_KEYSIZE_192 {
            if i >= 7 {
                break;
            }
            unsafe {
                *rko.wrapping_offset(4 as isize) = *rko.wrapping_offset(3 as isize)
                    ^ *rki.wrapping_offset(4 as isize);
                *rko.wrapping_offset(5 as isize) = *rko.wrapping_offset(4 as isize)
                    ^ *rki.wrapping_offset(5 as isize);
            }
        } else {
            if key_len == AES_KEYSIZE_256 {
                if i >= 6 {
                    break;
                }
                unsafe {
                    *rko.wrapping_offset(4 as isize) = subw(
                        *rko.wrapping_offset(3 as isize),
                    ) ^ *rki.wrapping_offset(4 as isize);
                    *rko.wrapping_offset(5 as isize) = *rko.wrapping_offset(4 as isize)
                        ^ *rki.wrapping_offset(5 as isize);
                    *rko.wrapping_offset(6 as isize) = *rko.wrapping_offset(5 as isize)
                        ^ *rki.wrapping_offset(6 as isize);
                    *rko.wrapping_offset(7 as isize) = *rko.wrapping_offset(6 as isize)
                        ^ *rki.wrapping_offset(7 as isize);
                }
            }
        }
        i = i.wrapping_add(1);
        rc = mul_by_x(rc);
    }
    // Generate the decryption keys for the Equivalent Inverse Cipher.
    // This involves reversing the order of the round keys, and applying
    // the Inverse Mix Columns transformation to all but the first and
    // the last one.
    if !::slate_support::opaque_is_null(inv_rndkeys) {
        unsafe {
            *inv_rndkeys.wrapping_offset(0 as isize) = *rndkeys
                .wrapping_offset(key_len.wrapping_add(24) as isize);
            *inv_rndkeys.wrapping_offset(1 as isize) = *rndkeys
                .wrapping_offset(key_len.wrapping_add(25) as isize);
            *inv_rndkeys.wrapping_offset(2 as isize) = *rndkeys
                .wrapping_offset(key_len.wrapping_add(26) as isize);
            *inv_rndkeys.wrapping_offset(3 as isize) = *rndkeys
                .wrapping_offset(key_len.wrapping_add(27) as isize);
        }
        i = 4;
        j = key_len.wrapping_add(20) as u32;
        while j > 0 {
            unsafe {
                *inv_rndkeys.wrapping_offset(i as isize) = inv_mix_columns(
                    *rndkeys.wrapping_offset(j as isize),
                );
                *inv_rndkeys.wrapping_offset(i.wrapping_add(1) as isize) = inv_mix_columns(
                    *rndkeys.wrapping_offset(j.wrapping_add(1) as isize),
                );
                *inv_rndkeys.wrapping_offset(i.wrapping_add(2) as isize) = inv_mix_columns(
                    *rndkeys.wrapping_offset(j.wrapping_add(2) as isize),
                );
                *inv_rndkeys.wrapping_offset(i.wrapping_add(3) as isize) = inv_mix_columns(
                    *rndkeys.wrapping_offset(j.wrapping_add(3) as isize),
                );
            }
            i = i.wrapping_add(4);
            j = j.wrapping_sub(4);
        }
        unsafe {
            *inv_rndkeys.wrapping_offset(i as isize) = *rndkeys
                .wrapping_offset(0 as isize);
            *inv_rndkeys.wrapping_offset(i.wrapping_add(1) as isize) = *rndkeys
                .wrapping_offset(1 as isize);
            *inv_rndkeys.wrapping_offset(i.wrapping_add(2) as isize) = *rndkeys
                .wrapping_offset(2 as isize);
            *inv_rndkeys.wrapping_offset(i.wrapping_add(3) as isize) = *rndkeys
                .wrapping_offset(3 as isize);
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_expandkey")]
extern "C" fn aes_expandkey(
    ctx: *mut crypto_aes_ctx,
    in_key: *const u8,
    key_len: u32,
) -> i32 {
    if aes_check_keylen(key_len as u64) != 0 {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*ctx).key_length = key_len;
    }
    unsafe {
        aes_expandkey_generic(
            (*ctx).key_enc.as_mut_ptr(),
            (*ctx).key_dec.as_mut_ptr(),
            in_key,
            key_len as i32,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_expandkey_445: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut crypto_aes_ctx, *const u8, u32) -> i32>, *mut ()>(
        Some(aes_expandkey),
    )
};

#[inline(always)]
fn enc_quarterround(w: &[u32], i: i32, rk: u32) -> u32 {
    rk ^ aes_enc_tab.0[(w[i as usize] as u8) as usize]
        ^ rol32(
            aes_enc_tab.0[((w[(i.wrapping_add(1) % 4) as usize] >> 8i32) as u8)
                as usize],
            8u32,
        )
        ^ rol32(
            aes_enc_tab.0[((w[(i.wrapping_add(2) % 4) as usize] >> 16i32) as u8)
                as usize],
            16u32,
        )
        ^ rol32(
            aes_enc_tab.0[((w[(i.wrapping_add(3) % 4) as usize] >> 24i32) as u8)
                as usize],
            24u32,
        )
}

#[inline(always)]
fn enclast_quarterround(w: &[u32], i: i32, rk: u32) -> u32 {
    rk ^ (aes_enc_tab.0[(w[i as usize] as u8) as usize] & 0x0000ff00) >> 8i32
        ^ aes_enc_tab.0[((w[(i.wrapping_add(1) % 4) as usize] >> 8i32) as u8) as usize]
            & 0x0000ff00
        ^ (aes_enc_tab.0[((w[(i.wrapping_add(2) % 4) as usize] >> 16i32) as u8) as usize]
            & 0x0000ff00) << 8i32
        ^ (aes_enc_tab.0[((w[(i.wrapping_add(3) % 4) as usize] >> 24i32) as u8) as usize]
            & 0x0000ff00) << 16i32
}

fn aes_encrypt_generic(
    rndkeys: *const u32,
    nrounds: i32,
    out: *mut u8,
    r#in: *const u8,
) {
    let mut rkp: *const u32 = rndkeys;
    let mut n: i32 = nrounds.wrapping_sub(1);
    let mut w: __SlateAlign16<[u32; 4]> = __SlateAlign16([0u32; 4]);
    let __v0: u32 = get_unaligned_le32(r#in.wrapping_offset(0 as isize) as *const ());
    let __v1: *const u32 = rkp;
    rkp = __v1.wrapping_offset(1 as isize);
    w.0[0] = __v0 ^ unsafe { *__v1 };
    let __v2: u32 = get_unaligned_le32(r#in.wrapping_offset(4 as isize) as *const ());
    let __v3: *const u32 = rkp;
    rkp = __v3.wrapping_offset(1 as isize);
    w.0[1] = __v2 ^ unsafe { *__v3 };
    let __v4: u32 = get_unaligned_le32(r#in.wrapping_offset(8 as isize) as *const ());
    let __v5: *const u32 = rkp;
    rkp = __v5.wrapping_offset(1 as isize);
    w.0[2] = __v4 ^ unsafe { *__v5 };
    let __v6: u32 = get_unaligned_le32(r#in.wrapping_offset(12 as isize) as *const ());
    let __v7: *const u32 = rkp;
    rkp = __v7.wrapping_offset(1 as isize);
    w.0[3] = __v6 ^ unsafe { *__v7 };
    // Prefetch the table before doing data and key-dependent loads from it.
    //
    // This is intended only as a basic constant-time hardening measure that
    // avoids interfering with performance too much.  Its effectiveness is
    // not guaranteed.  For proper constant-time AES, a CPU that supports
    // AES instructions should be used instead.
    aes_prefetch(
        core::ptr::addr_of!(aes_enc_tab.0) as *const (),
        core::mem::size_of::<[u32; 256]>() as u64,
    );
    loop {
        let __v8: *const u32 = rkp;
        rkp = __v8.wrapping_offset(1 as isize);
        let w0: u32 = {
            let __t0 = unsafe { *__v8 };
            enc_quarterround(w.0.as_slice(), 0i32, __t0)
        };
        let __v9: *const u32 = rkp;
        rkp = __v9.wrapping_offset(1 as isize);
        let w1: u32 = {
            let __t1 = unsafe { *__v9 };
            enc_quarterround(w.0.as_slice(), 1i32, __t1)
        };
        let __v10: *const u32 = rkp;
        rkp = __v10.wrapping_offset(1 as isize);
        let w2: u32 = {
            let __t2 = unsafe { *__v10 };
            enc_quarterround(w.0.as_slice(), 2i32, __t2)
        };
        let __v11: *const u32 = rkp;
        rkp = __v11.wrapping_offset(1 as isize);
        let w3: u32 = {
            let __t3 = unsafe { *__v11 };
            enc_quarterround(w.0.as_slice(), 3i32, __t3)
        };
        w.0[0] = w0;
        w.0[1] = w1;
        w.0[2] = w2;
        w.0[3] = w3;
        let __v13: i32 = n.wrapping_sub(1);
        n = __v13;
        if __v13 == 0 {
            break;
        }
    }
    let __v14: *const u32 = rkp;
    rkp = __v14.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t4 = unsafe { *__v14 };
            enclast_quarterround(w.0.as_slice(), 0i32, __t4)
        },
        out.wrapping_offset(0 as isize) as *mut (),
    );
    let __v15: *const u32 = rkp;
    rkp = __v15.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t5 = unsafe { *__v15 };
            enclast_quarterround(w.0.as_slice(), 1i32, __t5)
        },
        out.wrapping_offset(4 as isize) as *mut (),
    );
    let __v16: *const u32 = rkp;
    rkp = __v16.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t6 = unsafe { *__v16 };
            enclast_quarterround(w.0.as_slice(), 2i32, __t6)
        },
        out.wrapping_offset(8 as isize) as *mut (),
    );
    let __v17: *const u32 = rkp;
    rkp = __v17.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t7 = unsafe { *__v17 };
            enclast_quarterround(w.0.as_slice(), 3i32, __t7)
        },
        out.wrapping_offset(12 as isize) as *mut (),
    );
}

#[inline(always)]
fn dec_quarterround(w: &[u32], i: i32, rk: u32) -> u32 {
    rk ^ aes_dec_tab.0[(w[i as usize] as u8) as usize]
        ^ rol32(
            aes_dec_tab.0[((w[(i.wrapping_add(3) % 4) as usize] >> 8i32) as u8)
                as usize],
            8u32,
        )
        ^ rol32(
            aes_dec_tab.0[((w[(i.wrapping_add(2) % 4) as usize] >> 16i32) as u8)
                as usize],
            16u32,
        )
        ^ rol32(
            aes_dec_tab.0[((w[(i.wrapping_add(1) % 4) as usize] >> 24i32) as u8)
                as usize],
            24u32,
        )
}

core::arch::global_asm!(
    ".globl crypto_aes_sbox\n.set crypto_aes_sbox, {0}",
    sym aes_sbox,
);

core::arch::global_asm!(
    ".globl crypto_aes_inv_sbox\n.set crypto_aes_inv_sbox, {0}",
    sym aes_inv_sbox,
);

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_crypto_aes_sbox: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad crypto_aes_sbox ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_crypto_aes_inv_sbox: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad crypto_aes_inv_sbox ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_enc_tab: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_dec_tab: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_expandkey: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_preparekey: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_prepareenckey: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_encrypt: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_decrypt: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cmac_preparekey: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_xcbcmac_preparekey: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cmac_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cmac_final: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cbcmac_update: ; .asciz \"GPL\" ; .ascii \"CRYPTO_INTERNAL\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cbcmac_final: ; .asciz \"GPL\" ; .ascii \"CRYPTO_INTERNAL\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ecb_encrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ecb_decrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cbc_encrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cbc_decrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cbc_cts_encrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_cbc_cts_decrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ctr: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_xctr: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_preparekey: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_init: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_auth_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_encrypt_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {24} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_decrypt_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_encrypt_final: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_decrypt_final: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_encrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_gcm_decrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_preparekey: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {30} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_init: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {31} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_auth_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {32} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_encrypt_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {33} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_decrypt_update: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {34} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_encrypt_final: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {35} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_decrypt_final: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {36} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_encrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {37} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_aes_ccm_decrypt: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {38} ; .previous\n.section\t\".initcall4.init\", \"a\"\t\t\n__initcall__kmod_libaes__531_2138_aes_mod_init4:\t\t\t\n.long\t{39} - .\t\n.previous\t\t\t\t\t\n",
    sym aes_enc_tab,
    sym aes_dec_tab,
    sym aes_expandkey,
    sym aes_preparekey,
    sym aes_prepareenckey,
    sym aes_encrypt,
    sym aes_decrypt,
    sym aes_cmac_preparekey,
    sym aes_xcbcmac_preparekey,
    sym aes_cmac_update,
    sym aes_cmac_final,
    sym aes_cbcmac_update,
    sym aes_cbcmac_final,
    sym aes_ecb_encrypt,
    sym aes_ecb_decrypt,
    sym aes_cbc_encrypt,
    sym aes_cbc_decrypt,
    sym aes_cbc_cts_encrypt,
    sym aes_cbc_cts_decrypt,
    sym aes_ctr,
    sym aes_xctr,
    sym aes_gcm_preparekey,
    sym aes_gcm_init,
    sym aes_gcm_auth_update,
    sym aes_gcm_encrypt_update,
    sym aes_gcm_decrypt_update,
    sym aes_gcm_encrypt_final,
    sym aes_gcm_decrypt_final,
    sym aes_gcm_encrypt,
    sym aes_gcm_decrypt,
    sym aes_ccm_preparekey,
    sym aes_ccm_init,
    sym aes_ccm_auth_update,
    sym aes_ccm_encrypt_update,
    sym aes_ccm_decrypt_update,
    sym aes_ccm_encrypt_final,
    sym aes_ccm_decrypt_final,
    sym aes_ccm_encrypt,
    sym aes_ccm_decrypt,
    sym aes_mod_init,
    options(att_syntax),
);

#[inline(always)]
fn declast_quarterround(w: &[u32], i: i32, rk: u32) -> u32 {
    rk ^ (aes_inv_sbox.0[(w[i as usize] as u8) as usize] as u32)
        ^ (aes_inv_sbox.0[((w[(i.wrapping_add(3) % 4) as usize] >> 8i32) as u8) as usize]
            as u32) << 8i32
        ^ (aes_inv_sbox.0[((w[(i.wrapping_add(2) % 4) as usize] >> 16i32) as u8)
            as usize] as u32) << 16i32
        ^ (aes_inv_sbox.0[((w[(i.wrapping_add(1) % 4) as usize] >> 24i32) as u8)
            as usize] as u32) << 24i32
}

fn aes_decrypt_generic(
    inv_rndkeys: *const u32,
    nrounds: i32,
    out: *mut u8,
    r#in: *const u8,
) {
    let mut rkp: *const u32 = inv_rndkeys;
    let mut n: i32 = nrounds.wrapping_sub(1);
    let mut w: __SlateAlign16<[u32; 4]> = __SlateAlign16([0u32; 4]);
    let __v0: u32 = get_unaligned_le32(r#in.wrapping_offset(0 as isize) as *const ());
    let __v1: *const u32 = rkp;
    rkp = __v1.wrapping_offset(1 as isize);
    w.0[0] = __v0 ^ unsafe { *__v1 };
    let __v2: u32 = get_unaligned_le32(r#in.wrapping_offset(4 as isize) as *const ());
    let __v3: *const u32 = rkp;
    rkp = __v3.wrapping_offset(1 as isize);
    w.0[1] = __v2 ^ unsafe { *__v3 };
    let __v4: u32 = get_unaligned_le32(r#in.wrapping_offset(8 as isize) as *const ());
    let __v5: *const u32 = rkp;
    rkp = __v5.wrapping_offset(1 as isize);
    w.0[2] = __v4 ^ unsafe { *__v5 };
    let __v6: u32 = get_unaligned_le32(r#in.wrapping_offset(12 as isize) as *const ());
    let __v7: *const u32 = rkp;
    rkp = __v7.wrapping_offset(1 as isize);
    w.0[3] = __v6 ^ unsafe { *__v7 };
    aes_prefetch(
        core::ptr::addr_of!(aes_dec_tab.0) as *const (),
        core::mem::size_of::<[u32; 256]>() as u64,
    );
    loop {
        let __v8: *const u32 = rkp;
        rkp = __v8.wrapping_offset(1 as isize);
        let w0: u32 = {
            let __t0 = unsafe { *__v8 };
            dec_quarterround(w.0.as_slice(), 0i32, __t0)
        };
        let __v9: *const u32 = rkp;
        rkp = __v9.wrapping_offset(1 as isize);
        let w1: u32 = {
            let __t1 = unsafe { *__v9 };
            dec_quarterround(w.0.as_slice(), 1i32, __t1)
        };
        let __v10: *const u32 = rkp;
        rkp = __v10.wrapping_offset(1 as isize);
        let w2: u32 = {
            let __t2 = unsafe { *__v10 };
            dec_quarterround(w.0.as_slice(), 2i32, __t2)
        };
        let __v11: *const u32 = rkp;
        rkp = __v11.wrapping_offset(1 as isize);
        let w3: u32 = {
            let __t3 = unsafe { *__v11 };
            dec_quarterround(w.0.as_slice(), 3i32, __t3)
        };
        w.0[0] = w0;
        w.0[1] = w1;
        w.0[2] = w2;
        w.0[3] = w3;
        let __v13: i32 = n.wrapping_sub(1);
        n = __v13;
        if __v13 == 0 {
            break;
        }
    }
    aes_prefetch(
        core::ptr::addr_of!(aes_inv_sbox.0) as *const (),
        core::mem::size_of::<[u8; 256]>() as u64,
    );
    let __v14: *const u32 = rkp;
    rkp = __v14.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t4 = unsafe { *__v14 };
            declast_quarterround(w.0.as_slice(), 0i32, __t4)
        },
        out.wrapping_offset(0 as isize) as *mut (),
    );
    let __v15: *const u32 = rkp;
    rkp = __v15.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t5 = unsafe { *__v15 };
            declast_quarterround(w.0.as_slice(), 1i32, __t5)
        },
        out.wrapping_offset(4 as isize) as *mut (),
    );
    let __v16: *const u32 = rkp;
    rkp = __v16.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t6 = unsafe { *__v16 };
            declast_quarterround(w.0.as_slice(), 2i32, __t6)
        },
        out.wrapping_offset(8 as isize) as *mut (),
    );
    let __v17: *const u32 = rkp;
    rkp = __v17.wrapping_offset(1 as isize);
    put_unaligned_le32(
        {
            let __t7 = unsafe { *__v17 };
            declast_quarterround(w.0.as_slice(), 3i32, __t7)
        },
        out.wrapping_offset(12 as isize) as *mut (),
    );
}

#[unsafe(link_section = ".data..ro_after_init")]
static mut have_aes: static_key_false = static_key_false {
    key: {
        let mut __t0: static_key = unsafe { core::mem::zeroed() };
        __t0.enabled = __SlateRecord_types_h_188 {
            counter: 0i32,
        };
        __t0.__slate_anon_1 = __SlateRecord_jump_label_h_95 {
            r#type: 0u64,
        };
        __t0
    },
};

fn aes_preparekey_arch(
    k: *mut aes_enckey_arch,
    inv_k: *mut aes_invkey_arch,
    in_key: *const u8,
    key_len: i32,
    nrounds: i32,
) {
    let rndkeys: *mut u32 = unsafe { (*k).rndkeys.as_mut_ptr() };
    let inv_rndkeys: *mut u32 = if !::slate_support::opaque_is_null(inv_k) {
        unsafe { (*inv_k).inv_rndkeys.as_mut_ptr() }
    } else {
        core::ptr::null_mut::<u32>()
    };
    let mut __v0: i64;
    let mut branch: bool = false;
    branch = !arch_static_branch_jump__const5(
        unsafe { core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(have_aes)).key) },
        true,
    );
    __v0 = branch as i64;
    if __v0 != 0 && key_len != AES_KEYSIZE_192 && unsafe { irq_fpu_usable() } {
        kernel_fpu_begin();
        if key_len == AES_KEYSIZE_128 {
            unsafe { aes128_expandkey_aesni(rndkeys, inv_rndkeys, in_key) };
        } else {
            unsafe { aes256_expandkey_aesni(rndkeys, inv_rndkeys, in_key) };
        }
        unsafe { kernel_fpu_end() };
    } else {
        aes_expandkey_generic(rndkeys, inv_rndkeys, in_key, key_len);
    }
}

fn aes_encrypt_arch(key: *const aes_enckey, out: *mut u8, r#in: *const u8) {
    let mut __v0: i64;
    let mut branch: bool = false;
    branch = !arch_static_branch_jump__const5(
        unsafe { core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(have_aes)).key) },
        true,
    );
    __v0 = branch as i64;
    if __v0 != 0 && unsafe { irq_fpu_usable() } {
        kernel_fpu_begin();
        unsafe {
            aes_encrypt_aesni(
                (*key).k.rndkeys.as_ptr(),
                (*key).nrounds as i32,
                out,
                r#in,
            )
        };
        unsafe { kernel_fpu_end() };
    } else {
        unsafe {
            aes_encrypt_generic(
                (*key).k.rndkeys.as_ptr(),
                (*key).nrounds as i32,
                out,
                r#in,
            )
        };
    }
}

fn aes_decrypt_arch(key: *const aes_key, out: *mut u8, r#in: *const u8) {
    let mut __v0: i64;
    let mut branch: bool = false;
    branch = !arch_static_branch_jump__const5(
        unsafe { core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(have_aes)).key) },
        true,
    );
    __v0 = branch as i64;
    if __v0 != 0 && unsafe { irq_fpu_usable() } {
        kernel_fpu_begin();
        unsafe {
            aes_decrypt_aesni(
                (*key).inv_k.inv_rndkeys.as_ptr(),
                (*key).__slate_anon_0.nrounds as i32,
                out,
                r#in,
            )
        };
        unsafe { kernel_fpu_end() };
    } else {
        unsafe {
            aes_decrypt_generic(
                (*key).inv_k.inv_rndkeys.as_ptr(),
                (*key).__slate_anon_0.nrounds as i32,
                out,
                r#in,
            )
        };
    }
}

fn aes_mod_init_arch() {
    if boot_cpu_has!(4i32.wrapping_mul(32i32).wrapping_add(25)) != 0 {
        static_branch_enable!(core::ptr::addr_of_mut!(have_aes));
    }
}

// Note: the aes_prepare*key_* names reflect the fact that the implementation
// might not actually expand the key.  (The s390 code for example doesn't.)
// Where the key is expanded we use the more specific names aes_expandkey_*.
//
// aes_preparekey_arch() is passed an optional pointer 'inv_k' which points to
// the area to store the prepared decryption key.  It will be NULL if the user
// is requesting encryption-only.  aes_preparekey_arch() is also passed a valid
// 'key_len' and 'nrounds', corresponding to AES-128, AES-192, or AES-256.
//
// An arch-specific implementation of AES is available.  Include it.
// $(SRCARCH)/aes.h
fn __aes_preparekey(
    enc_key: *mut aes_enckey,
    inv_k: *mut aes_invkey_arch,
    in_key: *const u8,
    key_len: u64,
) -> i32 {
    if aes_check_keylen(key_len) != 0 {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*enc_key).len = key_len as u32;
        (*enc_key).nrounds = 6u64.wrapping_add(key_len / 4) as u32;
    }
    unsafe {
        aes_preparekey_arch(
            core::ptr::addr_of_mut!((*enc_key).k),
            inv_k,
            in_key,
            key_len as i32,
            (*enc_key).nrounds as i32,
        )
    };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_preparekey")]
extern "C" fn aes_preparekey(key: *mut aes_key, in_key: *const u8, key_len: u64) -> i32 {
    __aes_preparekey(
        key as *mut aes_enckey,
        unsafe { core::ptr::addr_of_mut!((*key).inv_k) },
        in_key,
        key_len,
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_preparekey_446: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_key, *const u8, u64) -> i32>, *mut ()>(
        Some(aes_preparekey),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_prepareenckey")]
extern "C" fn aes_prepareenckey(
    key: *mut aes_enckey,
    in_key: *const u8,
    key_len: u64,
) -> i32 {
    __aes_preparekey(key, core::ptr::null_mut::<aes_invkey_arch>(), in_key, key_len)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_prepareenckey_447: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_enckey, *const u8, u64) -> i32>, *mut ()>(
        Some(aes_prepareenckey),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_encrypt")]
extern "C" fn aes_encrypt(key: __SlateRecord_aes_h_363, out: *mut u8, r#in: *const u8) {
    aes_encrypt_arch(unsafe { key.enc_key }, out, r#in);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_encrypt_448: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(__SlateRecord_aes_h_363, *mut u8, *const u8)>, *mut ()>(
        Some(aes_encrypt),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_decrypt")]
extern "C" fn aes_decrypt(key: *const aes_key, out: *mut u8, r#in: *const u8) {
    aes_decrypt_arch(key, out, r#in);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_decrypt_449: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const aes_key, *mut u8, *const u8)>, *mut ()>(
        Some(aes_decrypt),
    )
};

// FIPS cryptographic algorithm self-test for "bare" AES
fn aes_cbcmac_blocks_arch(
    h: *mut u8,
    key: *const aes_enckey,
    data: *const u8,
    nblocks: u64,
    enc_before: bool,
    enc_after: bool,
) -> bool {
    false
}

/// This assumes nblocks >= 1.
fn aes_cbcmac_blocks(
    h: *mut u8,
    key: *const aes_enckey,
    mut data: *const u8,
    mut nblocks: u64,
    enc_before: bool,
    enc_after: bool,
) {
    if aes_cbcmac_blocks_arch(h, key, data, nblocks, enc_before, enc_after) {
        return;
    }
    if enc_before {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: key,
            },
            h,
            h as *const u8,
        );
    }
    while nblocks > 1 {
        crypto_xor(h, data, AES_BLOCK_SIZE as u32);
        data = data.wrapping_offset(AES_BLOCK_SIZE as isize);
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: key,
            },
            h,
            h as *const u8,
        );
        nblocks = nblocks.wrapping_sub(1);
    }
    crypto_xor(h, data, AES_BLOCK_SIZE as u32);
    if enc_after {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: key,
            },
            h,
            h as *const u8,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cmac_preparekey_450: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_cmac_key, *const u8, u64) -> i32>, *mut ()>(
        Some(aes_cmac_preparekey),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_xcbcmac_preparekey")]
extern "C" fn aes_xcbcmac_preparekey(key: *mut aes_cmac_key, in_key: *const u8) {
    let mut new_aes_key: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    static_assert!();
    aes_prepareenckey(
        unsafe { core::ptr::addr_of_mut!((*key).aes) },
        in_key,
        AES_BLOCK_SIZE as u64,
    );
    aes_encrypt(
        __SlateRecord_aes_h_363 {
            enc_key: unsafe { core::ptr::addr_of_mut!((*key).aes) as *const aes_enckey },
        },
        new_aes_key.0.as_mut_ptr(),
        core::ptr::addr_of!(constants.0[0]) as *const u8,
    );
    aes_encrypt(
        __SlateRecord_aes_h_363 {
            enc_key: unsafe { core::ptr::addr_of_mut!((*key).aes) as *const aes_enckey },
        },
        unsafe {
            (*(*key).k_final.as_mut_ptr().wrapping_offset(0 as isize)).b.as_mut_ptr()
        },
        core::ptr::addr_of!(constants.0[1]) as *const u8,
    );
    aes_encrypt(
        __SlateRecord_aes_h_363 {
            enc_key: unsafe { core::ptr::addr_of_mut!((*key).aes) as *const aes_enckey },
        },
        unsafe {
            (*(*key).k_final.as_mut_ptr().wrapping_offset(1 as isize)).b.as_mut_ptr()
        },
        core::ptr::addr_of!(constants.0[2]) as *const u8,
    );
    aes_prepareenckey(
        unsafe { core::ptr::addr_of_mut!((*key).aes) },
        new_aes_key.0.as_mut_ptr() as *const u8,
        AES_BLOCK_SIZE as u64,
    );
    memzero_explicit(new_aes_key.0.as_mut_ptr() as *mut (), AES_BLOCK_SIZE as u64);
}

static constants: __SlateAlign16<[[u8; 16]; 3]> = __SlateAlign16(
    [
        {
            let mut __t0: [u8; 16] = unsafe { core::mem::zeroed() };
            let __t1 = 0x1u8;
            let mut __t2: usize = 0;
            while __t2 <= 15 {
                __t0[__t2] = __t1;
                __t2 += 1;
            }
            __t0
        },
        {
            let mut __t3: [u8; 16] = unsafe { core::mem::zeroed() };
            let __t4 = 0x2u8;
            let mut __t5: usize = 0;
            while __t5 <= 15 {
                __t3[__t5] = __t4;
                __t5 += 1;
            }
            __t3
        },
        {
            let mut __t6: [u8; 16] = unsafe { core::mem::zeroed() };
            let __t7 = 0x3u8;
            let mut __t8: usize = 0;
            while __t8 <= 15 {
                __t6[__t8] = __t7;
                __t8 += 1;
            }
            __t6
        },
    ],
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_xcbcmac_preparekey_451: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_cmac_key, *const u8)>, *mut ()>(
        Some(aes_xcbcmac_preparekey),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cmac_update_455: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_cmac_ctx, *const u8, u64)>, *mut ()>(
        Some(aes_cmac_update),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cmac_final")]
extern "C" fn aes_cmac_final(ctx: *mut aes_cmac_ctx, out: *mut u8) {
    if (unsafe { (*ctx).partial_len }) == (AES_BLOCK_SIZE as u64) {
        // Final block is a full block.  Use k_final[0].
        unsafe {
            crypto_xor(
                (*ctx).h.as_mut_ptr(),
                (*(*(*ctx).key).k_final.as_ptr().wrapping_offset(0 as isize)).b.as_ptr(),
                AES_BLOCK_SIZE as u32,
            )
        };
    } else {
        // Final block is a partial block.  Pad, and use k_final[1].
        unsafe {
            *(*ctx).h.as_mut_ptr().wrapping_offset((*ctx).partial_len as isize) = ((*(*ctx).h
                .as_mut_ptr()
                .wrapping_offset((*ctx).partial_len as isize) as i32) ^ 0x80) as u8;
        }
        unsafe {
            crypto_xor(
                (*ctx).h.as_mut_ptr(),
                (*(*(*ctx).key).k_final.as_ptr().wrapping_offset(1 as isize)).b.as_ptr(),
                AES_BLOCK_SIZE as u32,
            )
        };
    }
    aes_encrypt(
        __SlateRecord_aes_h_363 {
            enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
        },
        out,
        unsafe { (*ctx).h.as_mut_ptr() as *const u8 },
    );
    memzero_explicit(ctx as *mut (), core::mem::size_of::<aes_cmac_ctx>() as u64);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cmac_final_456: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_cmac_ctx, *mut u8)>, *mut ()>(
        Some(aes_cmac_final),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cbcmac_update_460: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_cbcmac_ctx, *const u8, u64)>, *mut ()>(
        Some(aes_cbcmac_update),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cbcmac_final")]
extern "C" fn aes_cbcmac_final(ctx: *mut aes_cbcmac_ctx, out: *mut u8) {
    if (unsafe { (*ctx).partial_len }) != 0 {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: unsafe { (*ctx).key },
            },
            out,
            unsafe { (*ctx).h.as_mut_ptr() as *const u8 },
        );
    } else {
        unsafe {
            memcpy(
                out as *mut (),
                (*ctx).h.as_mut_ptr() as *const (),
                AES_BLOCK_SIZE as u64,
            )
        };
    }
    memzero_explicit(ctx as *mut (), core::mem::size_of::<aes_cbcmac_ctx>() as u64);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cbcmac_final_461: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_cbcmac_ctx, *mut u8)>, *mut ()>(
        Some(aes_cbcmac_final),
    )
};

// FIPS cryptographic algorithm self-test for AES-CMAC
/// Hooks for optimized AES-ECB implementations, overridable by the architecture.
/// They are called with len > 0 && len % AES_BLOCK_SIZE == 0.  Returning false
/// causes the fallback implementation to be used instead.
fn aes_ecb_encrypt_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    key: *const aes_enckey,
) -> bool {
    false
}

fn aes_ecb_decrypt_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    key: *const aes_key,
) -> bool {
    false
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ecb_encrypt")]
extern "C" fn aes_ecb_encrypt(
    dst: *mut u8,
    src: *const u8,
    mut len: u64,
    key: __SlateRecord_aes_h_363,
) {
    let mut __v0: i64;
    let __ret_warn_on: i32 = (len % (AES_BLOCK_SIZE as u64) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "462: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 462b - ., 3; .popsection\n# {0}",
                const 462i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ecb_encrypt_1,
                sym __slate_asm_string_aes_ecb_encrypt_2,
                const 782i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "463: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 463b - ., 4; .popsection\n# {0}",
                const 463i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        len = round_down!(len, AES_BLOCK_SIZE);
    }
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    if likely!(aes_ecb_encrypt_arch(dst, src, len, unsafe { key.enc_key })) != 0 {
        return;
    }
    let mut i: u64 = 0;
    while i < len {
        aes_encrypt(
            key,
            dst.wrapping_offset(i as isize),
            src.wrapping_offset(i as isize),
        );
        i = i.wrapping_add(AES_BLOCK_SIZE as u64);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ecb_encrypt_464: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, __SlateRecord_aes_h_363)>, *mut ()>(
        Some(aes_ecb_encrypt),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ecb_decrypt")]
extern "C" fn aes_ecb_decrypt(
    dst: *mut u8,
    src: *const u8,
    mut len: u64,
    key: *const aes_key,
) {
    let mut __v0: i64;
    let __ret_warn_on: i32 = (len % (AES_BLOCK_SIZE as u64) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "465: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 465b - ., 3; .popsection\n# {0}",
                const 465i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ecb_decrypt_1,
                sym __slate_asm_string_aes_ecb_decrypt_2,
                const 799i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "466: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 466b - ., 4; .popsection\n# {0}",
                const 466i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        len = round_down!(len, AES_BLOCK_SIZE);
    }
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    if likely!(aes_ecb_decrypt_arch(dst, src, len, key)) != 0 {
        return;
    }
    let mut i: u64 = 0;
    while i < len {
        aes_decrypt(
            key,
            dst.wrapping_offset(i as isize),
            src.wrapping_offset(i as isize),
        );
        i = i.wrapping_add(AES_BLOCK_SIZE as u64);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ecb_decrypt_467: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *const aes_key)>, *mut ()>(
        Some(aes_ecb_decrypt),
    )
};

// FIPS cryptographic algorithm self-test for AES-ECB
/// Hooks for optimized AES-CBC implementations, overridable by the architecture.
/// They are called with len > 0 && len % AES_BLOCK_SIZE == 0.  Returning false
/// causes the fallback implementation to be used instead.
fn aes_cbc_encrypt_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    iv: *mut u8,
    key: *const aes_enckey,
) -> bool {
    false
}

fn aes_cbc_decrypt_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    iv: *mut u8,
    key: *const aes_key,
) -> bool {
    false
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cbc_encrypt")]
extern "C" fn aes_cbc_encrypt(
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    iv: *mut u8,
    key: __SlateRecord_aes_h_363,
) {
    let mut prev: *const u8 = iv as *const u8;
    let mut __v0: i64;
    let __ret_warn_on: i32 = (len % (AES_BLOCK_SIZE as u64) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "468: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 468b - ., 3; .popsection\n# {0}",
                const 468i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_cbc_encrypt_1,
                sym __slate_asm_string_aes_cbc_encrypt_2,
                const 866i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "469: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 469b - ., 4; .popsection\n# {0}",
                const 469i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        len = round_down!(len, AES_BLOCK_SIZE);
    }
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    if likely!(aes_cbc_encrypt_arch(dst, src, len, iv, unsafe { key.enc_key })) != 0 {
        return;
    }
    loop {
        crypto_xor_cpy(dst, src, prev, AES_BLOCK_SIZE as u32);
        aes_encrypt(key, dst, dst as *const u8);
        prev = dst as *const u8;
        dst = dst.wrapping_offset(AES_BLOCK_SIZE as isize);
        src = src.wrapping_offset(AES_BLOCK_SIZE as isize);
        len = len.wrapping_sub(AES_BLOCK_SIZE as u64);
        if len == 0 {
            break;
        }
    }
    unsafe { memcpy(iv as *mut (), prev as *const (), AES_BLOCK_SIZE as u64) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cbc_encrypt_470: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, __SlateRecord_aes_h_363)>, *mut ()>(
        Some(aes_cbc_encrypt),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cbc_decrypt")]
extern "C" fn aes_cbc_decrypt(
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    iv: *mut u8,
    key: *const aes_key,
) {
    let mut next_iv: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    let mut __v0: i64;
    let __ret_warn_on: i32 = (len % (AES_BLOCK_SIZE as u64) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "471: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 471b - ., 3; .popsection\n# {0}",
                const 471i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_cbc_decrypt_1,
                sym __slate_asm_string_aes_cbc_decrypt_2,
                const 892i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "472: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 472b - ., 4; .popsection\n# {0}",
                const 472i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        len = round_down!(len, AES_BLOCK_SIZE);
    }
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    if likely!(aes_cbc_decrypt_arch(dst, src, len, iv, key)) != 0 {
        return;
    }
    len = len.wrapping_sub(AES_BLOCK_SIZE as u64);
    dst = dst.wrapping_offset(len as isize);
    src = src.wrapping_offset(len as isize);
    unsafe {
        memcpy(
            next_iv.0.as_mut_ptr() as *mut (),
            src as *const (),
            AES_BLOCK_SIZE as u64,
        )
    };
    loop {
        aes_decrypt(key, dst, src);
        if len == 0 {
            break;
        }
        src = src.wrapping_offset(-(AES_BLOCK_SIZE as isize));
        crypto_xor(dst, src, AES_BLOCK_SIZE as u32);
        dst = dst.wrapping_offset(-(AES_BLOCK_SIZE as isize));
        len = len.wrapping_sub(AES_BLOCK_SIZE as u64);
    }
    crypto_xor(dst, iv as *const u8, AES_BLOCK_SIZE as u32);
    unsafe {
        memcpy(iv as *mut (), next_iv.0.as_mut_ptr() as *const (), AES_BLOCK_SIZE as u64)
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cbc_decrypt_473: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, *const aes_key)>, *mut ()>(
        Some(aes_cbc_decrypt),
    )
};

/// Hooks for optimized AES-CBC-CTS implementations, overridable by the
/// architecture.  They are called with len > AES_BLOCK_SIZE.  Returning false
/// causes the fallback implementation to be used instead.  The fallback
/// implementation still uses the arch-optimized AES-CBC code if available, but
/// direct implementation of AES-CBC-CTS is helpful on short messages.
fn aes_cbc_cts_encrypt_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    iv: *mut u8,
    key: *const aes_enckey,
) -> bool {
    false
}

fn aes_cbc_cts_decrypt_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    iv: *mut u8,
    key: *const aes_key,
) -> bool {
    false
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cbc_cts_encrypt")]
extern "C" fn aes_cbc_cts_encrypt(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    iv: *mut u8,
    key: __SlateRecord_aes_h_363,
) {
    // Offset to P[n] and C[n] (last plaintext and ciphertext block)
    let pn_offset: u64 = round_down!(len.wrapping_sub(1), AES_BLOCK_SIZE);
    // Length of P[n] and C[n], 1 <= pn_len <= AES_BLOCK_SIZE
    let pn_len: u64 = len.wrapping_sub(pn_offset);
    let mut tmp: __SlateAlign8<[u8; 16]> = __SlateAlign8([0u8; 16]);
    let mut pad: *mut u8 = core::ptr::null_mut();
    let mut __v0: i64;
    let __ret_warn_on: i32 = (len < (AES_BLOCK_SIZE as u64)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "474: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 474b - ., 3; .popsection\n# {0}",
                const 474i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_cbc_cts_encrypt_1,
                sym __slate_asm_string_aes_cbc_cts_encrypt_2,
                const 953i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "475: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 475b - ., 4; .popsection\n# {0}",
                const 475i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    if len == (AES_BLOCK_SIZE as u64) {
        aes_cbc_encrypt(dst, src, len, iv, key);
        return;
    }
    if likely!(aes_cbc_cts_encrypt_arch(dst, src, len, iv, unsafe { key.enc_key }))
        != 0 {
        return;
    }
    // CBC-encrypt all blocks except the last.
    aes_cbc_encrypt(dst, src, pn_offset, iv, key);
    // Compute C[n] and C[n - 1].
    //
    // Careful: src may equal dst (i.e., the encryption can be in-place), so
    // src[pn_offset..] can't be read after dst[pn_offset..] is written.
    pad = dst.wrapping_offset(pn_offset.wrapping_sub(AES_BLOCK_SIZE as u64) as isize);
    unsafe {
        memcpy(tmp.0.as_mut_ptr() as *mut (), pad as *const (), AES_BLOCK_SIZE as u64)
    };
    crypto_xor(
        tmp.0.as_mut_ptr(),
        src.wrapping_offset(pn_offset as isize),
        pn_len as u32,
    );
    unsafe {
        memcpy(
            dst.wrapping_offset(pn_offset as isize) as *mut (),
            pad as *const (),
            pn_len,
        )
    }; // C[n]
    aes_encrypt(key, pad, tmp.0.as_mut_ptr() as *const u8); // C[n - 1]
    memzero_explicit(
        tmp.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as u64,
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cbc_cts_encrypt_476: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, __SlateRecord_aes_h_363)>, *mut ()>(
        Some(aes_cbc_cts_encrypt),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_cbc_cts_decrypt")]
extern "C" fn aes_cbc_cts_decrypt(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    iv: *mut u8,
    key: *const aes_key,
) {
    // Offset to P[n] and C[n] (last plaintext and ciphertext block)
    let pn_offset: u64 = round_down!(len.wrapping_sub(1), AES_BLOCK_SIZE);
    // Length of P[n] and C[n], 1 <= pn_len <= AES_BLOCK_SIZE
    let pn_len: u64 = len.wrapping_sub(pn_offset);
    let mut pad: *mut u8 = core::ptr::null_mut();
    let mut __v0: i64;
    let __ret_warn_on: i32 = (len < (AES_BLOCK_SIZE as u64)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "477: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 477b - ., 3; .popsection\n# {0}",
                const 477i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_cbc_cts_decrypt_1,
                sym __slate_asm_string_aes_cbc_cts_decrypt_2,
                const 991i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "478: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 478b - ., 4; .popsection\n# {0}",
                const 478i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    if len == (AES_BLOCK_SIZE as u64) {
        aes_cbc_decrypt(dst, src, len, iv, key);
        return;
    }
    if likely!(aes_cbc_cts_decrypt_arch(dst, src, len, iv, key)) != 0 {
        return;
    }
    // Compute P[0]..P[n - 2].
    aes_cbc_decrypt(dst, src, pn_offset.wrapping_sub(AES_BLOCK_SIZE as u64), iv, key);
    // Compute P[n] and P[n - 1].
    //
    // Careful: src may equal dst (i.e., the decryption can be in-place), so
    // src[pn_offset..] can't be read after dst[pn_offset..] is written.
    //
    // To avoid needing a temporary buffer, do a "redundant" XOR to recover
    // src[pn_offset..] from dst[pn_offset..] after the latter is written.
    pad = dst.wrapping_offset(pn_offset.wrapping_sub(AES_BLOCK_SIZE as u64) as isize);
    aes_decrypt(
        key,
        pad,
        src.wrapping_offset(pn_offset.wrapping_sub(AES_BLOCK_SIZE as u64) as isize),
    );
    crypto_xor_cpy(
        dst.wrapping_offset(pn_offset as isize),
        src.wrapping_offset(pn_offset as isize),
        pad as *const u8,
        pn_len as u32,
    ); // P[n]
    crypto_xor(pad, dst.wrapping_offset(pn_offset as isize) as *const u8, pn_len as u32);
    aes_decrypt(key, pad, pad as *const u8);
    crypto_xor(pad, iv as *const u8, AES_BLOCK_SIZE as u32); // P[n - 1]
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_cbc_cts_decrypt_479: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, *const aes_key)>, *mut ()>(
        Some(aes_cbc_cts_decrypt),
    )
};

// FIPS cryptographic algorithm self-test for AES-CBC
// FIPS cryptographic algorithm self-test for AES-CBC-CTS
/// Hooks for optimized AES-CTR and AES-XCTR implementations, overridable by the
/// architecture.  They are called with any len >= 0.  Returning false causes the
/// fallback implementation to be used instead.
fn aes_ctr_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    ctr: *mut u8,
    key: *const aes_enckey,
) -> bool {
    false
}

fn aes_xctr_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    ctr: *mut u64,
    iv: *const u8,
    key: *const aes_enckey,
) -> bool {
    false
}

#[inline(always)]
fn inc_be128_ctr(ctr: *mut u8) {
    // 255 times out of 256 the first iteration is enough, so unroll the
    // first iteration as a micro-optimization.
    let __v0: *mut u8 = ctr.wrapping_offset(AES_BLOCK_SIZE.wrapping_sub(1) as isize);
    let __v1: u8 = unsafe { (*__v0 as i32).wrapping_add(1) as u8 };
    unsafe {
        *__v0 = __v1;
    }
    if (__v1 as i32) != 0 {
        return;
    }
    let mut i: i32 = AES_BLOCK_SIZE.wrapping_sub(2);
    while i >= 0 {
        let __v2: *mut u8 = ctr.wrapping_offset(i as isize);
        let __v3: u8 = unsafe { (*__v2 as i32).wrapping_add(1) as u8 };
        unsafe {
            *__v2 = __v3;
        }
        if (__v3 as i32) != 0 {
            break;
        }
        i = i.wrapping_sub(1);
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ctr")]
extern "C" fn aes_ctr(
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    ctr: *mut u8,
    key: __SlateRecord_aes_h_363,
) {
    let mut keystream: __SlateAlign8<[u8; 16]> = __SlateAlign8([0u8; 16]);
    if likely!(aes_ctr_arch(dst, src, len, ctr, unsafe { key.enc_key })) != 0 {
        return;
    }
    // Handle the full blocks.
    while len >= (AES_BLOCK_SIZE as u64) {
        aes_encrypt(key, keystream.0.as_mut_ptr(), ctr as *const u8);
        crypto_xor_cpy(
            dst,
            src,
            keystream.0.as_mut_ptr() as *const u8,
            AES_BLOCK_SIZE as u32,
        );
        inc_be128_ctr(ctr);
        dst = dst.wrapping_offset(AES_BLOCK_SIZE as isize);
        src = src.wrapping_offset(AES_BLOCK_SIZE as isize);
        len = len.wrapping_sub(AES_BLOCK_SIZE as u64);
    }
    // Handle any partial block at the end.
    if len != 0 {
        aes_encrypt(key, keystream.0.as_mut_ptr(), ctr as *const u8);
        crypto_xor_cpy(dst, src, keystream.0.as_mut_ptr() as *const u8, len as u32);
        // Counter is incremented even with just a partial block.
        inc_be128_ctr(ctr);
    }
    memzero_explicit(
        keystream.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as u64,
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ctr_480: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, __SlateRecord_aes_h_363)>, *mut ()>(
        Some(aes_ctr),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_xctr")]
extern "C" fn aes_xctr(
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    ctr: *mut u64,
    iv: *const u8,
    key: __SlateRecord_aes_h_363,
) {
    let iv0: u64 = get_unaligned!(iv.wrapping_offset(0 as isize) as *const u64);
    let mut aes_input: __SlateAlign16<[u64; 2]> = __SlateAlign16([0u64; 2]);
    let mut keystream: __SlateAlign8<[u8; 16]> = __SlateAlign8([0u8; 16]);
    if likely!(aes_xctr_arch(dst, src, len, ctr, iv, unsafe { key.enc_key })) != 0 {
        return;
    }
    let mut __v1: u64;
    let __get_unaligned_ctrl_type: Option<&u64> = None;
    let mut __get_unaligned_val: u64 = 0;
    unsafe {
        core::ptr::copy_nonoverlapping(
            ((iv.wrapping_offset(8 as isize) as *const u64) as *mut ()) as *const u8,
            core::ptr::addr_of_mut!(__get_unaligned_val) as *mut u8,
            (core::mem::size_of::<u64>() as u64) as usize,
        )
    };
    __v1 = __get_unaligned_val;
    aes_input.0[1] = __v1;
    // Handle the full blocks.
    while len >= (AES_BLOCK_SIZE as u64) {
        let __v2: u64 = unsafe { *ctr };
        unsafe {
            *ctr = __v2.wrapping_add(1);
        }
        aes_input.0[0] = iv0 ^ ((__v2 as u64) as u64);
        aes_encrypt(
            key,
            keystream.0.as_mut_ptr(),
            aes_input.0.as_mut_ptr() as *const u8,
        );
        crypto_xor_cpy(
            dst,
            src,
            keystream.0.as_mut_ptr() as *const u8,
            AES_BLOCK_SIZE as u32,
        );
        dst = dst.wrapping_offset(AES_BLOCK_SIZE as isize);
        src = src.wrapping_offset(AES_BLOCK_SIZE as isize);
        len = len.wrapping_sub(AES_BLOCK_SIZE as u64);
    }
    // Handle any partial block at the end.
    if len != 0 {
        // Counter is incremented even with just a partial block.
        let __v4: u64 = unsafe { *ctr };
        unsafe {
            *ctr = __v4.wrapping_add(1);
        }
        aes_input.0[0] = iv0 ^ ((__v4 as u64) as u64);
        aes_encrypt(
            key,
            keystream.0.as_mut_ptr(),
            aes_input.0.as_mut_ptr() as *const u8,
        );
        crypto_xor_cpy(dst, src, keystream.0.as_mut_ptr() as *const u8, len as u32);
    }
    memzero_explicit(
        keystream.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as u64,
    );
    memzero_explicit(
        aes_input.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u64; 2]>() as u64,
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_xctr_481: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u64, *const u8, __SlateRecord_aes_h_363)>, *mut ()>(
        Some(aes_xctr),
    )
};

// FIPS cryptographic algorithm self-test for AES-CTR
fn aes_xts_fips_test() {}

/// Hooks for optimized AES-GCM implementations, overridable by the architecture.
/// They are called with len > 0 && len % AES_BLOCK_SIZE == 0.  I.e. they aren't
/// expected to handle empty inputs or partial blocks, as those cases are handled
/// by non-arch-specific code instead.
///
/// The GHASH accumulator is provided in POLYVAL format.  The counter is provided
/// in big endian format, and it's read-only, as the caller handles updating it.
///
/// Returning false causes the fallback implementation to be used instead.
///
/// These hooks are used only for en/decrypted data.  For the associated data the
/// GHASH functions are called instead, so those should be implemented too.
fn aes_gcm_encrypt_update_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    ghash_acc: *mut polyval_elem,
    ctr32: *const u32,
    aes_key: *const aes_enckey,
    ghash_key: *const ghash_key,
) -> bool {
    false
}

fn aes_gcm_decrypt_update_arch(
    dst: *mut u8,
    src: *const u8,
    len: u64,
    ghash_acc: *mut polyval_elem,
    ctr32: *const u32,
    aes_key: *const aes_enckey,
    ghash_key: *const ghash_key,
) -> bool {
    false
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_preparekey")]
extern "C" fn aes_gcm_preparekey(
    key: *mut aes_gcm_key,
    in_key: *const u8,
    key_len: u64,
    authtag_len: u64,
) -> i32 {
    let mut h: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    let mut err: i32 = 0;
    err = crypto_gcm_check_authsize(authtag_len);
    if unlikely!(err) != 0 {
        return err;
    }
    err = aes_prepareenckey(
        unsafe { core::ptr::addr_of_mut!((*key).aes) },
        in_key,
        key_len,
    );
    if unlikely!(err) != 0 {
        return err;
    }
    aes_encrypt(
        __SlateRecord_aes_h_363 {
            enc_key: unsafe { core::ptr::addr_of_mut!((*key).aes) as *const aes_enckey },
        },
        h.0.as_mut_ptr(),
        h.0.as_mut_ptr() as *const u8,
    );
    unsafe {
        ghash_preparekey(
            core::ptr::addr_of_mut!((*key).ghash),
            h.0.as_mut_ptr() as *const u8,
        )
    };
    unsafe {
        (*key).authtag_len = authtag_len;
    }
    memzero_explicit(
        h.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as u64,
    );
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_preparekey_482: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_key, *const u8, u64, u64) -> i32>, *mut ()>(
        Some(aes_gcm_preparekey),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_init")]
extern "C" fn aes_gcm_init(
    ctx: *mut aes_gcm_ctx,
    nonce: *const u8,
    key: *const aes_gcm_key,
) {
    unsafe {
        (*ctx).key = key;
        (*ctx).ad_len = 0;
        (*ctx).data_len = 0;
    }
    unsafe {
        ghash_init(
            core::ptr::addr_of_mut!((*ctx).ghash),
            core::ptr::addr_of!((*key).ghash),
        )
    };
    unsafe {
        memset(
            (*ctx).keystream.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u8; 16]>() as u64,
        )
    };
    unsafe {
        memcpy(
            (*ctx).__slate_anon_2.ctr32.as_mut_ptr() as *mut (),
            nonce as *const (),
            12u64,
        )
    };
    unsafe {
        *(*ctx).__slate_anon_2.ctr32.as_mut_ptr().wrapping_offset(3 as isize) = __swab32!(
            1i32
        ) as u32;
    }
    unsafe {
        aes_encrypt(
            __SlateRecord_aes_h_363 {
                enc_key: core::ptr::addr_of!((*key).aes),
            },
            (*ctx).j0_enc.as_mut_ptr(),
            (*ctx).__slate_anon_2.ctr.as_mut_ptr() as *const u8,
        )
    };
    unsafe {
        *(*ctx).__slate_anon_2.ctr32.as_mut_ptr().wrapping_offset(3 as isize) = __swab32!(
            2i32
        ) as u32;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_init_483: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_ctx, *const u8, *const aes_gcm_key)>, *mut ()>(
        Some(aes_gcm_init),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_auth_update")]
extern "C" fn aes_gcm_auth_update(ctx: *mut aes_gcm_ctx, ad: *const u8, len: u64) {
    let __ret_warn_on: i32 = ((unsafe { (*ctx).data_len }) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "484: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 484b - ., 3; .popsection\n# {0}",
                const 484i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_gcm_auth_update_0,
                sym __slate_asm_string_aes_gcm_auth_update_1,
                const 1542i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "485: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 485b - ., 4; .popsection\n# {0}",
                const 485i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if len != 0 {
        unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), ad, len) };
        unsafe {
            (*ctx).ad_len = (*ctx).ad_len.wrapping_add(len);
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_auth_update_486: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_ctx, *const u8, u64)>, *mut ()>(
        Some(aes_gcm_auth_update),
    )
};

static gcm_zeroes: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

#[inline(always)]
fn ghash_pad(ghash: *mut ghash_ctx, len: u64) {
    if len % (AES_BLOCK_SIZE as u64) != 0 {
        unsafe {
            ghash_update(
                ghash,
                core::ptr::addr_of!(gcm_zeroes.0) as *const u8,
                len.wrapping_neg() % (AES_BLOCK_SIZE as u64),
            )
        };
    }
}

#[inline(always)]
fn aes_gcm_crypt_update__const3(
    ctx: *mut aes_gcm_ctx,
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    enc: bool,
) {
    let mut partial_len: u64 = 0;
    let mut n: u64 = 0;
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    partial_len = (unsafe { (*ctx).data_len }) % (AES_BLOCK_SIZE as u64);
    if (unsafe { (*ctx).data_len }) == 0 {
        unsafe { ghash_pad(core::ptr::addr_of_mut!((*ctx).ghash), (*ctx).ad_len) };
    }
    unsafe {
        (*ctx).data_len = (*ctx).data_len.wrapping_add(len);
    }
    if unlikely__2!(partial_len != 0) != 0 {
        // The previous call ended on a non-block-aligned data_len, so
        // continue using a previously-generated keystream block.
        let mut __v0: u64;
        let __UNIQUE_ID_x__487: u64 = len;
        let __UNIQUE_ID_y__488: u64 = (AES_BLOCK_SIZE as u64).wrapping_sub(partial_len);
        __v0 = if __UNIQUE_ID_x__487 < __UNIQUE_ID_y__488 {
            __UNIQUE_ID_x__487
        } else {
            __UNIQUE_ID_y__488
        };
        n = __v0;
        if enc {
            crypto_xor_cpy(
                dst,
                src,
                unsafe {
                    (*ctx).keystream.as_mut_ptr().wrapping_offset(partial_len as isize)
                        as *const u8
                },
                n as u32,
            );
            unsafe {
                ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), dst as *const u8, n)
            };
        } else {
            unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), src, n) };
            crypto_xor_cpy(
                dst,
                src,
                unsafe {
                    (*ctx).keystream.as_mut_ptr().wrapping_offset(partial_len as isize)
                        as *const u8
                },
                n as u32,
            );
        }
        dst = dst.wrapping_offset(n as isize);
        src = src.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
    }
    if len >= (AES_BLOCK_SIZE as u64) {
        n = round_down!(len, AES_BLOCK_SIZE);
        if enc {
            if (unsafe {
                likely!(
                    aes_gcm_encrypt_update_arch(
                        dst,
                        src,
                        n,
                        core::ptr::addr_of_mut!((*ctx).ghash.acc),
                        (*ctx).__slate_anon_2.ctr32.as_mut_ptr() as *const u32,
                        core::ptr::addr_of!((*(*ctx).key).aes),
                        core::ptr::addr_of!((*(*ctx).key).ghash),
                    )
                )
            }) != 0 {
                be32_add_cpu(
                    unsafe {
                        (*ctx).__slate_anon_2.ctr32
                            .as_mut_ptr()
                            .wrapping_offset(3 as isize)
                    },
                    (n / (AES_BLOCK_SIZE as u64)) as u32,
                );
            } else {
                aes_ctr(
                    dst,
                    src,
                    n,
                    unsafe { (*ctx).__slate_anon_2.ctr.as_mut_ptr() },
                    __SlateRecord_aes_h_363 {
                        enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
                    },
                );
                unsafe {
                    ghash_update(
                        core::ptr::addr_of_mut!((*ctx).ghash),
                        dst as *const u8,
                        n,
                    )
                };
            }
        } else {
            if (unsafe {
                likely!(
                    aes_gcm_decrypt_update_arch(
                        dst,
                        src,
                        n,
                        core::ptr::addr_of_mut!((*ctx).ghash.acc),
                        (*ctx).__slate_anon_2.ctr32.as_mut_ptr() as *const u32,
                        core::ptr::addr_of!((*(*ctx).key).aes),
                        core::ptr::addr_of!((*(*ctx).key).ghash),
                    )
                )
            }) != 0 {
                be32_add_cpu(
                    unsafe {
                        (*ctx).__slate_anon_2.ctr32
                            .as_mut_ptr()
                            .wrapping_offset(3 as isize)
                    },
                    (n / (AES_BLOCK_SIZE as u64)) as u32,
                );
            } else {
                unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), src, n) };
                aes_ctr(
                    dst,
                    src,
                    n,
                    unsafe { (*ctx).__slate_anon_2.ctr.as_mut_ptr() },
                    __SlateRecord_aes_h_363 {
                        enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
                    },
                );
            }
        }
        dst = dst.wrapping_offset(n as isize);
        src = src.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
    }
    if len != 0 {
        // Ending on a non-block aligned data_len.  Generate the next
        // keystream block, use the needed portion of it, and leave it
        // cached in ctx->keystream in case this isn't the final call.
        unsafe {
            aes_encrypt(
                __SlateRecord_aes_h_363 {
                    enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                },
                (*ctx).keystream.as_mut_ptr(),
                (*ctx).__slate_anon_2.ctr.as_mut_ptr() as *const u8,
            )
        };
        be32_add_cpu(
            unsafe {
                (*ctx).__slate_anon_2.ctr32.as_mut_ptr().wrapping_offset(3 as isize)
            },
            1u32,
        );
        if enc {
            crypto_xor_cpy(
                dst,
                src,
                unsafe { (*ctx).keystream.as_mut_ptr() as *const u8 },
                len as u32,
            );
            unsafe {
                ghash_update(
                    core::ptr::addr_of_mut!((*ctx).ghash),
                    dst as *const u8,
                    len,
                )
            };
        } else {
            unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), src, len) };
            crypto_xor_cpy(
                dst,
                src,
                unsafe { (*ctx).keystream.as_mut_ptr() as *const u8 },
                len as u32,
            );
        }
    }
}

#[inline(always)]
fn aes_gcm_crypt_update__const4(
    ctx: *mut aes_gcm_ctx,
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    enc: bool,
) {
    let mut partial_len: u64 = 0;
    let mut n: u64 = 0;
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    partial_len = (unsafe { (*ctx).data_len }) % (AES_BLOCK_SIZE as u64);
    if (unsafe { (*ctx).data_len }) == 0 {
        unsafe { ghash_pad(core::ptr::addr_of_mut!((*ctx).ghash), (*ctx).ad_len) };
    }
    unsafe {
        (*ctx).data_len = (*ctx).data_len.wrapping_add(len);
    }
    if unlikely__2!(partial_len != 0) != 0 {
        // The previous call ended on a non-block-aligned data_len, so
        // continue using a previously-generated keystream block.
        let mut __v0: u64;
        let __UNIQUE_ID_x__487: u64 = len;
        let __UNIQUE_ID_y__488: u64 = (AES_BLOCK_SIZE as u64).wrapping_sub(partial_len);
        __v0 = if __UNIQUE_ID_x__487 < __UNIQUE_ID_y__488 {
            __UNIQUE_ID_x__487
        } else {
            __UNIQUE_ID_y__488
        };
        n = __v0;
        if enc {
            crypto_xor_cpy(
                dst,
                src,
                unsafe {
                    (*ctx).keystream.as_mut_ptr().wrapping_offset(partial_len as isize)
                        as *const u8
                },
                n as u32,
            );
            unsafe {
                ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), dst as *const u8, n)
            };
        } else {
            unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), src, n) };
            crypto_xor_cpy(
                dst,
                src,
                unsafe {
                    (*ctx).keystream.as_mut_ptr().wrapping_offset(partial_len as isize)
                        as *const u8
                },
                n as u32,
            );
        }
        dst = dst.wrapping_offset(n as isize);
        src = src.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
    }
    if len >= (AES_BLOCK_SIZE as u64) {
        n = round_down!(len, AES_BLOCK_SIZE);
        if enc {
            if (unsafe {
                likely!(
                    aes_gcm_encrypt_update_arch(
                        dst,
                        src,
                        n,
                        core::ptr::addr_of_mut!((*ctx).ghash.acc),
                        (*ctx).__slate_anon_2.ctr32.as_mut_ptr() as *const u32,
                        core::ptr::addr_of!((*(*ctx).key).aes),
                        core::ptr::addr_of!((*(*ctx).key).ghash),
                    )
                )
            }) != 0 {
                be32_add_cpu(
                    unsafe {
                        (*ctx).__slate_anon_2.ctr32
                            .as_mut_ptr()
                            .wrapping_offset(3 as isize)
                    },
                    (n / (AES_BLOCK_SIZE as u64)) as u32,
                );
            } else {
                aes_ctr(
                    dst,
                    src,
                    n,
                    unsafe { (*ctx).__slate_anon_2.ctr.as_mut_ptr() },
                    __SlateRecord_aes_h_363 {
                        enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
                    },
                );
                unsafe {
                    ghash_update(
                        core::ptr::addr_of_mut!((*ctx).ghash),
                        dst as *const u8,
                        n,
                    )
                };
            }
        } else {
            if (unsafe {
                likely!(
                    aes_gcm_decrypt_update_arch(
                        dst,
                        src,
                        n,
                        core::ptr::addr_of_mut!((*ctx).ghash.acc),
                        (*ctx).__slate_anon_2.ctr32.as_mut_ptr() as *const u32,
                        core::ptr::addr_of!((*(*ctx).key).aes),
                        core::ptr::addr_of!((*(*ctx).key).ghash),
                    )
                )
            }) != 0 {
                be32_add_cpu(
                    unsafe {
                        (*ctx).__slate_anon_2.ctr32
                            .as_mut_ptr()
                            .wrapping_offset(3 as isize)
                    },
                    (n / (AES_BLOCK_SIZE as u64)) as u32,
                );
            } else {
                unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), src, n) };
                aes_ctr(
                    dst,
                    src,
                    n,
                    unsafe { (*ctx).__slate_anon_2.ctr.as_mut_ptr() },
                    __SlateRecord_aes_h_363 {
                        enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
                    },
                );
            }
        }
        dst = dst.wrapping_offset(n as isize);
        src = src.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
    }
    if len != 0 {
        // Ending on a non-block aligned data_len.  Generate the next
        // keystream block, use the needed portion of it, and leave it
        // cached in ctx->keystream in case this isn't the final call.
        unsafe {
            aes_encrypt(
                __SlateRecord_aes_h_363 {
                    enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                },
                (*ctx).keystream.as_mut_ptr(),
                (*ctx).__slate_anon_2.ctr.as_mut_ptr() as *const u8,
            )
        };
        be32_add_cpu(
            unsafe {
                (*ctx).__slate_anon_2.ctr32.as_mut_ptr().wrapping_offset(3 as isize)
            },
            1u32,
        );
        if enc {
            crypto_xor_cpy(
                dst,
                src,
                unsafe { (*ctx).keystream.as_mut_ptr() as *const u8 },
                len as u32,
            );
            unsafe {
                ghash_update(
                    core::ptr::addr_of_mut!((*ctx).ghash),
                    dst as *const u8,
                    len,
                )
            };
        } else {
            unsafe { ghash_update(core::ptr::addr_of_mut!((*ctx).ghash), src, len) };
            crypto_xor_cpy(
                dst,
                src,
                unsafe { (*ctx).keystream.as_mut_ptr() as *const u8 },
                len as u32,
            );
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_encrypt_update")]
extern "C" fn aes_gcm_encrypt_update(
    ctx: *mut aes_gcm_ctx,
    dst: *mut u8,
    src: *const u8,
    len: u64,
) {
    aes_gcm_crypt_update__const3(ctx, dst, src, len, true); // enc=
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_encrypt_update_490: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_ctx, *mut u8, *const u8, u64)>, *mut ()>(
        Some(aes_gcm_encrypt_update),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_decrypt_update")]
extern "C" fn aes_gcm_decrypt_update(
    ctx: *mut aes_gcm_ctx,
    dst: *mut u8,
    src: *const u8,
    len: u64,
) {
    aes_gcm_crypt_update__const4(ctx, dst, src, len, false); // enc=
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_decrypt_update_491: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_ctx, *mut u8, *const u8, u64)>, *mut ()>(
        Some(aes_gcm_decrypt_update),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_encrypt_final")]
extern "C" fn aes_gcm_encrypt_final(ctx: *mut aes_gcm_ctx, authtag: *mut u8) {
    let mut tail: __SlateAlign16<[u64; 2]> = __SlateAlign16([0u64; 2]);
    let __ret_warn_on: i32 = ((unsafe { (*ctx).ad_len }) > AES_GCM_MAX_AD_LEN!()) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "492: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 492b - ., 3; .popsection\n# {0}",
                const 492i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_gcm_encrypt_final_0,
                sym __slate_asm_string_aes_gcm_encrypt_final_1,
                const 1661i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "493: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 493b - ., 4; .popsection\n# {0}",
                const 493i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = ((unsafe { (*ctx).data_len }) > AES_GCM_MAX_DATA_LEN!())
        as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "494: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 494b - ., 3; .popsection\n# {0}",
                const 494i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_gcm_encrypt_final_2,
                sym __slate_asm_string_aes_gcm_encrypt_final_3,
                const 1662i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "495: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 495b - ., 4; .popsection\n# {0}",
                const 495i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        ghash_pad(
            core::ptr::addr_of_mut!((*ctx).ghash),
            if (*ctx).data_len == 0 { (*ctx).ad_len } else { (*ctx).data_len },
        )
    };
    tail.0[0] = unsafe { __swab64!((*ctx).ad_len.wrapping_mul(8)) as u64 };
    tail.0[1] = unsafe { __swab64!((*ctx).data_len.wrapping_mul(8)) as u64 };
    unsafe {
        ghash_update(
            core::ptr::addr_of_mut!((*ctx).ghash),
            tail.0.as_mut_ptr() as *const u8,
            16u64,
        )
    };
    unsafe {
        ghash_final(
            core::ptr::addr_of_mut!((*ctx).ghash),
            (*ctx).__slate_anon_2.ctr.as_mut_ptr(),
        )
    }; // Use ctr as temp buffer
    unsafe {
        crypto_xor_cpy(
            authtag,
            (*ctx).__slate_anon_2.ctr.as_mut_ptr() as *const u8,
            (*ctx).j0_enc.as_mut_ptr() as *const u8,
            (*(*ctx).key).authtag_len as u32,
        )
    };
    memzero_explicit(ctx as *mut (), core::mem::size_of::<aes_gcm_ctx>() as u64);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_encrypt_final_496: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_ctx, *mut u8)>, *mut ()>(
        Some(aes_gcm_encrypt_final),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_decrypt_final")]
extern "C" fn aes_gcm_decrypt_final(ctx: *mut aes_gcm_ctx, authtag: *const u8) -> i32 {
    let mut tail: __SlateAlign16<[u64; 2]> = __SlateAlign16([0u64; 2]);
    let mut err: i32 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = ((unsafe { (*ctx).ad_len }) > AES_GCM_MAX_AD_LEN!()) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "497: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 497b - ., 3; .popsection\n# {0}",
                const 497i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_gcm_decrypt_final_1,
                sym __slate_asm_string_aes_gcm_decrypt_final_2,
                const 1682i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "498: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 498b - ., 4; .popsection\n# {0}",
                const 498i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    let __v3: bool = if __v0 != 0 {
        true
    } else {
        let mut __v4: i64;
        let __ret_warn_on: i32 = ((unsafe { (*ctx).data_len }) > AES_GCM_MAX_DATA_LEN!())
            as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "499: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 499b - ., 3; .popsection\n# {0}",
                    const 499i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_aes_gcm_decrypt_final_5,
                    sym __slate_asm_string_aes_gcm_decrypt_final_6,
                    const 1683i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "500: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 500b - ., 4; .popsection\n# {0}",
                    const 500i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v4 = (__ret_warn_on != 0) as i64;
        __v4 != 0
    };
    if __v3 {
        err = EBADMSG.wrapping_neg();
    } else {
        unsafe {
            ghash_pad(
                core::ptr::addr_of_mut!((*ctx).ghash),
                if (*ctx).data_len == 0 { (*ctx).ad_len } else { (*ctx).data_len },
            )
        };
        tail.0[0] = unsafe { __swab64!((*ctx).ad_len.wrapping_mul(8)) as u64 };
        tail.0[1] = unsafe { __swab64!((*ctx).data_len.wrapping_mul(8)) as u64 };
        unsafe {
            ghash_update(
                core::ptr::addr_of_mut!((*ctx).ghash),
                tail.0.as_mut_ptr() as *const u8,
                16u64,
            )
        };
        unsafe {
            ghash_final(
                core::ptr::addr_of_mut!((*ctx).ghash),
                (*ctx).__slate_anon_2.ctr.as_mut_ptr(),
            )
        }; // Use ctr as temp buffer
        unsafe {
            crypto_xor(
                (*ctx).__slate_anon_2.ctr.as_mut_ptr(),
                (*ctx).j0_enc.as_mut_ptr() as *const u8,
                (*(*ctx).key).authtag_len as u32,
            )
        };
        err = if (unsafe {
            crypto_memneq(
                (*ctx).__slate_anon_2.ctr.as_mut_ptr() as *const (),
                authtag as *const (),
                (*(*ctx).key).authtag_len,
            )
        }) != 0 {
            EBADMSG.wrapping_neg()
        } else {
            0
        };
    }
    memzero_explicit(ctx as *mut (), core::mem::size_of::<aes_gcm_ctx>() as u64);
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_decrypt_final_501: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_gcm_ctx, *const u8) -> i32>, *mut ()>(
        Some(aes_gcm_decrypt_final),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_encrypt")]
extern "C" fn aes_gcm_encrypt(
    dst: *mut u8,
    src: *const u8,
    data_len: u64,
    authtag: *mut u8,
    ad: *const u8,
    ad_len: u64,
    nonce: *const u8,
    key: *const aes_gcm_key,
) {
    let mut ctx: aes_gcm_ctx = aes_gcm_ctx::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ctx) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 104usize) };
    }
    aes_gcm_init(core::ptr::addr_of_mut!(ctx), nonce, key);
    aes_gcm_auth_update(core::ptr::addr_of_mut!(ctx), ad, ad_len);
    aes_gcm_encrypt_update(core::ptr::addr_of_mut!(ctx), dst, src, data_len);
    aes_gcm_encrypt_final(core::ptr::addr_of_mut!(ctx), authtag);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_encrypt_502: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, *const u8, u64, *const u8, *const aes_gcm_key)>, *mut ()>(
        Some(aes_gcm_encrypt),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_gcm_decrypt")]
extern "C" fn aes_gcm_decrypt(
    dst: *mut u8,
    src: *const u8,
    data_len: u64,
    authtag: *const u8,
    ad: *const u8,
    ad_len: u64,
    nonce: *const u8,
    key: *const aes_gcm_key,
) -> i32 {
    let mut ctx: aes_gcm_ctx = aes_gcm_ctx::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ctx) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 104usize) };
    }
    let mut err: i32 = 0;
    aes_gcm_init(core::ptr::addr_of_mut!(ctx), nonce, key);
    aes_gcm_auth_update(core::ptr::addr_of_mut!(ctx), ad, ad_len);
    aes_gcm_decrypt_update(core::ptr::addr_of_mut!(ctx), dst, src, data_len);
    err = aes_gcm_decrypt_final(core::ptr::addr_of_mut!(ctx), authtag);
    if unlikely!(err) != 0 && data_len != 0 {
        // Clear the inauthentic decrypted data so that callers won't
        // receive it even if they fail to correctly handle errors.
        unsafe { memset(dst as *mut (), 0i32, data_len) };
    }
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_gcm_decrypt_503: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *const u8, *const u8, u64, *const u8, *const aes_gcm_key) -> i32>, *mut ()>(
        Some(aes_gcm_decrypt),
    )
};

// FIPS cryptographic algorithm self-test for AES-GCM
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_preparekey")]
extern "C" fn aes_ccm_preparekey(
    key: *mut aes_ccm_key,
    in_key: *const u8,
    key_len: u64,
    authtag_len: u64,
) -> i32 {
    let mut err: i32 = 0;
    if unlikely__2!(authtag_len < 4 || authtag_len > 16 || authtag_len % 2 != 0) != 0 {
        return EINVAL.wrapping_neg();
    }
    err = aes_prepareenckey(
        unsafe { core::ptr::addr_of_mut!((*key).aes) },
        in_key,
        key_len,
    );
    if unlikely!(err) != 0 {
        return err;
    }
    unsafe {
        (*key).authtag_len = authtag_len;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_preparekey_504: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_key, *const u8, u64, u64) -> i32>, *mut ()>(
        Some(aes_ccm_preparekey),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_init_505: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_ctx, u64, u64, *const u8, u64, *const aes_ccm_key) -> i32>, *mut ()>(
        Some(aes_ccm_init),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_auth_update_511: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_ctx, *const u8, u64)>, *mut ()>(
        Some(aes_ccm_auth_update),
    )
};

#[inline(always)]
fn aes_ccm_crypt_update__const1(
    ctx: *mut aes_ccm_ctx,
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    enc: bool,
) {
    let mut partial_len: u64 = unsafe { (*ctx).partial_len as u64 };
    let mut n: u64 = 0;
    let mut nblocks: u64 = 0;
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    let __ret_warn_on: i32 = ((unsafe { (*ctx).ad_remaining }) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "512: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 512b - ., 3; .popsection\n# {0}",
                const 512i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ccm_crypt_update__const1_0,
                sym __slate_asm_string_aes_ccm_crypt_update__const1_1,
                const 1926i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "513: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 513b - ., 4; .popsection\n# {0}",
                const 513i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // We could warn on len > data_remaining here, but underflow will be
    // caught by the != 0 check at the end anyway.  (It's a u64, so it isn't
    // going to underflow all the way back to 0.)
    unsafe {
        (*ctx).data_remaining = (*ctx).data_remaining.wrapping_sub(len);
    }
    if !unsafe { (*ctx).ad_padded } {
        unsafe {
            (*ctx).ad_padded = true;
        }
        if partial_len != 0 {
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).mac.as_mut_ptr(),
                    (*ctx).mac.as_mut_ptr() as *const u8,
                )
            };
        }
    } else {
        if partial_len != 0 {
            // The previous call ended on a non-block-aligned data_len, so
            // continue using a previously-generated keystream block.
            let mut __v2: u64;
            let __UNIQUE_ID_x__514: u64 = len;
            let __UNIQUE_ID_y__515: u64 = (AES_BLOCK_SIZE as u64)
                .wrapping_sub(partial_len);
            __v2 = if __UNIQUE_ID_x__514 < __UNIQUE_ID_y__515 {
                __UNIQUE_ID_x__514
            } else {
                __UNIQUE_ID_y__515
            };
            n = __v2;
            if enc {
                crypto_xor(
                    unsafe {
                        (*ctx).mac.as_mut_ptr().wrapping_offset(partial_len as isize)
                    },
                    src,
                    n as u32,
                );
            }
            crypto_xor_cpy(
                dst,
                src,
                unsafe {
                    (*ctx).keystream.as_mut_ptr().wrapping_offset(partial_len as isize)
                        as *const u8
                },
                n as u32,
            );
            if !enc {
                crypto_xor(
                    unsafe {
                        (*ctx).mac.as_mut_ptr().wrapping_offset(partial_len as isize)
                    },
                    dst as *const u8,
                    n as u32,
                );
            }
            dst = dst.wrapping_offset(n as isize);
            src = src.wrapping_offset(n as isize);
            len = len.wrapping_sub(n);
            partial_len = partial_len.wrapping_add(n);
            if partial_len < (AES_BLOCK_SIZE as u64) {
                unsafe {
                    (*ctx).partial_len = partial_len as u32;
                }
                return;
            }
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).mac.as_mut_ptr(),
                    (*ctx).mac.as_mut_ptr() as *const u8,
                )
            };
        }
    }
    if len >= (AES_BLOCK_SIZE as u64) {
        n = round_down!(len, AES_BLOCK_SIZE);
        nblocks = len / (AES_BLOCK_SIZE as u64);
        if enc {
            unsafe {
                aes_cbcmac_blocks(
                    (*ctx).mac.as_mut_ptr(),
                    core::ptr::addr_of!((*(*ctx).key).aes),
                    src,
                    nblocks,
                    false,
                    true,
                )
            };
        } // enc_before=
        // enc_after=
        aes_ctr(
            dst,
            src,
            n,
            unsafe { (*ctx).ctr.as_mut_ptr() },
            __SlateRecord_aes_h_363 {
                enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
            },
        );
        if !enc {
            unsafe {
                aes_cbcmac_blocks(
                    (*ctx).mac.as_mut_ptr(),
                    core::ptr::addr_of!((*(*ctx).key).aes),
                    dst as *const u8,
                    nblocks,
                    false,
                    true,
                )
            };
        } // enc_before=
        // enc_after=
        dst = dst.wrapping_offset(n as isize);
        src = src.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
    }
    if len != 0 {
        // Ending on a non-block aligned data_len.  Generate the next
        // keystream block, use the needed portion of it, and leave it
        // cached in ctx->keystream in case this isn't the final call.
        unsafe {
            aes_encrypt(
                __SlateRecord_aes_h_363 {
                    enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                },
                (*ctx).keystream.as_mut_ptr(),
                (*ctx).ctr.as_mut_ptr() as *const u8,
            )
        };
        inc_be128_ctr(unsafe { (*ctx).ctr.as_mut_ptr() });
        if enc {
            crypto_xor(unsafe { (*ctx).mac.as_mut_ptr() }, src, len as u32);
        }
        crypto_xor_cpy(
            dst,
            src,
            unsafe { (*ctx).keystream.as_mut_ptr() as *const u8 },
            len as u32,
        );
        if !enc {
            crypto_xor(unsafe { (*ctx).mac.as_mut_ptr() }, dst as *const u8, len as u32);
        }
    }
    unsafe {
        (*ctx).partial_len = len as u32;
    }
}

#[inline(always)]
fn aes_ccm_crypt_update__const2(
    ctx: *mut aes_ccm_ctx,
    mut dst: *mut u8,
    mut src: *const u8,
    mut len: u64,
    enc: bool,
) {
    let mut partial_len: u64 = unsafe { (*ctx).partial_len as u64 };
    let mut n: u64 = 0;
    let mut nblocks: u64 = 0;
    if unlikely__2!(len == 0) != 0 {
        return;
    }
    let __ret_warn_on: i32 = ((unsafe { (*ctx).ad_remaining }) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "512: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 512b - ., 3; .popsection\n# {0}",
                const 512i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ccm_crypt_update__const2_0,
                sym __slate_asm_string_aes_ccm_crypt_update__const2_1,
                const 1926i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "513: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 513b - ., 4; .popsection\n# {0}",
                const 513i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // We could warn on len > data_remaining here, but underflow will be
    // caught by the != 0 check at the end anyway.  (It's a u64, so it isn't
    // going to underflow all the way back to 0.)
    unsafe {
        (*ctx).data_remaining = (*ctx).data_remaining.wrapping_sub(len);
    }
    if !unsafe { (*ctx).ad_padded } {
        unsafe {
            (*ctx).ad_padded = true;
        }
        if partial_len != 0 {
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).mac.as_mut_ptr(),
                    (*ctx).mac.as_mut_ptr() as *const u8,
                )
            };
        }
    } else {
        if partial_len != 0 {
            // The previous call ended on a non-block-aligned data_len, so
            // continue using a previously-generated keystream block.
            let mut __v2: u64;
            let __UNIQUE_ID_x__514: u64 = len;
            let __UNIQUE_ID_y__515: u64 = (AES_BLOCK_SIZE as u64)
                .wrapping_sub(partial_len);
            __v2 = if __UNIQUE_ID_x__514 < __UNIQUE_ID_y__515 {
                __UNIQUE_ID_x__514
            } else {
                __UNIQUE_ID_y__515
            };
            n = __v2;
            if enc {
                crypto_xor(
                    unsafe {
                        (*ctx).mac.as_mut_ptr().wrapping_offset(partial_len as isize)
                    },
                    src,
                    n as u32,
                );
            }
            crypto_xor_cpy(
                dst,
                src,
                unsafe {
                    (*ctx).keystream.as_mut_ptr().wrapping_offset(partial_len as isize)
                        as *const u8
                },
                n as u32,
            );
            if !enc {
                crypto_xor(
                    unsafe {
                        (*ctx).mac.as_mut_ptr().wrapping_offset(partial_len as isize)
                    },
                    dst as *const u8,
                    n as u32,
                );
            }
            dst = dst.wrapping_offset(n as isize);
            src = src.wrapping_offset(n as isize);
            len = len.wrapping_sub(n);
            partial_len = partial_len.wrapping_add(n);
            if partial_len < (AES_BLOCK_SIZE as u64) {
                unsafe {
                    (*ctx).partial_len = partial_len as u32;
                }
                return;
            }
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).mac.as_mut_ptr(),
                    (*ctx).mac.as_mut_ptr() as *const u8,
                )
            };
        }
    }
    if len >= (AES_BLOCK_SIZE as u64) {
        n = round_down!(len, AES_BLOCK_SIZE);
        nblocks = len / (AES_BLOCK_SIZE as u64);
        if enc {
            unsafe {
                aes_cbcmac_blocks(
                    (*ctx).mac.as_mut_ptr(),
                    core::ptr::addr_of!((*(*ctx).key).aes),
                    src,
                    nblocks,
                    false,
                    true,
                )
            };
        } // enc_before=
        // enc_after=
        aes_ctr(
            dst,
            src,
            n,
            unsafe { (*ctx).ctr.as_mut_ptr() },
            __SlateRecord_aes_h_363 {
                enc_key: unsafe { core::ptr::addr_of!((*(*ctx).key).aes) },
            },
        );
        if !enc {
            unsafe {
                aes_cbcmac_blocks(
                    (*ctx).mac.as_mut_ptr(),
                    core::ptr::addr_of!((*(*ctx).key).aes),
                    dst as *const u8,
                    nblocks,
                    false,
                    true,
                )
            };
        } // enc_before=
        // enc_after=
        dst = dst.wrapping_offset(n as isize);
        src = src.wrapping_offset(n as isize);
        len = len.wrapping_sub(n);
    }
    if len != 0 {
        // Ending on a non-block aligned data_len.  Generate the next
        // keystream block, use the needed portion of it, and leave it
        // cached in ctx->keystream in case this isn't the final call.
        unsafe {
            aes_encrypt(
                __SlateRecord_aes_h_363 {
                    enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                },
                (*ctx).keystream.as_mut_ptr(),
                (*ctx).ctr.as_mut_ptr() as *const u8,
            )
        };
        inc_be128_ctr(unsafe { (*ctx).ctr.as_mut_ptr() });
        if enc {
            crypto_xor(unsafe { (*ctx).mac.as_mut_ptr() }, src, len as u32);
        }
        crypto_xor_cpy(
            dst,
            src,
            unsafe { (*ctx).keystream.as_mut_ptr() as *const u8 },
            len as u32,
        );
        if !enc {
            crypto_xor(unsafe { (*ctx).mac.as_mut_ptr() }, dst as *const u8, len as u32);
        }
    }
    unsafe {
        (*ctx).partial_len = len as u32;
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_encrypt_update")]
extern "C" fn aes_ccm_encrypt_update(
    ctx: *mut aes_ccm_ctx,
    dst: *mut u8,
    src: *const u8,
    len: u64,
) {
    aes_ccm_crypt_update__const1(ctx, dst, src, len, true); // enc=
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_encrypt_update_517: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_ctx, *mut u8, *const u8, u64)>, *mut ()>(
        Some(aes_ccm_encrypt_update),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_decrypt_update")]
extern "C" fn aes_ccm_decrypt_update(
    ctx: *mut aes_ccm_ctx,
    dst: *mut u8,
    src: *const u8,
    len: u64,
) {
    aes_ccm_crypt_update__const2(ctx, dst, src, len, false); // enc=
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_decrypt_update_518: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_ctx, *mut u8, *const u8, u64)>, *mut ()>(
        Some(aes_ccm_decrypt_update),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_encrypt_final")]
extern "C" fn aes_ccm_encrypt_final(ctx: *mut aes_ccm_ctx, authtag: *mut u8) {
    let __ret_warn_on: i32 = ((unsafe { (*ctx).ad_remaining }) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "519: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 519b - ., 3; .popsection\n# {0}",
                const 519i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ccm_encrypt_final_0,
                sym __slate_asm_string_aes_ccm_encrypt_final_1,
                const 2011i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "520: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 520b - ., 4; .popsection\n# {0}",
                const 520i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = ((unsafe { (*ctx).data_remaining }) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "521: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 521b - ., 3; .popsection\n# {0}",
                const 521i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ccm_encrypt_final_2,
                sym __slate_asm_string_aes_ccm_encrypt_final_3,
                const 2012i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "522: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 522b - ., 4; .popsection\n# {0}",
                const 522i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*ctx).partial_len }) != 0 {
        unsafe {
            aes_encrypt(
                __SlateRecord_aes_h_363 {
                    enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                },
                (*ctx).mac.as_mut_ptr(),
                (*ctx).mac.as_mut_ptr() as *const u8,
            )
        };
    }
    unsafe {
        crypto_xor_cpy(
            authtag,
            (*ctx).mac.as_mut_ptr() as *const u8,
            (*ctx).s0.as_mut_ptr() as *const u8,
            (*(*ctx).key).authtag_len as u32,
        )
    };
    memzero_explicit(ctx as *mut (), core::mem::size_of::<aes_ccm_ctx>() as u64);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_encrypt_final_523: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_ctx, *mut u8)>, *mut ()>(
        Some(aes_ccm_encrypt_final),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_decrypt_final")]
extern "C" fn aes_ccm_decrypt_final(ctx: *mut aes_ccm_ctx, authtag: *const u8) -> i32 {
    let mut err: i32 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = ((unsafe { (*ctx).ad_remaining }) != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "524: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 524b - ., 3; .popsection\n# {0}",
                const 524i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_aes_ccm_decrypt_final_1,
                sym __slate_asm_string_aes_ccm_decrypt_final_2,
                const 2024i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "525: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 525b - ., 4; .popsection\n# {0}",
                const 525i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    let __v3: bool = if __v0 != 0 {
        true
    } else {
        let mut __v4: i64;
        let __ret_warn_on: i32 = ((unsafe { (*ctx).data_remaining }) != 0) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "526: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 526b - ., 3; .popsection\n# {0}",
                    const 526i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_aes_ccm_decrypt_final_5,
                    sym __slate_asm_string_aes_ccm_decrypt_final_6,
                    const 2025i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "527: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 527b - ., 4; .popsection\n# {0}",
                    const 527i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v4 = (__ret_warn_on != 0) as i64;
        __v4 != 0
    };
    if __v3 {
        err = EBADMSG.wrapping_neg();
    } else {
        if (unsafe { (*ctx).partial_len }) != 0 {
            unsafe {
                aes_encrypt(
                    __SlateRecord_aes_h_363 {
                        enc_key: core::ptr::addr_of!((*(*ctx).key).aes),
                    },
                    (*ctx).mac.as_mut_ptr(),
                    (*ctx).mac.as_mut_ptr() as *const u8,
                )
            };
        }
        unsafe {
            crypto_xor(
                (*ctx).mac.as_mut_ptr(),
                (*ctx).s0.as_mut_ptr() as *const u8,
                (*(*ctx).key).authtag_len as u32,
            )
        };
        err = if (unsafe {
            crypto_memneq(
                (*ctx).mac.as_mut_ptr() as *const (),
                authtag as *const (),
                (*(*ctx).key).authtag_len,
            )
        }) != 0 {
            EBADMSG.wrapping_neg()
        } else {
            0
        };
    }
    memzero_explicit(ctx as *mut (), core::mem::size_of::<aes_ccm_ctx>() as u64);
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_decrypt_final_528: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut aes_ccm_ctx, *const u8) -> i32>, *mut ()>(
        Some(aes_ccm_decrypt_final),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_encrypt")]
extern "C" fn aes_ccm_encrypt(
    dst: *mut u8,
    src: *const u8,
    data_len: u64,
    authtag: *mut u8,
    ad: *const u8,
    ad_len: u64,
    nonce: *const u8,
    nonce_len: u64,
    key: *const aes_ccm_key,
) -> i32 {
    let mut ctx: aes_ccm_ctx = aes_ccm_ctx::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ctx) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 96usize) };
    }
    let mut err: i32 = 0;
    err = aes_ccm_init(
        core::ptr::addr_of_mut!(ctx),
        data_len,
        ad_len,
        nonce,
        nonce_len,
        key,
    );
    if unlikely!(err) != 0 {
        return err;
    }
    aes_ccm_auth_update(core::ptr::addr_of_mut!(ctx), ad, ad_len);
    aes_ccm_encrypt_update(core::ptr::addr_of_mut!(ctx), dst, src, data_len);
    aes_ccm_encrypt_final(core::ptr::addr_of_mut!(ctx), authtag);
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_encrypt_529: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *mut u8, *const u8, u64, *const u8, u64, *const aes_ccm_key) -> i32>, *mut ()>(
        Some(aes_ccm_encrypt),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.aes.aes_ccm_decrypt")]
extern "C" fn aes_ccm_decrypt(
    dst: *mut u8,
    src: *const u8,
    data_len: u64,
    authtag: *const u8,
    ad: *const u8,
    ad_len: u64,
    nonce: *const u8,
    nonce_len: u64,
    key: *const aes_ccm_key,
) -> i32 {
    let mut ctx: aes_ccm_ctx = aes_ccm_ctx::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ctx) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 96usize) };
    }
    let mut err: i32 = 0;
    err = aes_ccm_init(
        core::ptr::addr_of_mut!(ctx),
        data_len,
        ad_len,
        nonce,
        nonce_len,
        key,
    );
    if unlikely!(err) != 0 {
        return err;
    }
    aes_ccm_auth_update(core::ptr::addr_of_mut!(ctx), ad, ad_len);
    aes_ccm_decrypt_update(core::ptr::addr_of_mut!(ctx), dst, src, data_len);
    err = aes_ccm_decrypt_final(core::ptr::addr_of_mut!(ctx), authtag);
    if unlikely!(err) != 0 && data_len != 0 {
        // Clear the inauthentic decrypted data so that callers won't
        // receive it even if they fail to correctly handle errors.
        unsafe { memset(dst as *mut (), 0i32, data_len) };
    }
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_ccm_decrypt_530: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, *const u8, u64, *const u8, *const u8, u64, *const u8, u64, *const aes_ccm_key) -> i32>, *mut ()>(
        Some(aes_ccm_decrypt),
    )
};

// FIPS cryptographic algorithm self-test for AES-CCM
#[unsafe(link_section = ".init.text")]
extern "C" fn aes_mod_init() -> i32 {
    aes_mod_init_arch();
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_aes_mod_init_532: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(aes_mod_init),
    )
};

#[unsafe(link_section = ".exit.text")]
extern "C" fn aes_mod_exit() {}

#[unsafe(link_section = ".exitcall.exit")]
static mut __exitcall_aes_mod_exit: Option<unsafe extern "C" fn()> = Some(aes_mod_exit);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_533: [u8; 36] = *b"libaes.description=AES block cipher\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_534: [u8; 57] = *b"libaes.author=Ard Biesheuvel <ard.biesheuvel@linaro.org>\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_535: [u8; 49] = *b"libaes.author=Eric Biggers <ebiggers@kernel.org>\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_536: [u8; 30] = *b"libaes.file=lib/crypto/libaes\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_537: [u8; 22] = *b"libaes.license=GPL v2\0";

static __slate_asm_string_aes_cbc_cts_decrypt_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_cbc_cts_decrypt_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_cbc_cts_encrypt_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_cbc_cts_encrypt_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_cbc_decrypt_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_cbc_decrypt_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_cbc_encrypt_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_cbc_encrypt_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_auth_update_0: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_auth_update_1: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_crypt_update__const1_0: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_crypt_update__const1_1: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_crypt_update__const2_0: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_crypt_update__const2_1: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_decrypt_final_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_decrypt_final_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_decrypt_final_5: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_decrypt_final_6: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_encrypt_final_0: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_encrypt_final_1: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ccm_encrypt_final_2: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ccm_encrypt_final_3: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ecb_decrypt_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ecb_decrypt_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_ecb_encrypt_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_ecb_encrypt_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_gcm_auth_update_0: [u8; 1] = *b"\0";

static __slate_asm_string_aes_gcm_auth_update_1: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_gcm_decrypt_final_1: [u8; 1] = *b"\0";

static __slate_asm_string_aes_gcm_decrypt_final_2: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_gcm_decrypt_final_5: [u8; 1] = *b"\0";

static __slate_asm_string_aes_gcm_decrypt_final_6: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_gcm_encrypt_final_0: [u8; 1] = *b"\0";

static __slate_asm_string_aes_gcm_encrypt_final_1: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";

static __slate_asm_string_aes_gcm_encrypt_final_2: [u8; 1] = *b"\0";

static __slate_asm_string_aes_gcm_encrypt_final_3: [u8; 46] = *b"/home/takashi/c-corpus/linux/lib/crypto/aes.c\0";
