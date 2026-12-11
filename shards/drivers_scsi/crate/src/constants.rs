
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
//! ASCII values for a number of symbolic constants, printing functions,
//! etc.
//! Additions for SCSI 2 and Linux 2.2.x by D. Gilbert (990422)
//! Additions for SCSI 3+ (SPC-3 T10/1416-D Rev 07 3 May 2002)
//!   by D. Gilbert and aeb (20020609)
//! Updated to SPC-4 T10/1713-D Rev 36g, D. Gilbert 20130701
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
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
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
//! Parameters used to convert the timespec values:
//! AUX clock support. AUXiliary clocks are dynamically configured by
//! enabling a clock ID. These clock can be steered independently of the
//! core timekeeper. The kernel can support up to 8 auxiliary clocks, but
//! the actual limit depends on eventual architecture constraints vs. VDSO.
//! Internal kernel timer frequency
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
//! inhibit tail-call optimization
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! warning conditions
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
//! container_of - cast a member of a structure out to the containing structure
//! @ptr:	the pointer to the member.
//! @type:	the type of the container struct this is embedded in.
//! @member:	the name of the member within the struct.
//!
//! WARNING: any const qualifier of @ptr is lost.
//! Do not use container_of() in new code.
//! lower_32_bits - return bits 0-31 of a number
//! @n: the number we're accessing
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! list_entry - get the struct for this entry
//! @ptr:	the &struct list_head pointer.
//! @type:	the type of the struct this is embedded in.
//! @member:	the name of the list_head within the struct.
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
//! kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
//! kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
//! and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
//! per-IO O_SYNC
//! File supports atomic writes
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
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
//! The Well Known LUNS (SAM-3) in our int representation of a LUN
//! See the comment in asm-generic/io.h about ioremap_np().
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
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
// disable_context_analysis() - disables context analysis
//
// Disables context analysis. Must be paired with a later
// enable_context_analysis().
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
// Invalid argument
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
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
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
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
// Set the IDR flag and the IDR_FREE tag
// Generate SD flag bits
// Implementation specific max size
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
macro_rules! ARRAY_SIZE__4 {
    () => {
        ((core::mem::size_of::<[*const u8; 20]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__32!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__6 {
    () => {
        ((core::mem::size_of::<[value_name_pair; 9]>() as u64)
                / (core::mem::size_of::<value_name_pair>() as u64))
            .wrapping_add(__must_be_array__30!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__7 {
    () => {
        ((core::mem::size_of::<[*const u8; 192]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__33!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__14 {
    () => {
        ((core::mem::size_of::<[error_info; 756]>() as u64)
                / (core::mem::size_of::<error_info>() as u64))
            .wrapping_add(__must_be_array__25!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__15 {
    () => {
        ((core::mem::size_of::<[*const u8; 16]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__12!() as u64)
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

const VENDOR_SPECIFIC_CDB: i32 = 0xc0i32;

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

macro_rules! __must_be_array__12 {
    () => {
        core::mem::size_of::<__SlateRecord_constants_c_367>() as i32
    };
}

macro_rules! __must_be_array__25 {
    () => {
        core::mem::size_of::<__SlateRecord_constants_c_385>() as i32
    };
}

macro_rules! __must_be_array__30 {
    () => {
        core::mem::size_of::<__SlateRecord_constants_c_438>() as i32
    };
}

macro_rules! __must_be_array__32 {
    () => {
        core::mem::size_of::<__SlateRecord_constants_c_414>() as i32
    };
}

macro_rules! __must_be_array__33 {
    () => {
        core::mem::size_of::<__SlateRecord_constants_c_271>() as i32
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

macro_rules! host_byte {
    ($result:expr) => {
        ($result) >> 16i32 & 0xff
    };
}

/// Subtract two ktime_t variables. rem = lhs -rhs:
macro_rules! ktime_sub {
    ($lhs:expr, $rhs:expr) => {
        $lhs.wrapping_sub($rhs)
    };
}

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static cpuinfo_op: seq_operations;
    static mut sighand_cachep: *mut kmem_cache;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_359();
    fn __compiletime_assert_384();
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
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
struct io_bitmap {}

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
    __slate_bits_0: __slate_bits::__SlateBits111U0,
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
    __slate_bits_0: __slate_bits::__SlateBits116U0,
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
    __slate_bits_0: __slate_bits::__SlateBits117U0,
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
struct perf_event {}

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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_sem {
    undo_list: *mut sem_undo_list,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_root_cached {
    rb_root: rb_root,
    rb_leftmost: *mut rb_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
struct k_sigaction {
    sa: sigaction,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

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
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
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
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct unwind_cache {
    unwind_completed: u64,
    nr_entries: u32,
    entries: [u64; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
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
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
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
    __slate_bits_0: __slate_bits::__SlateBits268U0,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct audit_context {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct vm_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hprobe {
    state: u32,
    srcu_scp: *mut srcu_ctr,
    uprobe: *mut uprobe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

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
struct mem_cgroup {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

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
    __slate_bits_0: __slate_bits::__SlateBits394U0,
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
struct uprobe_xol_ops {}

// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_1169 {
    __mm_flags: [u64; 1],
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
struct list_lru_node {
    lru: list_lru_one,
    nr_items: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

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
union key_payload {
    rcu_data0: *mut (),
    data: [*mut (); 4],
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

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

fn hrtimer_get_softexpires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer)._softexpires }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
struct mnt_idmap {}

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
    __slate_bits_0: __slate_bits::__SlateBits271U0,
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
struct assoc_array_ptr {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct kqid {
    __slate_anon_0: __SlateRecord_quota_h_69,
    r#type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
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
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
struct backing_dev_info {}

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
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits539U0,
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
struct __SlateRecord_file_ref_h_46 {
    refcnt: __SlateRecord_types_h_195,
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
struct poll_table_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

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
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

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
struct posix_acl {}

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
struct kernfs_elem_attr {
    ops: *const kernfs_ops,
    open: *mut kernfs_open_node,
    size: i64,
    notify_next: *mut kernfs_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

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
    __slate_bits_0: __slate_bits::__SlateBits606U0,
    vm_ops: *const vm_operations_struct,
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
struct kernfs_root {}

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
    __slate_bits_0: __slate_bits::__SlateBits547U0,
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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
struct sock {}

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
    __slate_bits_0: __slate_bits::__SlateBits632U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits632U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits632U2,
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
    __slate_bits_3: __slate_bits::__SlateBits632U3,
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
struct wake_irq {}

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
struct dev_pm_qos {}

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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_msi_info {
    domain: *mut irq_domain,
    data: *mut msi_device_data,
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
    __slate_bits_0: __slate_bits::__SlateBits629U0,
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
struct disk_stats {}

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
union __SlateRecord_blk_types_h_239 {
    bi_cookie: u32,
    __bi_nr_segments: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_gq {}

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
struct bio_alloc_cache {}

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
struct timer_rand_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {}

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
struct blk_mq_ctx {}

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
struct __SlateRecord_constants_c_245 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_246 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_247 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_248 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_249 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_250 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_251 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_252 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_253 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_254 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_255 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_256 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_271 {}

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
struct __SlateRecord_constants_c_367 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_385 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_414 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_constants_c_438 {}

const HRTIMER_MODE_ABS: u32 = 0;

const NEEDS_RETRY: u32 = 8193;

const SUCCESS: u32 = 8194;

const FAILED: u32 = 8195;

const QUEUED: u32 = 8196;

const SOFT_ERROR: u32 = 8197;

const ADD_TO_MLQUEUE: u32 = 8198;

const TIMEOUT_ERROR: u32 = 8199;

const SCSI_RETURN_NOT_HANDLED: u32 = 8200;

const FAST_IO_FAIL: u32 = 8201;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits268U0 {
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
    pub struct __SlateBits271U0 {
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
    pub struct __SlateBits66U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits111U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits117U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits539U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits632U0 {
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
    pub struct __SlateBits629U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits632U1 {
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
    pub struct __SlateBits632U2 {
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
    pub struct __SlateBits632U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits606U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits547U0 {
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
    pub struct __SlateBits116U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits394U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits111U0 {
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

impl __slate_bits::__SlateBits116U0 {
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

// Commands with service actions that change the command name
#[repr(C)]
#[derive(Clone, Copy)]
struct sa_name_list {
    opcode: i32,
    arr: *const value_name_pair,
    arr_sz: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct value_name_pair {
    value: i32,
    name: *const u8,
}

/// 00-03
/// 04-07
/// 08-0d
/// 0e-12
/// 13-16
/// 17-1a
/// 1b-1d
/// 1e-1f
/// 20-22
/// 23-28
/// 29-2d
/// 2e-31
/// 32-34
/// 35-37
/// 38-3c
/// 3d-3f
/// 40-41
/// 42-48
/// 49-4f
/// 50-55
/// 56-5b
/// 5c-5f
/// 60-67
/// 68-6f
/// 70-77
/// 78-7f
/// 80-84
/// 85-89
/// 8a-8f
/// 90-94
/// 95-99
/// 9a-9f
/// a0-a5
/// a6-a9
/// aa-ae
/// af-b1
/// b2-b4
/// b5-b6
/// b7-b9
/// ba-bc
/// bd-bf
static mut cdb_byte0_names: __SlateAlign16<[*const u8; 192]> = __SlateAlign16(
    [
        c"Test Unit Ready".as_ptr() as *const u8,
        c"Rezero Unit/Rewind".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        c"Request Sense".as_ptr() as *const u8,
        c"Format Unit/Medium".as_ptr() as *const u8,
        c"Read Block Limits".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        c"Reassign Blocks".as_ptr() as *const u8,
        c"Read(6)".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        c"Write(6)".as_ptr() as *const u8,
        c"Seek(6)".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        c"Read Reverse".as_ptr() as *const u8,
        c"Write Filemarks".as_ptr() as *const u8,
        c"Space".as_ptr() as *const u8,
        c"Inquiry".as_ptr() as *const u8,
        c"Verify(6)".as_ptr() as *const u8,
        c"Recover Buffered Data".as_ptr() as *const u8,
        c"Mode Select(6)".as_ptr() as *const u8,
        c"Reserve(6)".as_ptr() as *const u8,
        c"Release(6)".as_ptr() as *const u8,
        c"Copy".as_ptr() as *const u8,
        c"Erase".as_ptr() as *const u8,
        c"Mode Sense(6)".as_ptr() as *const u8,
        c"Start/Stop Unit".as_ptr() as *const u8,
        c"Receive Diagnostic".as_ptr() as *const u8,
        c"Send Diagnostic".as_ptr() as *const u8,
        c"Prevent/Allow Medium Removal".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        c"Read Format Capacities".as_ptr() as *const u8,
        c"Set Window".as_ptr() as *const u8,
        c"Read Capacity(10)".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        c"Read(10)".as_ptr() as *const u8,
        c"Read Generation".as_ptr() as *const u8,
        c"Write(10)".as_ptr() as *const u8,
        c"Seek(10)".as_ptr() as *const u8,
        c"Erase(10)".as_ptr() as *const u8,
        c"Read updated block".as_ptr() as *const u8,
        c"Write Verify(10)".as_ptr() as *const u8,
        c"Verify(10)".as_ptr() as *const u8,
        c"Search High".as_ptr() as *const u8,
        c"Search Equal".as_ptr() as *const u8,
        c"Search Low".as_ptr() as *const u8,
        c"Set Limits".as_ptr() as *const u8,
        c"Prefetch/Read Position".as_ptr() as *const u8,
        c"Synchronize Cache(10)".as_ptr() as *const u8,
        c"Lock/Unlock Cache(10)".as_ptr() as *const u8,
        c"Read Defect Data(10)".as_ptr() as *const u8,
        c"Medium Scan".as_ptr() as *const u8,
        c"Compare".as_ptr() as *const u8,
        c"Copy Verify".as_ptr() as *const u8,
        c"Write Buffer".as_ptr() as *const u8,
        c"Read Buffer".as_ptr() as *const u8,
        c"Update Block".as_ptr() as *const u8,
        c"Read Long(10)".as_ptr() as *const u8,
        c"Write Long(10)".as_ptr() as *const u8,
        c"Change Definition".as_ptr() as *const u8,
        c"Write Same(10)".as_ptr() as *const u8,
        c"Unmap/Read sub-channel".as_ptr() as *const u8,
        c"Read TOC/PMA/ATIP".as_ptr() as *const u8,
        c"Read density support".as_ptr() as *const u8,
        c"Play audio(10)".as_ptr() as *const u8,
        c"Get configuration".as_ptr() as *const u8,
        c"Play audio msf".as_ptr() as *const u8,
        c"Sanitize/Play audio track/index".as_ptr() as *const u8,
        c"Play track relative(10)".as_ptr() as *const u8,
        c"Get event status notification".as_ptr() as *const u8,
        c"Pause/resume".as_ptr() as *const u8,
        c"Log Select".as_ptr() as *const u8,
        c"Log Sense".as_ptr() as *const u8,
        c"Stop play/scan".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        c"Xdwrite".as_ptr() as *const u8,
        c"Xpwrite, Read disk info".as_ptr() as *const u8,
        c"Xdread, Read track info".as_ptr() as *const u8,
        c"Reserve track".as_ptr() as *const u8,
        c"Send OPC info".as_ptr() as *const u8,
        c"Mode Select(10)".as_ptr() as *const u8,
        c"Reserve(10)".as_ptr() as *const u8,
        c"Release(10)".as_ptr() as *const u8,
        c"Repair track".as_ptr() as *const u8,
        c"Read master cue".as_ptr() as *const u8,
        c"Mode Sense(10)".as_ptr() as *const u8,
        c"Close track/session".as_ptr() as *const u8,
        c"Read buffer capacity".as_ptr() as *const u8,
        c"Send cue sheet".as_ptr() as *const u8,
        c"Persistent reserve in".as_ptr() as *const u8,
        c"Persistent reserve out".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        c"Extended CDB".as_ptr() as *const u8,
        c"Variable length".as_ptr() as *const u8,
        c"Xdwrite(16)".as_ptr() as *const u8,
        c"Rebuild(16)".as_ptr() as *const u8,
        c"Regenerate(16)".as_ptr() as *const u8,
        c"Third party copy out".as_ptr() as *const u8,
        c"Third party copy in".as_ptr() as *const u8,
        c"ATA command pass through(16)".as_ptr() as *const u8,
        c"Access control in".as_ptr() as *const u8,
        c"Access control out".as_ptr() as *const u8,
        c"Read(16)".as_ptr() as *const u8,
        c"Compare and Write".as_ptr() as *const u8,
        c"Write(16)".as_ptr() as *const u8,
        c"ORWrite".as_ptr() as *const u8,
        c"Read attributes".as_ptr() as *const u8,
        c"Write attributes".as_ptr() as *const u8,
        c"Write and verify(16)".as_ptr() as *const u8,
        c"Verify(16)".as_ptr() as *const u8,
        c"Pre-fetch(16)".as_ptr() as *const u8,
        c"Synchronize cache(16)".as_ptr() as *const u8,
        c"Lock/unlock cache(16)".as_ptr() as *const u8,
        c"Write same(16)".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        core::ptr::null::<u8>(),
        c"Service action bidirectional".as_ptr() as *const u8,
        c"Service action in(16)".as_ptr() as *const u8,
        c"Service action out(16)".as_ptr() as *const u8,
        c"Report luns".as_ptr() as *const u8,
        c"ATA command pass through(12)/Blank".as_ptr() as *const u8,
        c"Security protocol in".as_ptr() as *const u8,
        c"Maintenance in".as_ptr() as *const u8,
        c"Maintenance out".as_ptr() as *const u8,
        c"Move medium/play audio(12)".as_ptr() as *const u8,
        c"Exchange medium".as_ptr() as *const u8,
        c"Move medium attached".as_ptr() as *const u8,
        c"Read(12)".as_ptr() as *const u8,
        c"Play track relative(12)".as_ptr() as *const u8,
        c"Write(12)".as_ptr() as *const u8,
        core::ptr::null::<u8>(),
        c"Erase(12), Get Performance".as_ptr() as *const u8,
        c"Read DVD structure".as_ptr() as *const u8,
        c"Write and verify(12)".as_ptr() as *const u8,
        c"Verify(12)".as_ptr() as *const u8,
        c"Search data high(12)".as_ptr() as *const u8,
        c"Search data equal(12)".as_ptr() as *const u8,
        c"Search data low(12)".as_ptr() as *const u8,
        c"Set limits(12)".as_ptr() as *const u8,
        c"Read element status attached".as_ptr() as *const u8,
        c"Security protocol out".as_ptr() as *const u8,
        c"Send volume tag, set streaming".as_ptr() as *const u8,
        c"Read defect data(12)".as_ptr() as *const u8,
        c"Read element status".as_ptr() as *const u8,
        c"Read CD msf".as_ptr() as *const u8,
        c"Redundancy group (in), Scan".as_ptr() as *const u8,
        c"Redundancy group (out), Set cd-rom speed".as_ptr() as *const u8,
        c"Spare (in), Play cd".as_ptr() as *const u8,
        c"Spare (out), Mechanism status".as_ptr() as *const u8,
        c"Volume set (in), Read cd".as_ptr() as *const u8,
        c"Volume set (out), Send DVD structure".as_ptr() as *const u8,
    ],
);

static maint_in_arr: __SlateAlign16<[value_name_pair; 8]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x5i32;
            __t0.name = c"Report identifying information".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0xai32;
            __t1.name = c"Report target port groups".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0xbi32;
            __t2.name = c"Report aliases".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0xci32;
            __t3.name = c"Report supported operation codes".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = 0xdi32;
            __t4.name = c"Report supported task management functions".as_ptr()
                as *const u8;
            __t4
        },
        {
            let mut __t5: value_name_pair = unsafe { core::mem::zeroed() };
            __t5.value = 0xei32;
            __t5.name = c"Report priority".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: value_name_pair = unsafe { core::mem::zeroed() };
            __t6.value = 0xfi32;
            __t6.name = c"Report timestamp".as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: value_name_pair = unsafe { core::mem::zeroed() };
            __t7.value = 0x10i32;
            __t7.name = c"Management protocol in".as_ptr() as *const u8;
            __t7
        },
    ],
);

static maint_out_arr: __SlateAlign16<[value_name_pair; 7]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x6i32;
            __t0.name = c"Set identifying information".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0xai32;
            __t1.name = c"Set target port groups".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0xbi32;
            __t2.name = c"Change aliases".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0xci32;
            __t3.name = c"Remove I_T nexus".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = 0xei32;
            __t4.name = c"Set priority".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: value_name_pair = unsafe { core::mem::zeroed() };
            __t5.value = 0xfi32;
            __t5.name = c"Set timestamp".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: value_name_pair = unsafe { core::mem::zeroed() };
            __t6.value = 0x10i32;
            __t6.name = c"Management protocol out".as_ptr() as *const u8;
            __t6
        },
    ],
);

static serv_in12_arr: __SlateAlign16<[value_name_pair; 1]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x1i32;
            __t0.name = c"Read media serial number".as_ptr() as *const u8;
            __t0
        },
    ],
);

static serv_out12_arr: __SlateAlign16<[value_name_pair; 1]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = -1i32;
            __t0.name = c"dummy entry".as_ptr() as *const u8;
            __t0
        },
    ],
);

static serv_bidi_arr: __SlateAlign16<[value_name_pair; 1]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = -1i32;
            __t0.name = c"dummy entry".as_ptr() as *const u8;
            __t0
        },
    ],
);

static serv_in16_arr: __SlateAlign16<[value_name_pair; 4]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x10i32;
            __t0.name = c"Read capacity(16)".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x11i32;
            __t1.name = c"Read long(16)".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0x12i32;
            __t2.name = c"Get LBA status".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0x13i32;
            __t3.name = c"Report referrals".as_ptr() as *const u8;
            __t3
        },
    ],
);

static serv_out16_arr: __SlateAlign16<[value_name_pair; 2]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x11i32;
            __t0.name = c"Write long(16)".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x1fi32;
            __t1.name = c"Notify data transfer device(16)".as_ptr() as *const u8;
            __t1
        },
    ],
);

static pr_in_arr: __SlateAlign16<[value_name_pair; 4]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x0i32;
            __t0.name = c"Persistent reserve in, read keys".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x1i32;
            __t1.name = c"Persistent reserve in, read reservation".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0x2i32;
            __t2.name = c"Persistent reserve in, report capabilities".as_ptr()
                as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0x3i32;
            __t3.name = c"Persistent reserve in, read full status".as_ptr() as *const u8;
            __t3
        },
    ],
);

static pr_out_arr: __SlateAlign16<[value_name_pair; 8]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x0i32;
            __t0.name = c"Persistent reserve out, register".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x1i32;
            __t1.name = c"Persistent reserve out, reserve".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0x2i32;
            __t2.name = c"Persistent reserve out, release".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0x3i32;
            __t3.name = c"Persistent reserve out, clear".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = 0x4i32;
            __t4.name = c"Persistent reserve out, preempt".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: value_name_pair = unsafe { core::mem::zeroed() };
            __t5.value = 0x5i32;
            __t5.name = c"Persistent reserve out, preempt and abort".as_ptr()
                as *const u8;
            __t5
        },
        {
            let mut __t6: value_name_pair = unsafe { core::mem::zeroed() };
            __t6.value = 0x6i32;
            __t6.name = c"Persistent reserve out, register and ignore existing key"
                .as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: value_name_pair = unsafe { core::mem::zeroed() };
            __t7.value = 0x7i32;
            __t7.name = c"Persistent reserve out, register and move".as_ptr()
                as *const u8;
            __t7
        },
    ],
);

// SPC-4 rev 34 renamed the Extended Copy opcode to Third Party Copy Out.
// LID1 (List Identifier length: 1 byte) is the Extended Copy found in SPC-2
// and SPC-3
static tpc_out_arr: __SlateAlign16<[value_name_pair; 5]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x0i32;
            __t0.name = c"Extended copy(LID1)".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x1i32;
            __t1.name = c"Extended copy(LID4)".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0x10i32;
            __t2.name = c"Populate token".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0x11i32;
            __t3.name = c"Write using token".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = 0x1ci32;
            __t4.name = c"Copy operation abort".as_ptr() as *const u8;
            __t4
        },
    ],
);

static tpc_in_arr: __SlateAlign16<[value_name_pair; 8]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x0i32;
            __t0.name = c"Receive copy status(LID1)".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x1i32;
            __t1.name = c"Receive copy data(LID1)".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0x3i32;
            __t2.name = c"Receive copy operating parameters".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0x4i32;
            __t3.name = c"Receive copy failure details(LID1)".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = 0x5i32;
            __t4.name = c"Receive copy status(LID4)".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: value_name_pair = unsafe { core::mem::zeroed() };
            __t5.value = 0x6i32;
            __t5.name = c"Receive copy data(LID4)".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: value_name_pair = unsafe { core::mem::zeroed() };
            __t6.value = 0x7i32;
            __t6.name = c"Receive ROD token information".as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: value_name_pair = unsafe { core::mem::zeroed() };
            __t7.value = 0x8i32;
            __t7.name = c"Report all ROD tokens".as_ptr() as *const u8;
            __t7
        },
    ],
);

static variable_length_arr: __SlateAlign16<[value_name_pair; 36]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = 0x1i32;
            __t0.name = c"Rebuild(32)".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = 0x2i32;
            __t1.name = c"Regenerate(32)".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = 0x3i32;
            __t2.name = c"Xdread(32)".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = 0x4i32;
            __t3.name = c"Xdwrite(32)".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = 0x5i32;
            __t4.name = c"Xdwrite extended(32)".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: value_name_pair = unsafe { core::mem::zeroed() };
            __t5.value = 0x6i32;
            __t5.name = c"Xpwrite(32)".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: value_name_pair = unsafe { core::mem::zeroed() };
            __t6.value = 0x7i32;
            __t6.name = c"Xdwriteread(32)".as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: value_name_pair = unsafe { core::mem::zeroed() };
            __t7.value = 0x8i32;
            __t7.name = c"Xdwrite extended(64)".as_ptr() as *const u8;
            __t7
        },
        {
            let mut __t8: value_name_pair = unsafe { core::mem::zeroed() };
            __t8.value = 0x9i32;
            __t8.name = c"Read(32)".as_ptr() as *const u8;
            __t8
        },
        {
            let mut __t9: value_name_pair = unsafe { core::mem::zeroed() };
            __t9.value = 0xai32;
            __t9.name = c"Verify(32)".as_ptr() as *const u8;
            __t9
        },
        {
            let mut __t10: value_name_pair = unsafe { core::mem::zeroed() };
            __t10.value = 0xbi32;
            __t10.name = c"Write(32)".as_ptr() as *const u8;
            __t10
        },
        {
            let mut __t11: value_name_pair = unsafe { core::mem::zeroed() };
            __t11.value = 0xci32;
            __t11.name = c"Write an verify(32)".as_ptr() as *const u8;
            __t11
        },
        {
            let mut __t12: value_name_pair = unsafe { core::mem::zeroed() };
            __t12.value = 0xdi32;
            __t12.name = c"Write same(32)".as_ptr() as *const u8;
            __t12
        },
        {
            let mut __t13: value_name_pair = unsafe { core::mem::zeroed() };
            __t13.value = 0x8801i32;
            __t13.name = c"Format OSD".as_ptr() as *const u8;
            __t13
        },
        {
            let mut __t14: value_name_pair = unsafe { core::mem::zeroed() };
            __t14.value = 0x8802i32;
            __t14.name = c"Create (osd)".as_ptr() as *const u8;
            __t14
        },
        {
            let mut __t15: value_name_pair = unsafe { core::mem::zeroed() };
            __t15.value = 0x8803i32;
            __t15.name = c"List (osd)".as_ptr() as *const u8;
            __t15
        },
        {
            let mut __t16: value_name_pair = unsafe { core::mem::zeroed() };
            __t16.value = 0x8805i32;
            __t16.name = c"Read (osd)".as_ptr() as *const u8;
            __t16
        },
        {
            let mut __t17: value_name_pair = unsafe { core::mem::zeroed() };
            __t17.value = 0x8806i32;
            __t17.name = c"Write (osd)".as_ptr() as *const u8;
            __t17
        },
        {
            let mut __t18: value_name_pair = unsafe { core::mem::zeroed() };
            __t18.value = 0x8807i32;
            __t18.name = c"Append (osd)".as_ptr() as *const u8;
            __t18
        },
        {
            let mut __t19: value_name_pair = unsafe { core::mem::zeroed() };
            __t19.value = 0x8808i32;
            __t19.name = c"Flush (osd)".as_ptr() as *const u8;
            __t19
        },
        {
            let mut __t20: value_name_pair = unsafe { core::mem::zeroed() };
            __t20.value = 0x880ai32;
            __t20.name = c"Remove (osd)".as_ptr() as *const u8;
            __t20
        },
        {
            let mut __t21: value_name_pair = unsafe { core::mem::zeroed() };
            __t21.value = 0x880bi32;
            __t21.name = c"Create partition (osd)".as_ptr() as *const u8;
            __t21
        },
        {
            let mut __t22: value_name_pair = unsafe { core::mem::zeroed() };
            __t22.value = 0x880ci32;
            __t22.name = c"Remove partition (osd)".as_ptr() as *const u8;
            __t22
        },
        {
            let mut __t23: value_name_pair = unsafe { core::mem::zeroed() };
            __t23.value = 0x880ei32;
            __t23.name = c"Get attributes (osd)".as_ptr() as *const u8;
            __t23
        },
        {
            let mut __t24: value_name_pair = unsafe { core::mem::zeroed() };
            __t24.value = 0x880fi32;
            __t24.name = c"Set attributes (osd)".as_ptr() as *const u8;
            __t24
        },
        {
            let mut __t25: value_name_pair = unsafe { core::mem::zeroed() };
            __t25.value = 0x8812i32;
            __t25.name = c"Create and write (osd)".as_ptr() as *const u8;
            __t25
        },
        {
            let mut __t26: value_name_pair = unsafe { core::mem::zeroed() };
            __t26.value = 0x8815i32;
            __t26.name = c"Create collection (osd)".as_ptr() as *const u8;
            __t26
        },
        {
            let mut __t27: value_name_pair = unsafe { core::mem::zeroed() };
            __t27.value = 0x8816i32;
            __t27.name = c"Remove collection (osd)".as_ptr() as *const u8;
            __t27
        },
        {
            let mut __t28: value_name_pair = unsafe { core::mem::zeroed() };
            __t28.value = 0x8817i32;
            __t28.name = c"List collection (osd)".as_ptr() as *const u8;
            __t28
        },
        {
            let mut __t29: value_name_pair = unsafe { core::mem::zeroed() };
            __t29.value = 0x8818i32;
            __t29.name = c"Set key (osd)".as_ptr() as *const u8;
            __t29
        },
        {
            let mut __t30: value_name_pair = unsafe { core::mem::zeroed() };
            __t30.value = 0x8819i32;
            __t30.name = c"Set master key (osd)".as_ptr() as *const u8;
            __t30
        },
        {
            let mut __t31: value_name_pair = unsafe { core::mem::zeroed() };
            __t31.value = 0x881ai32;
            __t31.name = c"Flush collection (osd)".as_ptr() as *const u8;
            __t31
        },
        {
            let mut __t32: value_name_pair = unsafe { core::mem::zeroed() };
            __t32.value = 0x881bi32;
            __t32.name = c"Flush partition (osd)".as_ptr() as *const u8;
            __t32
        },
        {
            let mut __t33: value_name_pair = unsafe { core::mem::zeroed() };
            __t33.value = 0x881ci32;
            __t33.name = c"Flush OSD".as_ptr() as *const u8;
            __t33
        },
        {
            let mut __t34: value_name_pair = unsafe { core::mem::zeroed() };
            __t34.value = 0x8f7ei32;
            __t34.name = c"Perform SCSI command (osd)".as_ptr() as *const u8;
            __t34
        },
        {
            let mut __t35: value_name_pair = unsafe { core::mem::zeroed() };
            __t35.value = 0x8f7fi32;
            __t35.name = c"Perform task management function (osd)".as_ptr() as *const u8;
            __t35
        },
    ],
);

static mut sa_names_arr: __SlateAlign16<[sa_name_list; 13]> = __SlateAlign16(
    [
        {
            let mut __t0: sa_name_list = unsafe { core::mem::zeroed() };
            __t0.opcode = 0x7fi32;
            __t0.arr = core::ptr::addr_of!(variable_length_arr.0)
                as *const value_name_pair;
            __t0.arr_sz = ((core::mem::size_of::<[value_name_pair; 36]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_245>() as i32) as u64,
                ) as i32;
            __t0
        },
        {
            let mut __t1: sa_name_list = unsafe { core::mem::zeroed() };
            __t1.opcode = 0xa3i32;
            __t1.arr = core::ptr::addr_of!(maint_in_arr.0) as *const value_name_pair;
            __t1.arr_sz = ((core::mem::size_of::<[value_name_pair; 8]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_246>() as i32) as u64,
                ) as i32;
            __t1
        },
        {
            let mut __t2: sa_name_list = unsafe { core::mem::zeroed() };
            __t2.opcode = 0xa4i32;
            __t2.arr = core::ptr::addr_of!(maint_out_arr.0) as *const value_name_pair;
            __t2.arr_sz = ((core::mem::size_of::<[value_name_pair; 7]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_247>() as i32) as u64,
                ) as i32;
            __t2
        },
        {
            let mut __t3: sa_name_list = unsafe { core::mem::zeroed() };
            __t3.opcode = 0x5ei32;
            __t3.arr = core::ptr::addr_of!(pr_in_arr.0) as *const value_name_pair;
            __t3.arr_sz = ((core::mem::size_of::<[value_name_pair; 4]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_248>() as i32) as u64,
                ) as i32;
            __t3
        },
        {
            let mut __t4: sa_name_list = unsafe { core::mem::zeroed() };
            __t4.opcode = 0x5fi32;
            __t4.arr = core::ptr::addr_of!(pr_out_arr.0) as *const value_name_pair;
            __t4.arr_sz = ((core::mem::size_of::<[value_name_pair; 8]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_249>() as i32) as u64,
                ) as i32;
            __t4
        },
        {
            let mut __t5: sa_name_list = unsafe { core::mem::zeroed() };
            __t5.opcode = 0xabi32;
            __t5.arr = core::ptr::addr_of!(serv_in12_arr.0) as *const value_name_pair;
            __t5.arr_sz = ((core::mem::size_of::<[value_name_pair; 1]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_250>() as i32) as u64,
                ) as i32;
            __t5
        },
        {
            let mut __t6: sa_name_list = unsafe { core::mem::zeroed() };
            __t6.opcode = 0xa9i32;
            __t6.arr = core::ptr::addr_of!(serv_out12_arr.0) as *const value_name_pair;
            __t6.arr_sz = ((core::mem::size_of::<[value_name_pair; 1]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_251>() as i32) as u64,
                ) as i32;
            __t6
        },
        {
            let mut __t7: sa_name_list = unsafe { core::mem::zeroed() };
            __t7.opcode = 0x9di32;
            __t7.arr = core::ptr::addr_of!(serv_bidi_arr.0) as *const value_name_pair;
            __t7.arr_sz = ((core::mem::size_of::<[value_name_pair; 1]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_252>() as i32) as u64,
                ) as i32;
            __t7
        },
        {
            let mut __t8: sa_name_list = unsafe { core::mem::zeroed() };
            __t8.opcode = 0x9ei32;
            __t8.arr = core::ptr::addr_of!(serv_in16_arr.0) as *const value_name_pair;
            __t8.arr_sz = ((core::mem::size_of::<[value_name_pair; 4]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_253>() as i32) as u64,
                ) as i32;
            __t8
        },
        {
            let mut __t9: sa_name_list = unsafe { core::mem::zeroed() };
            __t9.opcode = 0x9fi32;
            __t9.arr = core::ptr::addr_of!(serv_out16_arr.0) as *const value_name_pair;
            __t9.arr_sz = ((core::mem::size_of::<[value_name_pair; 2]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_254>() as i32) as u64,
                ) as i32;
            __t9
        },
        {
            let mut __t10: sa_name_list = unsafe { core::mem::zeroed() };
            __t10.opcode = 0x84i32;
            __t10.arr = core::ptr::addr_of!(tpc_in_arr.0) as *const value_name_pair;
            __t10.arr_sz = ((core::mem::size_of::<[value_name_pair; 8]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_255>() as i32) as u64,
                ) as i32;
            __t10
        },
        {
            let mut __t11: sa_name_list = unsafe { core::mem::zeroed() };
            __t11.opcode = 0x83i32;
            __t11.arr = core::ptr::addr_of!(tpc_out_arr.0) as *const value_name_pair;
            __t11.arr_sz = ((core::mem::size_of::<[value_name_pair; 5]>() as u64)
                    / (core::mem::size_of::<value_name_pair>() as u64))
                .wrapping_add(
                    (core::mem::size_of::<__SlateRecord_constants_c_256>() as i32) as u64,
                ) as i32;
            __t11
        },
        {
            let mut __t12: sa_name_list = unsafe { core::mem::zeroed() };
            __t12.opcode = 0i32;
            __t12.arr = core::ptr::null::<value_name_pair>();
            __t12.arr_sz = 0i32;
            __t12
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn scsi_opcode_sa_name(
    opcode: i32,
    service_action: i32,
    cdb_name: *mut *const u8,
    sa_name: *mut *const u8,
) -> bool {
    let mut sa_name_ptr: *mut sa_name_list = core::ptr::null_mut();
    let mut arr: *const value_name_pair = core::ptr::null::<value_name_pair>();
    let mut arr_sz: i32 = 0;
    let mut k: i32 = 0;
    unsafe {
        *cdb_name = core::ptr::null::<u8>();
    }
    if opcode >= VENDOR_SPECIFIC_CDB {
        return false;
    }
    if (opcode as u64) < ARRAY_SIZE__7!() {
        unsafe {
            *cdb_name = cdb_byte0_names.0[opcode as usize];
        }
    }
    sa_name_ptr = unsafe {
        core::ptr::addr_of_mut!(sa_names_arr.0) as *mut sa_name_list
    };
    while !::slate_support::opaque_is_null(unsafe { (*sa_name_ptr).arr }) {
        if (unsafe { (*sa_name_ptr).opcode }) == opcode {
            arr = unsafe { (*sa_name_ptr).arr };
            arr_sz = unsafe { (*sa_name_ptr).arr_sz };
            break;
        }
        sa_name_ptr = sa_name_ptr.wrapping_offset(1 as isize);
    }
    if ::slate_support::opaque_is_null(arr) {
        return false;
    }
    k = 0;
    while k < arr_sz {
        if service_action == unsafe { (*arr).value } {
            break;
        }
        k = k.wrapping_add(1);
        arr = arr.wrapping_offset(1 as isize);
    }
    if k < arr_sz {
        unsafe {
            *sa_name = (*arr).name;
        }
    }
    true
}

#[repr(C)]
#[derive(Clone, Copy)]
struct error_info {
    /// 0x0302 looks better than 0x03,0x02
    code12: u16,
    size: u16,
}

/// There are 700+ entries in this table. To save space, we don't store
/// (code, pointer) pairs, which would make sizeof(struct
/// error_info)==16 on 64 bits. Rather, the second element just stores
/// the size (including \0) of the corresponding string, and we use the
/// sum of these to get the appropriate offset into additional_text
/// defined below. This approach saves 12 bytes per entry.
static additional: __SlateAlign16<[error_info; 756]> = __SlateAlign16(
    [
        error_info {
            code12: 0x0000u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x0001u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x0002u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x0003u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x0004u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x0005u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x0006u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x0007u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x0011u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x0012u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x0013u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x0014u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x0015u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x0016u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x0017u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x0018u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x0019u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x001au16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x001bu16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x001cu16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x001du16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x001eu16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x001fu16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x0020u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x0021u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x0022u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x0100u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x0200u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x0300u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x0301u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x0302u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x0400u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x0401u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x0402u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x0403u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x0404u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x0405u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x0406u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x0407u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x0408u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x0409u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x040au16,
            size: core::mem::size_of::<[u8; 64]>() as u16,
        },
        error_info {
            code12: 0x040bu16,
            size: core::mem::size_of::<[u8; 58]>() as u16,
        },
        error_info {
            code12: 0x040cu16,
            size: core::mem::size_of::<[u8; 62]>() as u16,
        },
        error_info {
            code12: 0x040du16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x040eu16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x0410u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x0411u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x0412u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x0413u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x0414u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x0415u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x0416u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x0417u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x0418u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x0419u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x041au16,
            size: core::mem::size_of::<[u8; 60]>() as u16,
        },
        error_info {
            code12: 0x041bu16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x041cu16,
            size: core::mem::size_of::<[u8; 61]>() as u16,
        },
        error_info {
            code12: 0x041du16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x041eu16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x041fu16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x0420u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x0421u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x0422u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x0423u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x0424u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x0425u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x0500u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x0600u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x0700u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x0800u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x0801u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x0802u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x0803u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x0804u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x0900u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x0901u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x0902u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x0903u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x0904u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x0905u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x0a00u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x0b00u16,
            size: core::mem::size_of::<[u8; 8]>() as u16,
        },
        error_info {
            code12: 0x0b01u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x0b02u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x0b03u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x0b04u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x0b05u16,
            size: core::mem::size_of::<[u8; 55]>() as u16,
        },
        error_info {
            code12: 0x0b06u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x0b07u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x0b08u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x0b09u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x0b0au16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x0b0bu16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x0b0cu16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x0b0du16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x0b0eu16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x0b0fu16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x0b10u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x0b11u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x0b12u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x0b13u16,
            size: core::mem::size_of::<[u8; 57]>() as u16,
        },
        error_info {
            code12: 0x0b14u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x0c00u16,
            size: core::mem::size_of::<[u8; 12]>() as u16,
        },
        error_info {
            code12: 0x0c01u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x0c02u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x0c03u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x0c04u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x0c05u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x0c06u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x0c07u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x0c08u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x0c09u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x0c0au16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x0c0bu16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x0c0cu16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x0c0du16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x0c0eu16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x0c0fu16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x0c10u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x0c11u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x0c12u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x0d00u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x0d01u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x0d02u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x0d03u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x0d04u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x0d05u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x0e00u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x0e01u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x0e02u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x0e03u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x1000u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x1001u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x1002u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x1003u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x1004u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x1005u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x1100u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x1101u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x1102u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x1103u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x1104u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x1105u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x1106u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x1107u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x1108u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x1109u16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x110au16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x110bu16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x110cu16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x110du16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x110eu16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x110fu16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x1110u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x1111u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x1112u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x1113u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x1114u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x1115u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x1200u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x1300u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x1400u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x1401u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x1402u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x1403u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x1404u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x1405u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x1406u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x1407u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x1500u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x1501u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x1502u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x1600u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x1601u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x1602u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x1603u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x1604u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x1700u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x1701u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x1702u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x1703u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x1704u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x1705u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x1706u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x1707u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x1708u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x1709u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x1800u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x1801u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x1802u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x1803u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x1804u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x1805u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x1806u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x1807u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x1808u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x1900u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x1901u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x1902u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x1903u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x1a00u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x1b00u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x1c00u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x1c01u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x1c02u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x1d00u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x1d01u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x1e00u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x1f00u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x2000u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x2001u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x2002u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x2003u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x2004u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x2005u16,
            size: core::mem::size_of::<[u8; 9]>() as u16,
        },
        error_info {
            code12: 0x2006u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x2007u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x2008u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x2009u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x200au16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x200bu16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x200cu16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x200du16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x200eu16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x200fu16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2100u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x2101u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2102u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x2103u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2104u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2105u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x2106u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x2107u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2108u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x2109u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x2200u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x2300u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x2301u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x2302u16,
            size: core::mem::size_of::<[u8; 58]>() as u16,
        },
        error_info {
            code12: 0x2303u16,
            size: core::mem::size_of::<[u8; 65]>() as u16,
        },
        error_info {
            code12: 0x2304u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x2305u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x2306u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x2307u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x2308u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x2309u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x230au16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x2400u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x2401u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x2402u16,
            size: core::mem::size_of::<[u8; 9]>() as u16,
        },
        error_info {
            code12: 0x2403u16,
            size: core::mem::size_of::<[u8; 9]>() as u16,
        },
        error_info {
            code12: 0x2404u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x2405u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x2406u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x2407u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x2408u16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x2409u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x2500u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x2600u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2601u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2602u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2603u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x2604u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x2605u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x2606u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x2607u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x2608u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x2609u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x260au16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x260bu16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x260cu16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x260du16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x260eu16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x260fu16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x2610u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x2611u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x2612u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x2613u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x2614u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2615u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x2616u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x2700u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x2701u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x2702u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x2703u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x2704u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x2705u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2706u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x2707u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x2708u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x2800u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x2801u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2802u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x2803u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x2900u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x2901u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x2902u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2903u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x2904u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x2905u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x2906u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2907u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2a00u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x2a01u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2a02u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x2a03u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x2a04u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x2a05u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x2a06u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2a07u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x2a08u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x2a09u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x2a0au16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2a0bu16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2a0cu16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x2a0du16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x2a10u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x2a11u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x2a12u16,
            size: core::mem::size_of::<[u8; 60]>() as u16,
        },
        error_info {
            code12: 0x2a13u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x2a14u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x2a15u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x2a16u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x2b00u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x2c00u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x2c01u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x2c02u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x2c03u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2c04u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x2c05u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2c06u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x2c07u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x2c08u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x2c09u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x2c0au16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x2c0bu16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x2c0cu16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2c0du16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2c0eu16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x2c0fu16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x2c10u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x2c11u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x2c12u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x2c13u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x2d00u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x2e00u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x2e01u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2e02u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2e03u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x2f00u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x2f01u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x2f02u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x2f03u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x3000u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3001u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x3002u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x3003u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x3004u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x3005u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x3006u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x3007u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x3008u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x3009u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x300au16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x300cu16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x300du16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3010u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x3011u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3012u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3013u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3100u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3101u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x3102u16,
            size: core::mem::size_of::<[u8; 45]>() as u16,
        },
        error_info {
            code12: 0x3103u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3104u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x3105u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x3200u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x3201u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x3300u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x3400u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x3500u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x3501u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3502u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3503u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x3504u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x3505u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x3600u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3700u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x3800u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x3802u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x3804u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3806u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3807u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x3808u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3900u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x3a00u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x3a01u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x3a02u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3a03u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3a04u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x3b00u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x3b01u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x3b02u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x3b03u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x3b04u16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x3b05u16,
            size: core::mem::size_of::<[u8; 10]>() as u16,
        },
        error_info {
            code12: 0x3b06u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x3b07u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3b08u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x3b09u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3b0au16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3b0bu16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x3b0cu16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x3b0du16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x3b0eu16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x3b0fu16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x3b11u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3b12u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3b13u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3b14u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x3b15u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3b16u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x3b17u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x3b18u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x3b19u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x3b1au16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x3b1bu16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3b1cu16,
            size: core::mem::size_of::<[u8; 59]>() as u16,
        },
        error_info {
            code12: 0x3b20u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x3d00u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x3e00u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x3e01u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x3e02u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3e03u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x3e04u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x3f00u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x3f01u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x3f02u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x3f03u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3f04u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x3f05u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x3f06u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x3f07u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3f08u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x3f09u16,
            size: core::mem::size_of::<[u8; 14]>() as u16,
        },
        error_info {
            code12: 0x3f0au16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3f0bu16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x3f0cu16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x3f0du16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x3f0eu16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x3f0fu16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3f10u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x3f11u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x3f12u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x3f13u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3f14u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x3f15u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x3f16u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x3f17u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x3f18u16,
            size: core::mem::size_of::<[u8; 15]>() as u16,
        },
        error_info {
            code12: 0x3f19u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x3f1au16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x4300u16,
            size: core::mem::size_of::<[u8; 14]>() as u16,
        },
        error_info {
            code12: 0x4400u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x4401u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x4471u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x4500u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x4600u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x4700u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x4701u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x4702u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x4703u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x4704u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x4705u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x4706u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x477fu16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x4800u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x4900u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x4a00u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x4b00u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x4b01u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x4b02u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x4b03u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x4b04u16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x4b05u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x4b06u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x4b07u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x4b08u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x4b09u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x4b0au16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x4b0bu16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x4b0cu16,
            size: core::mem::size_of::<[u8; 55]>() as u16,
        },
        error_info {
            code12: 0x4b0du16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x4b0eu16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x4b0fu16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x4b10u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x4b11u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x4b12u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x4b13u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x4b14u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x4b15u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x4c00u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x4e00u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x5000u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x5001u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x5002u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x5100u16,
            size: core::mem::size_of::<[u8; 14]>() as u16,
        },
        error_info {
            code12: 0x5101u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5200u16,
            size: core::mem::size_of::<[u8; 16]>() as u16,
        },
        error_info {
            code12: 0x5300u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x5301u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x5302u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x5303u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x5304u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x5305u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x5306u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x5307u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x5308u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x5309u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x530au16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x530bu16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x530cu16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x530du16,
            size: core::mem::size_of::<[u8; 58]>() as u16,
        },
        error_info {
            code12: 0x5400u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x5500u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x5501u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x5502u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x5503u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x5504u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x5505u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x5506u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x5507u16,
            size: core::mem::size_of::<[u8; 12]>() as u16,
        },
        error_info {
            code12: 0x5508u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x5509u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x550au16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x550bu16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x550cu16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x550du16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x550eu16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x550fu16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5510u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x5511u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x5700u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x5800u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x5900u16,
            size: core::mem::size_of::<[u8; 19]>() as u16,
        },
        error_info {
            code12: 0x5a00u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x5a01u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x5a02u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x5a03u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x5b00u16,
            size: core::mem::size_of::<[u8; 14]>() as u16,
        },
        error_info {
            code12: 0x5b01u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x5b02u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x5b03u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x5c00u16,
            size: core::mem::size_of::<[u8; 18]>() as u16,
        },
        error_info {
            code12: 0x5c01u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x5c02u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x5d00u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x5d01u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x5d02u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d03u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d10u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d11u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d12u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d13u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d14u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d15u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d16u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d17u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d18u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d19u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x5d1au16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d1bu16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d1cu16,
            size: core::mem::size_of::<[u8; 57]>() as u16,
        },
        error_info {
            code12: 0x5d20u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x5d21u16,
            size: core::mem::size_of::<[u8; 55]>() as u16,
        },
        error_info {
            code12: 0x5d22u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d23u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d24u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d25u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d26u16,
            size: core::mem::size_of::<[u8; 55]>() as u16,
        },
        error_info {
            code12: 0x5d27u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d28u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d29u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d2au16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d2bu16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d2cu16,
            size: core::mem::size_of::<[u8; 59]>() as u16,
        },
        error_info {
            code12: 0x5d30u16,
            size: core::mem::size_of::<[u8; 58]>() as u16,
        },
        error_info {
            code12: 0x5d31u16,
            size: core::mem::size_of::<[u8; 57]>() as u16,
        },
        error_info {
            code12: 0x5d32u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x5d33u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x5d34u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x5d35u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d36u16,
            size: core::mem::size_of::<[u8; 57]>() as u16,
        },
        error_info {
            code12: 0x5d37u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d38u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d39u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d3au16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d3bu16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d3cu16,
            size: core::mem::size_of::<[u8; 61]>() as u16,
        },
        error_info {
            code12: 0x5d40u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d41u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x5d42u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d43u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d44u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d45u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5d46u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x5d47u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x5d48u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x5d49u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d4au16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5d4bu16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x5d4cu16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d50u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d51u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d52u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d53u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d54u16,
            size: core::mem::size_of::<[u8; 51]>() as u16,
        },
        error_info {
            code12: 0x5d55u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x5d56u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d57u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5d58u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5d59u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d5au16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x5d5bu16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5d5cu16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x5d60u16,
            size: core::mem::size_of::<[u8; 54]>() as u16,
        },
        error_info {
            code12: 0x5d61u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d62u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d63u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d64u16,
            size: core::mem::size_of::<[u8; 52]>() as u16,
        },
        error_info {
            code12: 0x5d65u16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d66u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x5d67u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d68u16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d69u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x5d6au16,
            size: core::mem::size_of::<[u8; 49]>() as u16,
        },
        error_info {
            code12: 0x5d6bu16,
            size: core::mem::size_of::<[u8; 47]>() as u16,
        },
        error_info {
            code12: 0x5d6cu16,
            size: core::mem::size_of::<[u8; 57]>() as u16,
        },
        error_info {
            code12: 0x5d73u16,
            size: core::mem::size_of::<[u8; 44]>() as u16,
        },
        error_info {
            code12: 0x5dffu16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x5e00u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x5e01u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x5e02u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x5e03u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x5e04u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x5e05u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x5e06u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x5e07u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x5e08u16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x5e09u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x5e0au16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x5e41u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x5e42u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x5e43u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x5e45u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x5e47u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x6000u16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x6100u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x6101u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x6102u16,
            size: core::mem::size_of::<[u8; 13]>() as u16,
        },
        error_info {
            code12: 0x6200u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x6300u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x6301u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x6400u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x6401u16,
            size: core::mem::size_of::<[u8; 20]>() as u16,
        },
        error_info {
            code12: 0x6500u16,
            size: core::mem::size_of::<[u8; 14]>() as u16,
        },
        error_info {
            code12: 0x6600u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x6601u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x6602u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x6603u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x6700u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x6701u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x6702u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x6703u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x6704u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x6705u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x6706u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x6707u16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x6708u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x6709u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x670au16,
            size: core::mem::size_of::<[u8; 38]>() as u16,
        },
        error_info {
            code12: 0x670bu16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x670cu16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x670du16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x6800u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x6801u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x6900u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x6901u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x6902u16,
            size: core::mem::size_of::<[u8; 21]>() as u16,
        },
        error_info {
            code12: 0x6a00u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x6b00u16,
            size: core::mem::size_of::<[u8; 26]>() as u16,
        },
        error_info {
            code12: 0x6b01u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x6b02u16,
            size: core::mem::size_of::<[u8; 27]>() as u16,
        },
        error_info {
            code12: 0x6c00u16,
            size: core::mem::size_of::<[u8; 25]>() as u16,
        },
        error_info {
            code12: 0x6d00u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x6e00u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x6f00u16,
            size: core::mem::size_of::<[u8; 62]>() as u16,
        },
        error_info {
            code12: 0x6f01u16,
            size: core::mem::size_of::<[u8; 55]>() as u16,
        },
        error_info {
            code12: 0x6f02u16,
            size: core::mem::size_of::<[u8; 59]>() as u16,
        },
        error_info {
            code12: 0x6f03u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x6f04u16,
            size: core::mem::size_of::<[u8; 55]>() as u16,
        },
        error_info {
            code12: 0x6f05u16,
            size: core::mem::size_of::<[u8; 56]>() as u16,
        },
        error_info {
            code12: 0x6f06u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x6f07u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x6f08u16,
            size: core::mem::size_of::<[u8; 24]>() as u16,
        },
        error_info {
            code12: 0x6f09u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x6f0au16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x7100u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x7200u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x7201u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x7202u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x7203u16,
            size: core::mem::size_of::<[u8; 53]>() as u16,
        },
        error_info {
            code12: 0x7204u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x7205u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x7206u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x7207u16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x7300u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x7301u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x7302u16,
            size: core::mem::size_of::<[u8; 31]>() as u16,
        },
        error_info {
            code12: 0x7303u16,
            size: core::mem::size_of::<[u8; 29]>() as u16,
        },
        error_info {
            code12: 0x7304u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x7305u16,
            size: core::mem::size_of::<[u8; 28]>() as u16,
        },
        error_info {
            code12: 0x7306u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x7310u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x7311u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x7317u16,
            size: core::mem::size_of::<[u8; 12]>() as u16,
        },
        error_info {
            code12: 0x7400u16,
            size: core::mem::size_of::<[u8; 15]>() as u16,
        },
        error_info {
            code12: 0x7401u16,
            size: core::mem::size_of::<[u8; 23]>() as u16,
        },
        error_info {
            code12: 0x7402u16,
            size: core::mem::size_of::<[u8; 46]>() as u16,
        },
        error_info {
            code12: 0x7403u16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x7404u16,
            size: core::mem::size_of::<[u8; 42]>() as u16,
        },
        error_info {
            code12: 0x7405u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x7406u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x7407u16,
            size: core::mem::size_of::<[u8; 34]>() as u16,
        },
        error_info {
            code12: 0x7408u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x7409u16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x740au16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x740bu16,
            size: core::mem::size_of::<[u8; 32]>() as u16,
        },
        error_info {
            code12: 0x740cu16,
            size: core::mem::size_of::<[u8; 33]>() as u16,
        },
        error_info {
            code12: 0x740du16,
            size: core::mem::size_of::<[u8; 30]>() as u16,
        },
        error_info {
            code12: 0x7410u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x7411u16,
            size: core::mem::size_of::<[u8; 37]>() as u16,
        },
        error_info {
            code12: 0x7412u16,
            size: core::mem::size_of::<[u8; 17]>() as u16,
        },
        error_info {
            code12: 0x7421u16,
            size: core::mem::size_of::<[u8; 40]>() as u16,
        },
        error_info {
            code12: 0x7430u16,
            size: core::mem::size_of::<[u8; 36]>() as u16,
        },
        error_info {
            code12: 0x7440u16,
            size: core::mem::size_of::<[u8; 22]>() as u16,
        },
        error_info {
            code12: 0x7461u16,
            size: core::mem::size_of::<[u8; 50]>() as u16,
        },
        error_info {
            code12: 0x7462u16,
            size: core::mem::size_of::<[u8; 43]>() as u16,
        },
        error_info {
            code12: 0x7463u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x7464u16,
            size: core::mem::size_of::<[u8; 48]>() as u16,
        },
        error_info {
            code12: 0x746eu16,
            size: core::mem::size_of::<[u8; 41]>() as u16,
        },
        error_info {
            code12: 0x746fu16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
        error_info {
            code12: 0x7471u16,
            size: core::mem::size_of::<[u8; 35]>() as u16,
        },
        error_info {
            code12: 0x7479u16,
            size: core::mem::size_of::<[u8; 39]>() as u16,
        },
    ],
);

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_scsi_sense_key_string: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_scsi_extd_sense_format: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_scsi_hostbyte_string: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_scsi_mlreturn_string: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous",
    sym scsi_sense_key_string,
    sym scsi_extd_sense_format,
    sym scsi_hostbyte_string,
    sym scsi_mlreturn_string,
    options(att_syntax),
);

static mut additional_text: *const u8 = b"No additional sense information\0Filemark detected\0End-of-partition/medium detected\0Setmark detected\0Beginning-of-partition/medium detected\0End-of-data detected\0I/O process terminated\0Programmable early warning detected\0Audio play operation in progress\0Audio play operation paused\0Audio play operation successfully completed\0Audio play operation stopped due to error\0No current audio status to return\0Operation in progress\0Cleaning requested\0Erase operation in progress\0Locate operation in progress\0Rewind operation in progress\0Set capacity operation in progress\0Verify operation in progress\0ATA pass through information available\0Conflicting SA creation request\0Logical unit transitioning to another power condition\0Extended copy information available\0Atomic command aborted due to ACA\0Deferred microcode is pending\0No index/sector signal\0No seek complete\0Peripheral device write fault\0No write current\0Excessive write errors\0Logical unit not ready, cause not reportable\0Logical unit is in process of becoming ready\0Logical unit not ready, initializing command required\0Logical unit not ready, manual intervention required\0Logical unit not ready, format in progress\0Logical unit not ready, rebuild in progress\0Logical unit not ready, recalculation in progress\0Logical unit not ready, operation in progress\0Logical unit not ready, long write in progress\0Logical unit not ready, self-test in progress\0Logical unit not accessible, asymmetric access state transition\0Logical unit not accessible, target port in standby state\0Logical unit not accessible, target port in unavailable state\0Logical unit not ready, structure check required\0Logical unit not ready, security session in progress\0Logical unit not ready, auxiliary memory not accessible\0Logical unit not ready, notify (enable spinup) required\0Logical unit not ready, offline\0Logical unit not ready, SA creation in progress\0Logical unit not ready, space allocation in progress\0Logical unit not ready, robotics disabled\0Logical unit not ready, configuration required\0Logical unit not ready, calibration required\0Logical unit not ready, a door is open\0Logical unit not ready, operating in sequential mode\0Logical unit not ready, start stop unit command in progress\0Logical unit not ready, sanitize in progress\0Logical unit not ready, additional power use not yet granted\0Logical unit not ready, configuration in progress\0Logical unit not ready, microcode activation required\0Logical unit not ready, microcode download required\0Logical unit not ready, logical unit reset required\0Logical unit not ready, hard reset required\0Logical unit not ready, power cycle required\0Logical unit not ready, affiliation required\0Depopulation in progress\0Depopulation restoration in progress\0Logical unit does not respond to selection\0No reference position found\0Multiple peripheral devices selected\0Logical unit communication failure\0Logical unit communication time-out\0Logical unit communication parity error\0Logical unit communication CRC error (Ultra-DMA/32)\0Unreachable copy target\0Track following error\0Tracking servo failure\0Focus servo failure\0Spindle servo failure\0Head select fault\0Vibration induced tracking error\0Error log overflow\0Warning\0Warning - specified temperature exceeded\0Warning - enclosure degraded\0Warning - background self-test failed\0Warning - background pre-scan detected medium error\0Warning - background medium scan detected medium error\0Warning - non-volatile cache now volatile\0Warning - degraded power to non-volatile cache\0Warning - power loss expected\0Warning - device statistics notification active\0Warning - high critical temperature limit exceeded\0Warning - low critical temperature limit exceeded\0Warning - high operating temperature limit exceeded\0Warning - low operating temperature limit exceeded\0Warning - high critical humidity limit exceeded\0Warning - low critical humidity limit exceeded\0Warning - high operating humidity limit exceeded\0Warning - low operating humidity limit exceeded\0Warning - microcode security at risk\0Warning - microcode digital signature validation failure\0Warning - physical element status change\0Write error\0Write error - recovered with auto reallocation\0Write error - auto reallocation failed\0Write error - recommend reassignment\0Compression check miscompare error\0Data expansion occurred during compression\0Block not compressible\0Write error - recovery needed\0Write error - recovery failed\0Write error - loss of streaming\0Write error - padding blocks added\0Auxiliary memory write error\0Write error - unexpected unsolicited data\0Write error - not enough unsolicited data\0Multiple write errors\0Defects in error window\0Incomplete multiple atomic write operations\0Write error - recovery scan needed\0Write error - insufficient zone resources\0Error detected by third party temporary initiator\0Third party device failure\0Copy target device not reachable\0Incorrect copy target device type\0Copy target device data underrun\0Copy target device data overrun\0Invalid information unit\0Information unit too short\0Information unit too long\0Invalid field in command information unit\0Id CRC or ECC error\0Logical block guard check failed\0Logical block application tag check failed\0Logical block reference tag check failed\0Logical block protection error on recover buffered data\0Logical block protection method error\0Unrecovered read error\0Read retries exhausted\0Error too long to correct\0Multiple read errors\0Unrecovered read error - auto reallocate failed\0L-EC uncorrectable error\0CIRC unrecovered error\0Data re-synchronization error\0Incomplete block read\0No gap found\0Miscorrected error\0Unrecovered read error - recommend reassignment\0Unrecovered read error - recommend rewrite the data\0De-compression CRC error\0Cannot decompress using declared algorithm\0Error reading UPC/EAN number\0Error reading ISRC number\0Read error - loss of streaming\0Auxiliary memory read error\0Read error - failed retransmission request\0Read error - lba marked bad by application client\0Write after sanitize required\0Address mark not found for id field\0Address mark not found for data field\0Recorded entity not found\0Record not found\0Filemark or setmark not found\0End-of-data not found\0Block sequence error\0Record not found - recommend reassignment\0Record not found - data auto-reallocated\0Locate operation failure\0Random positioning error\0Mechanical positioning error\0Positioning error detected by read of medium\0Data synchronization mark error\0Data sync error - data rewritten\0Data sync error - recommend rewrite\0Data sync error - data auto-reallocated\0Data sync error - recommend reassignment\0Recovered data with no error correction applied\0Recovered data with retries\0Recovered data with positive head offset\0Recovered data with negative head offset\0Recovered data with retries and/or circ applied\0Recovered data using previous sector id\0Recovered data without ECC - data auto-reallocated\0Recovered data without ECC - recommend reassignment\0Recovered data without ECC - recommend rewrite\0Recovered data without ECC - data rewritten\0Recovered data with error correction applied\0Recovered data with error corr. & retries applied\0Recovered data - data auto-reallocated\0Recovered data with CIRC\0Recovered data with L-EC\0Recovered data - recommend reassignment\0Recovered data - recommend rewrite\0Recovered data with ECC - data rewritten\0Recovered data with linking\0Defect list error\0Defect list not available\0Defect list error in primary list\0Defect list error in grown list\0Parameter list length error\0Synchronous data transfer error\0Defect list not found\0Primary defect list not found\0Grown defect list not found\0Miscompare during verify operation\0Miscompare verify of unmapped LBA\0Recovered id with ECC correction\0Partial defect list transfer\0Invalid command operation code\0Access denied - initiator pending-enrolled\0Access denied - no access rights\0Access denied - invalid mgmt id key\0Illegal command while in write capable state\0Obsolete\0Illegal command while in explicit address mode\0Illegal command while in implicit address mode\0Access denied - enrollment conflict\0Access denied - invalid LU identifier\0Access denied - invalid proxy token\0Access denied - ACL LUN conflict\0Illegal command when not in append-only mode\0Not an administrative logical unit\0Not a subsidiary logical unit\0Not a conglomerate logical unit\0Logical block address out of range\0Invalid element address\0Invalid address for write\0Invalid write crossing layer jump\0Unaligned write command\0Write boundary violation\0Attempt to read invalid data\0Read boundary violation\0Misaligned write command\0Attempt to access gap zone\0Illegal function (use 20 00, 24 00, or 26 00)\0Invalid token operation, cause not reportable\0Invalid token operation, unsupported token type\0Invalid token operation, remote token usage not supported\0Invalid token operation, remote rod token creation not supported\0Invalid token operation, token unknown\0Invalid token operation, token corrupt\0Invalid token operation, token revoked\0Invalid token operation, token expired\0Invalid token operation, token cancelled\0Invalid token operation, token deleted\0Invalid token operation, invalid token length\0Invalid field in cdb\0CDB decryption error\0Obsolete\0Obsolete\0Security audit value frozen\0Security working key frozen\0Nonce not unique\0Nonce timestamp out of range\0Invalid XCDB\0Invalid fast format\0Logical unit not supported\0Invalid field in parameter list\0Parameter not supported\0Parameter value invalid\0Threshold parameters not supported\0Invalid release of persistent reservation\0Data decryption error\0Too many target descriptors\0Unsupported target descriptor type code\0Too many segment descriptors\0Unsupported segment descriptor type code\0Unexpected inexact segment\0Inline data length exceeded\0Invalid operation for copy source or destination\0Copy segment granularity violation\0Invalid parameter while port is enabled\0Invalid data-out buffer integrity check value\0Data decryption key fail limit reached\0Incomplete key-associated data set\0Vendor specific key reference not found\0Application tag mode page is invalid\0Tape stream mirroring prevented\0Copy source or copy destination not authorized\0Fast copy not possible\0Write protected\0Hardware write protected\0Logical unit software write protected\0Associated write protect\0Persistent write protect\0Permanent write protect\0Conditional write protect\0Space allocation failed write protect\0Zone is read only\0Not ready to ready change, medium may have changed\0Import or export element accessed\0Format-layer may have changed\0Import/export element accessed, medium changed\0Power on, reset, or bus device reset occurred\0Power on occurred\0Scsi bus reset occurred\0Bus device reset function occurred\0Device internal reset\0Transceiver mode changed to single-ended\0Transceiver mode changed to lvd\0I_T nexus loss occurred\0Parameters changed\0Mode parameters changed\0Log parameters changed\0Reservations preempted\0Reservations released\0Registrations preempted\0Asymmetric access state changed\0Implicit asymmetric access state transition failed\0Priority changed\0Capacity data has changed\0Error history I_T nexus cleared\0Error history snapshot released\0Error recovery attributes have changed\0Data encryption capabilities changed\0Timestamp changed\0Data encryption parameters changed by another i_t nexus\0Data encryption parameters changed by vendor specific event\0Data encryption key instance counter has changed\0SA creation capabilities data has changed\0Medium removal prevention preempted\0Zone reset write pointer recommended\0Copy cannot execute since host cannot disconnect\0Command sequence error\0Too many windows specified\0Invalid combination of windows specified\0Current program area is not empty\0Current program area is empty\0Illegal power condition request\0Persistent prevent conflict\0Previous busy status\0Previous task set full status\0Previous reservation conflict status\0Partition or collection contains user objects\0Not reserved\0Orwrite generation does not match\0Reset write pointer not allowed\0Zone is offline\0Stream not open\0Unwritten data in zone\0Descriptor format sense data required\0Zone is inactive\0Well known logical unit access required\0Overwrite error on update in place\0Insufficient time for operation\0Command timeout before processing\0Command timeout during processing\0Command timeout during processing due to error recovery\0Commands cleared by another initiator\0Commands cleared by power loss notification\0Commands cleared by device server\0Some commands cleared by queuing layer event\0Incompatible medium installed\0Cannot read medium - unknown format\0Cannot read medium - incompatible format\0Cleaning cartridge installed\0Cannot write medium - unknown format\0Cannot write medium - incompatible format\0Cannot format medium - incompatible medium\0Cleaning failure\0Cannot write - application code mismatch\0Current session not fixated for append\0Cleaning request rejected\0WORM medium - overwrite attempted\0WORM medium - integrity check\0Medium not formatted\0Incompatible volume type\0Incompatible volume qualifier\0Cleaning volume expired\0Medium format corrupted\0Format command failed\0Zoned formatting failed due to spare linking\0Sanitize command failed\0Depopulation failed\0Depopulation restoration failed\0No defect spare location available\0Defect list update failure\0Tape length error\0Enclosure failure\0Enclosure services failure\0Unsupported enclosure function\0Enclosure services unavailable\0Enclosure services transfer failure\0Enclosure services transfer refused\0Enclosure services checksum error\0Ribbon, ink, or toner failure\0Rounded parameter\0Event status notification\0Esn - power management class event\0Esn - media class event\0Esn - device busy class event\0Thin Provisioning soft threshold reached\0Depopulation interrupted\0Saving parameters not supported\0Medium not present\0Medium not present - tray closed\0Medium not present - tray open\0Medium not present - loadable\0Medium not present - medium auxiliary memory accessible\0Sequential positioning error\0Tape position error at beginning-of-medium\0Tape position error at end-of-medium\0Tape or electronic vertical forms unit not ready\0Slew failure\0Paper jam\0Failed to sense top-of-form\0Failed to sense bottom-of-form\0Reposition error\0Read past end of medium\0Read past beginning of medium\0Position past end of medium\0Position past beginning of medium\0Medium destination element full\0Medium source element empty\0End of medium reached\0Medium magazine not accessible\0Medium magazine removed\0Medium magazine inserted\0Medium magazine locked\0Medium magazine unlocked\0Mechanical positioning or changer error\0Read past end of user object\0Element disabled\0Element enabled\0Data transfer device removed\0Data transfer device inserted\0Too many logical objects on partition to support operation\0Element static information changed\0Invalid bits in identify message\0Logical unit has not self-configured yet\0Logical unit failure\0Timeout on logical unit\0Logical unit failed self-test\0Logical unit unable to update self-test log\0Target operating conditions have changed\0Microcode has been changed\0Changed operating definition\0Inquiry data has changed\0Component device attached\0Device identifier changed\0Redundancy group created or modified\0Redundancy group deleted\0Spare created or modified\0Spare deleted\0Volume set created or modified\0Volume set deleted\0Volume set deassigned\0Volume set reassigned\0Reported luns data has changed\0Echo buffer overwritten\0Medium loadable\0Medium auxiliary memory accessible\0iSCSI IP address added\0iSCSI IP address removed\0iSCSI IP address changed\0Inspect referrals sense descriptors\0Microcode has been changed without reset\0Zone transition to full\0Bind completed\0Bind redirected\0Subsidiary binding changed\0Message error\0Internal target failure\0Persistent reservation information lost\0ATA device failed set features\0Select or reselect failure\0Unsuccessful soft reset\0Scsi parity error\0Data phase CRC error detected\0Scsi parity error detected during st data phase\0Information unit iuCRC error detected\0Asynchronous information protection error detected\0Protocol service CRC error\0Phy test function in progress\0Some commands cleared by iSCSI Protocol event\0Initiator detected error message received\0Invalid message error\0Command phase error\0Data phase error\0Invalid target port transfer tag received\0Too much write data\0Ack/nak timeout\0Nak received\0Data offset error\0Initiator response timeout\0Connection lost\0Data-in buffer overflow - data buffer size\0Data-in buffer overflow - data buffer descriptor area\0Data-in buffer error\0Data-out buffer overflow - data buffer size\0Data-out buffer overflow - data buffer descriptor area\0Data-out buffer error\0PCIe fabric error\0PCIe completion timeout\0PCIe completer abort\0PCIe poisoned tlp received\0PCIe eCRC check failed\0PCIe unsupported request\0PCIe acs violation\0PCIe tlp prefix blocked\0Logical unit failed self-configuration\0Overlapped commands attempted\0Write append error\0Write append position error\0Position error related to timing\0Erase failure\0Erase failure - incomplete erase operation detected\0Cartridge fault\0Media load or eject failed\0Unload tape failure\0Medium removal prevented\0Medium removal prevented by data transfer element\0Medium thread or unthread failure\0Volume identifier invalid\0Volume identifier missing\0Duplicate volume identifier\0Element status unknown\0Data transfer device error - load failed\0Data transfer device error - unload failed\0Data transfer device error - unload missing\0Data transfer device error - eject failed\0Data transfer device error - library communication failed\0Scsi to host system interface failure\0System resource failure\0System buffer full\0Insufficient reservation resources\0Insufficient resources\0Insufficient registration resources\0Insufficient access control resources\0Auxiliary memory out of space\0Quota error\0Maximum number of supplemental decryption keys exceeded\0Medium auxiliary memory not accessible\0Data currently unavailable\0Insufficient power for operation\0Insufficient resources to create rod\0Insufficient resources to create rod token\0Insufficient zone resources\0Insufficient zone resources to complete write\0Maximum number of streams open\0Insufficient resources to bind\0Unable to recover table-of-contents\0Generation does not exist\0Updated block read\0Operator request or state change input\0Operator medium removal request\0Operator selected write protect\0Operator selected write permit\0Log exception\0Threshold condition met\0Log counter at maximum\0Log list codes exhausted\0Rpl status change\0Spindles synchronized\0Spindles not synchronized\0Failure prediction threshold exceeded\0Media failure prediction threshold exceeded\0Logical unit failure prediction threshold exceeded\0Spare area exhaustion prediction threshold exceeded\0Hardware impending failure general hard drive failure\0Hardware impending failure drive error rate too high\0Hardware impending failure data error rate too high\0Hardware impending failure seek error rate too high\0Hardware impending failure too many block reassigns\0Hardware impending failure access times too high\0Hardware impending failure start unit times too high\0Hardware impending failure channel parametrics\0Hardware impending failure controller detected\0Hardware impending failure throughput performance\0Hardware impending failure seek time performance\0Hardware impending failure spin-up retry count\0Hardware impending failure drive calibration retry count\0Controller impending failure general hard drive failure\0Controller impending failure drive error rate too high\0Controller impending failure data error rate too high\0Controller impending failure seek error rate too high\0Controller impending failure too many block reassigns\0Controller impending failure access times too high\0Controller impending failure start unit times too high\0Controller impending failure channel parametrics\0Controller impending failure controller detected\0Controller impending failure throughput performance\0Controller impending failure seek time performance\0Controller impending failure spin-up retry count\0Controller impending failure drive calibration retry count\0Data channel impending failure general hard drive failure\0Data channel impending failure drive error rate too high\0Data channel impending failure data error rate too high\0Data channel impending failure seek error rate too high\0Data channel impending failure too many block reassigns\0Data channel impending failure access times too high\0Data channel impending failure start unit times too high\0Data channel impending failure channel parametrics\0Data channel impending failure controller detected\0Data channel impending failure throughput performance\0Data channel impending failure seek time performance\0Data channel impending failure spin-up retry count\0Data channel impending failure drive calibration retry count\0Servo impending failure general hard drive failure\0Servo impending failure drive error rate too high\0Servo impending failure data error rate too high\0Servo impending failure seek error rate too high\0Servo impending failure too many block reassigns\0Servo impending failure access times too high\0Servo impending failure start unit times too high\0Servo impending failure channel parametrics\0Servo impending failure controller detected\0Servo impending failure throughput performance\0Servo impending failure seek time performance\0Servo impending failure spin-up retry count\0Servo impending failure drive calibration retry count\0Spindle impending failure general hard drive failure\0Spindle impending failure drive error rate too high\0Spindle impending failure data error rate too high\0Spindle impending failure seek error rate too high\0Spindle impending failure too many block reassigns\0Spindle impending failure access times too high\0Spindle impending failure start unit times too high\0Spindle impending failure channel parametrics\0Spindle impending failure controller detected\0Spindle impending failure throughput performance\0Spindle impending failure seek time performance\0Spindle impending failure spin-up retry count\0Spindle impending failure drive calibration retry count\0Firmware impending failure general hard drive failure\0Firmware impending failure drive error rate too high\0Firmware impending failure data error rate too high\0Firmware impending failure seek error rate too high\0Firmware impending failure too many block reassigns\0Firmware impending failure access times too high\0Firmware impending failure start unit times too high\0Firmware impending failure channel parametrics\0Firmware impending failure controller detected\0Firmware impending failure throughput performance\0Firmware impending failure seek time performance\0Firmware impending failure spin-up retry count\0Firmware impending failure drive calibration retry count\0Media impending failure endurance limit met\0Failure prediction threshold exceeded (false)\0Low power condition on\0Idle condition activated by timer\0Standby condition activated by timer\0Idle condition activated by command\0Standby condition activated by command\0Idle_b condition activated by timer\0Idle_b condition activated by command\0Idle_c condition activated by timer\0Idle_c condition activated by command\0Standby_y condition activated by timer\0Standby_y condition activated by command\0Power state change to active\0Power state change to idle\0Power state change to standby\0Power state change to sleep\0Power state change to device control\0Lamp failure\0Video acquisition error\0Unable to acquire video\0Out of focus\0Scan head positioning error\0End of user area encountered on this track\0Packet does not fit in available space\0Illegal mode for this track\0Invalid packet size\0Voltage fault\0Automatic document feeder cover up\0Automatic document feeder lift up\0Document jam in automatic document feeder\0Document miss feed automatic in document feeder\0Configuration failure\0Configuration of incapable logical units failed\0Add logical unit failed\0Modification of logical unit failed\0Exchange of logical unit failed\0Remove of logical unit failed\0Attachment of logical unit failed\0Creation of logical unit failed\0Assign failure occurred\0Multiply assigned logical unit\0Set target port groups command failed\0ATA device feature not enabled\0Command rejected\0Explicit bind not allowed\0Logical unit not configured\0Subsidiary logical unit not configured\0Data loss on logical unit\0Multiple logical unit failures\0Parity/data mismatch\0Informational, refer to log\0State change has occurred\0Redundancy level got better\0Redundancy level got worse\0Rebuild failure occurred\0Recalculate failure occurred\0Command to logical unit failed\0Copy protection key exchange failure - authentication failure\0Copy protection key exchange failure - key not present\0Copy protection key exchange failure - key not established\0Read of scrambled sector without authentication\0Media region code is mismatched to logical unit region\0Drive region must be permanent/region reset count error\0Insufficient block count for binding nonce recording\0Conflict in binding nonce recording\0Insufficient permission\0Invalid drive-host pairing server\0Drive-host pairing suspended\0Decompression exception long algorithm id\0Session fixation error\0Session fixation error writing lead-in\0Session fixation error writing lead-out\0Session fixation error - incomplete track in session\0Empty or partially written reserved track\0No more track reservations allowed\0RMZ extension is not allowed\0No more test zone extensions are allowed\0Cd control error\0Power calibration area almost full\0Power calibration area is full\0Power calibration area error\0Program memory area update failure\0Program memory area is full\0RMA/PMA is almost full\0Current power calibration area almost full\0Current power calibration area is full\0RDZ is full\0Security error\0Unable to decrypt data\0Unencrypted data encountered while decrypting\0Incorrect data encryption key\0Cryptographic integrity validation failed\0Error decrypting data\0Unknown signature verification key\0Encryption parameters not useable\0Digital signature validation failure\0Encryption mode mismatch on read\0Encrypted block not raw read enabled\0Incorrect Encryption parameters\0Unable to decrypt parameter list\0Encryption algorithm disabled\0SA creation parameter value invalid\0SA creation parameter value rejected\0Invalid SA usage\0Data Encryption configuration prevented\0SA creation parameter not supported\0Authentication failed\0External data encryption key manager access error\0External data encryption key manager error\0External data encryption key not found\0External data encryption request not authorized\0External data encryption control timeout\0External data encryption control error\0Logical unit access not authorized\0Security conflict in translated device\0\0"
    .as_ptr() as *const u8;

#[repr(C)]
#[derive(Clone, Copy)]
struct error_info2 {
    code1: u8,
    code2_min: u8,
    code2_max: u8,
    str: *const u8,
    fmt: *const u8,
}

static additional2: __SlateAlign16<[error_info2; 7]> = __SlateAlign16(
    [
        error_info2 {
            code1: 0x40u8,
            code2_min: 0x00u8,
            code2_max: 0x7fu8,
            str: c"Ram failure".as_ptr() as *const u8,
            fmt: c"".as_ptr() as *const u8,
        },
        error_info2 {
            code1: 0x40u8,
            code2_min: 128u8,
            code2_max: 255u8,
            str: c"Diagnostic failure on component".as_ptr() as *const u8,
            fmt: c"".as_ptr() as *const u8,
        },
        error_info2 {
            code1: 0x41u8,
            code2_min: 0x00u8,
            code2_max: 255u8,
            str: c"Data path failure".as_ptr() as *const u8,
            fmt: c"".as_ptr() as *const u8,
        },
        error_info2 {
            code1: 0x42u8,
            code2_min: 0x00u8,
            code2_max: 255u8,
            str: c"Power-on or self-test failure".as_ptr() as *const u8,
            fmt: c"".as_ptr() as *const u8,
        },
        error_info2 {
            code1: 0x4du8,
            code2_min: 0x00u8,
            code2_max: 255u8,
            str: c"Tagged overlapped commands".as_ptr() as *const u8,
            fmt: c"task tag ".as_ptr() as *const u8,
        },
        error_info2 {
            code1: 0x70u8,
            code2_min: 0x00u8,
            code2_max: 255u8,
            str: c"Decompression exception".as_ptr() as *const u8,
            fmt: c"short algorithm id of ".as_ptr() as *const u8,
        },
        error_info2 {
            code1: 0u8,
            code2_min: 0u8,
            code2_max: 0u8,
            str: core::ptr::null::<u8>(),
            fmt: core::ptr::null::<u8>(),
        },
    ],
);

// description of the sense key values
/// 0: There is no sense information
/// 1: The last command completed successfully
/// but used error correction
/// 2: The addressed target is not ready
/// 3: Data error detected on the medium
/// 4: Controller or device failure
/// 5: Error in request
/// 6: Removable medium was changed, or
/// the target has been reset, or ...
/// 7: Access to the data is blocked
/// 8: Reached unexpected written or unwritten
/// region of the medium
/// A: COPY or COMPARE was aborted
/// B: The target aborted the command
/// C: A SEARCH DATA command found data equal,
/// reserved in SPC-4 rev 36
/// D: Medium full with still data to be written
/// E: Source data and data on the medium
/// do not agree
/// F: command completed sense data reported,
/// may occur for successful command
static snstext: __SlateAlign16<[*const u8; 16]> = __SlateAlign16(
    [
        c"No Sense".as_ptr() as *const u8,
        c"Recovered Error".as_ptr() as *const u8,
        c"Not Ready".as_ptr() as *const u8,
        c"Medium Error".as_ptr() as *const u8,
        c"Hardware Error".as_ptr() as *const u8,
        c"Illegal Request".as_ptr() as *const u8,
        c"Unit Attention".as_ptr() as *const u8,
        c"Data Protect".as_ptr() as *const u8,
        c"Blank Check".as_ptr() as *const u8,
        c"Vendor Specific(9)".as_ptr() as *const u8,
        c"Copy Aborted".as_ptr() as *const u8,
        c"Aborted Command".as_ptr() as *const u8,
        c"Equal".as_ptr() as *const u8,
        c"Volume Overflow".as_ptr() as *const u8,
        c"Miscompare".as_ptr() as *const u8,
        c"Completed".as_ptr() as *const u8,
    ],
);

/// Get sense key string or NULL if not available
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.constants.scsi_sense_key_string")]
extern "C" fn scsi_sense_key_string(key: u8) -> *const u8 {
    if (key as u64) < ARRAY_SIZE__15!() {
        return snstext.0[key as usize];
    }
    core::ptr::null::<u8>()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_scsi_sense_key_string_592: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u8) -> *const u8>, *mut ()>(
        Some(scsi_sense_key_string),
    )
};

/// Get additional sense code string or NULL if not available.
/// This string may contain a "%x" and should be printed with ascq as arg.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.constants.scsi_extd_sense_format")]
extern "C" fn scsi_extd_sense_format(
    asc: u8,
    ascq: u8,
    fmt: *mut *const u8,
) -> *const u8 {
    let mut i: i32 = 0;
    let code: u16 = ((asc as i32) << 8i32 | (ascq as i32)) as u16;
    let mut offset: u32 = 0;
    unsafe {
        *fmt = core::ptr::null::<u8>();
    }
    i = 0;
    while (i as u64) < ARRAY_SIZE__14!() {
        if (additional.0[i as usize].code12 as i32) == (code as i32) {
            return unsafe { additional_text.wrapping_offset(offset as isize) };
        }
        offset = offset.wrapping_add(additional.0[i as usize].size as u32);
        i = i.wrapping_add(1);
    }
    i = 0;
    while !::slate_support::opaque_is_null(additional2.0[i as usize].fmt) {
        if (additional2.0[i as usize].code1 as i32) == (asc as i32)
            && (ascq as i32) >= (additional2.0[i as usize].code2_min as i32)
            && (ascq as i32) <= (additional2.0[i as usize].code2_max as i32) {
            unsafe {
                *fmt = additional2.0[i as usize].fmt;
            }
            return additional2.0[i as usize].str;
        }
        i = i.wrapping_add(1);
    }
    core::ptr::null::<u8>()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_scsi_extd_sense_format_593: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u8, u8, *mut *const u8) -> *const u8>, *mut ()>(
        Some(scsi_extd_sense_format),
    )
};

static hostbyte_table: __SlateAlign16<[*const u8; 20]> = __SlateAlign16(
    [
        c"DID_OK".as_ptr() as *const u8,
        c"DID_NO_CONNECT".as_ptr() as *const u8,
        c"DID_BUS_BUSY".as_ptr() as *const u8,
        c"DID_TIME_OUT".as_ptr() as *const u8,
        c"DID_BAD_TARGET".as_ptr() as *const u8,
        c"DID_ABORT".as_ptr() as *const u8,
        c"DID_PARITY".as_ptr() as *const u8,
        c"DID_ERROR".as_ptr() as *const u8,
        c"DID_RESET".as_ptr() as *const u8,
        c"DID_BAD_INTR".as_ptr() as *const u8,
        c"DID_PASSTHROUGH".as_ptr() as *const u8,
        c"DID_SOFT_ERROR".as_ptr() as *const u8,
        c"DID_IMM_RETRY".as_ptr() as *const u8,
        c"DID_REQUEUE".as_ptr() as *const u8,
        c"DID_TRANSPORT_DISRUPTED".as_ptr() as *const u8,
        c"DID_TRANSPORT_FAILFAST".as_ptr() as *const u8,
        c"DID_TARGET_FAILURE".as_ptr() as *const u8,
        c"DID_NEXUS_FAILURE".as_ptr() as *const u8,
        c"DID_ALLOC_FAILURE".as_ptr() as *const u8,
        c"DID_MEDIUM_ERROR".as_ptr() as *const u8,
    ],
);

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.constants.scsi_hostbyte_string")]
extern "C" fn scsi_hostbyte_string(result: i32) -> *const u8 {
    let hb: u32 = host_byte!(result) as u32;
    let mut hb_string: *const u8 = core::ptr::null::<u8>();
    if (hb as u64) < ARRAY_SIZE__4!() {
        hb_string = hostbyte_table.0[hb as usize];
    }
    hb_string
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_scsi_hostbyte_string_594: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32) -> *const u8>, *mut ()>(
        Some(scsi_hostbyte_string),
    )
};

static scsi_mlreturn_arr: __SlateAlign16<[value_name_pair; 9]> = __SlateAlign16(
    [
        {
            let mut __t0: value_name_pair = unsafe { core::mem::zeroed() };
            __t0.value = NEEDS_RETRY as i32;
            __t0.name = c"NEEDS_RETRY".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: value_name_pair = unsafe { core::mem::zeroed() };
            __t1.value = SUCCESS as i32;
            __t1.name = c"SUCCESS".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: value_name_pair = unsafe { core::mem::zeroed() };
            __t2.value = FAILED as i32;
            __t2.name = c"FAILED".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: value_name_pair = unsafe { core::mem::zeroed() };
            __t3.value = QUEUED as i32;
            __t3.name = c"QUEUED".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: value_name_pair = unsafe { core::mem::zeroed() };
            __t4.value = SOFT_ERROR as i32;
            __t4.name = c"SOFT_ERROR".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: value_name_pair = unsafe { core::mem::zeroed() };
            __t5.value = ADD_TO_MLQUEUE as i32;
            __t5.name = c"ADD_TO_MLQUEUE".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: value_name_pair = unsafe { core::mem::zeroed() };
            __t6.value = TIMEOUT_ERROR as i32;
            __t6.name = c"TIMEOUT_ERROR".as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: value_name_pair = unsafe { core::mem::zeroed() };
            __t7.value = SCSI_RETURN_NOT_HANDLED as i32;
            __t7.name = c"SCSI_RETURN_NOT_HANDLED".as_ptr() as *const u8;
            __t7
        },
        {
            let mut __t8: value_name_pair = unsafe { core::mem::zeroed() };
            __t8.value = FAST_IO_FAIL as i32;
            __t8.name = c"FAST_IO_FAIL".as_ptr() as *const u8;
            __t8
        },
    ],
);

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.constants.scsi_mlreturn_string")]
extern "C" fn scsi_mlreturn_string(result: i32) -> *const u8 {
    let mut arr: *const value_name_pair = core::ptr::addr_of!(scsi_mlreturn_arr.0)
        as *const value_name_pair;
    let mut k: i32 = 0;
    k = 0;
    while (k as u64) < ARRAY_SIZE__6!() {
        if result == unsafe { (*arr).value } {
            return unsafe { (*arr).name };
        }
        k = k.wrapping_add(1);
        arr = arr.wrapping_offset(1 as isize);
    }
    core::ptr::null::<u8>()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_scsi_mlreturn_string_595: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32) -> *const u8>, *mut ()>(
        Some(scsi_mlreturn_string),
    )
};
