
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
//! SPDX-License-Identifier: BSD-3-Clause OR GPL-2.0
//!
//! Module Name: psargs - Parse AML opcode arguments
//!
//! Copyright (C) 2000 - 2026, Intel Corp.
//! This macro is used to tag functions as "printf-like" because
//! some compilers (like GCC) can catch printf format string problems.
//! This counts to 15. Any more, it will return 16th argument.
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
//! aligned_u64 should be used in defining kernel<->userspace ABIs to avoid
//! common 32/64-bit compat problems.
//! 64-bit values align to 4-byte boundaries on x86_32 (and possibly other
//! architectures) and to 8-byte boundaries on 64-bit architectures.  The new
//! aligned_64 type enforces 8-byte alignment so that structs containing
//! aligned_64 values have the same alignment on 32-bit and 64-bit architectures.
//! No conversions are necessary between 32-bit user-space and a 64-bit kernel.
//! The type of an index into the pagecache.
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! No such file or directory
//! Value too large for defined data type
//! IS_ERR_VALUE - Detect an error pointer.
//! @x: The pointer to check.
//!
//! Like IS_ERR(), but does not generate a compiler warning if result is unused.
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
//! restart by calling sys_restart_syscall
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
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! @a is a power of 2 value
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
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
//! Begin/end of an instrumentation safe region
//! __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
//! the symbol table so that objtool can reference it when it generates the
//! .static_call_sites section.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! Internal kernel timer frequency
//! Bitfields in the atomic value:
//!
//! When NR_CPUS < 16K
//!  0- 7: locked byte
//!  8-15: pending byte
//! 16-17: tail index
//! 18-31: tail cpu (+1)
//!
//! When NR_CPUS >= 16K
//!  0- 7: locked byte
//!     8: pending
//!  9-10: tail index
//! 11-31: tail cpu (+1)
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! strlen("ratelimit") + 1
//! label
//! Atomic operations are already serializing on x86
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
//! abs - return absolute value of an argument
//! @x: the value.
//!
//! If it is unsigned type, @x is converted to signed type first.
//! char is treated as if it was signed (regardless of whether it really is)
//! but the macro's return type is preserved as char.
//!
//! NOTE, for signed type if @x is the minimum, the returned result is undefined
//! as there is not enough bits to represent it as a positive number.
//!
//! Return: an absolute value of @x.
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
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! on 4KB pages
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
//! cpumask_bits - get the bits in a cpumask
//! @maskp: the struct cpumask *
//!
//! You should only assume nr_cpu_ids bits of this mask are valid.  This is
//! a macro so it's const-correct.
//! Physical address zone modifiers (see linux/mmzone.h - low four bits)
//!
//! Do not put any conditional on these. If necessary modify the definitions
//! without the underscores and use them consistently. The definitions here may
//! be used in bit comparisons.
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! list_entry - get the struct for this entry
//! @ptr:	the &struct list_head pointer.
//! @type:	the type of the struct this is embedded in.
//! @member:	the name of the list_head within the struct.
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
//! DIV_U64_ROUND_UP - unsigned 64bit divide with 32bit divisor rounded up
//! @ll: unsigned 64bit dividend
//! @d: unsigned 32bit divisor
//!
//! Divide unsigned 64bit dividend by unsigned 32bit divisor
//! and round up.
//!
//! Return: dividend / divisor rounded up
//! Parameters used to convert the timespec values:
//! This is the default CPU features testing macro to use in code.
//!
//! It is for detection of features which need kernel infrastructure to be
//! used.  It may *not* directly test the CPU itself.  Use the cpu_has() family
//! if you want true runtime testing of CPU features, like in hypervisor code
//! where you are supporting a possible guest feature where host support for it
//! is not relevant.
//! rescheduling necessary
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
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
//! get_task_state():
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
//! Dependency order vs. p above.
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
//! Subtract two ktime_t variables. rem = lhs -rhs:
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
//! Suits me
//! percpu_counter batch for local add or sub
//! Opaque type representing current VMA (vm_area_struct) flag state. Must be
//! accessed via vma_flags_xxx() helper functions.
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
//! kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
//! kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
//! and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
//! Value returned by acpi_os_get_thread_id. There is no standard "thread_id"
//! across operating systems or even the various UNIX systems. Since ACPICA
//! only needs the thread ID as a unique thread identifier, we use a u64
//! as the only common data type - it will accommodate any type of pointer or
//! any type of integer. It is up to the host-dependent OSL to cast the
//! native thread ID type to a u64 (in acpi_os_get_thread_id).
//! For values, see Producer/Consumer above
//! Debug level macros that are used in the DEBUG_PRINT macros
//! Operand Stack (in WALK_STATE), Must be large enough to contain METHOD_MAX_ARG
//! Common area for all objects.
//!
//! descriptor_type is used to differentiate between internal descriptors, and
//! must be in the same place across all descriptors
//!
//! Note: The descriptor_type and Type fields must appear in the identical
//! position in both the struct acpi_namespace_node and union acpi_operand_object
//! structures.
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
// Getting something that works in C and CPP for an arg that may or may
// not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
// we match on the placeholder define, insert the "0," for arg1 and generate
// the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
// When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
// the last step cherry picks the 2nd arg, we get a zero.
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
// autoconf.h.
// IS_REACHABLE(CONFIG_FOO) evaluates to 1 if the currently compiled
// code can call a function defined in code compiled based on CONFIG_FOO.
// This is similar to IS_ENABLED(), but returns false when invoked from
// built-in code when CONFIG_FOO is set to 'm'.
// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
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
// Is this type a native word size -- useful for atomic operations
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
// Flexible array members are not allowed to be part of a union under
// C99, but this is not for any technical reason. Work around the
// limitation.
// Concatenate two parameters, but allow them to be expanded beforehand.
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
// Try again
// Out of memory
// Device or resource busy
// Invalid argument
// Operation is not supported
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
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
// reg := -EIO
// reg := -EIO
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "sse"
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "popcnt" POPCNT instruction
// "3dnowprefetch" 3DNow prefetch instructions
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
// "erms" Enhanced REP MOVSB/STOSB instructions
// "clflushopt" CLFLUSHOPT instruction
// "clwb" CLWB instruction
// IA32_TSC_DEADLINE and X2APIC MSRs need fencing
// Non-serializing WRMSR
// "wbnoinvd" WBNOINVD instruction
// "la57" 5-level page tables
// "rdpid" RDPID instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "div0" AMD DIV0 speculation bug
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
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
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
// __verify_pcpu_ptr() verifies @ptr is a percpu pointer without evaluating
// @ptr and is invoked once before a percpu area is accessed by all
// accessors and operations.  This is performed in the generic part of
// percpu and arch overrides don't need to worry about it; however, if an
// arch wants to implement an arch-specific percpu accessor or operation,
// it may use __verify_pcpu_ptr() to verify the parameters.
//
// + 0 is required in order to convert the pointer type from a
// potential array type to a pointer to a single item of the array.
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
// On 2MB or 1GB pages
// Extracts the PFN from a (pte|pmd|pud|pgd)val_t of a 4KB page
// Extracts the flags from a (pte|pmd|pud|pgd)val_t
// This includes the protection key value.
// No need to mask any bits for !PAE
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
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
// I am an IDLE thread
// Kernel thread cloned from userspace thread
// I am a kernel thread
// Userland is not allowed to meddle with cpus_mask
// Per-process atomic flags.
// May not gain new privileges.
// Spread page cache over cpuset
// Speculative Store Bypass disabled
// Speculative Store Bypass force disabled
// Indirect branch speculation restricted
// Indirect branch speculation permanently restricted
// Speculative Store Bypass clear on execve()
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
// 256 bytes including ->parent
// 256 bytes
// 240 bytes
// Add a ktime_t variable and a scalar nanosecond value.
// res = kt + nsval:
// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
// Don't call further
// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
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
// SLUB directly allocates requests fitting in to an order-1 page
// (PAGE_SIZE*2).  Larger requests are passed to the page allocator.
// Maximum size for which we actually use a slab cache
// Define gfp bits that should not be set for KMALLOC_NORMAL.
// Synchronization objects - Mutexes, Semaphores, and spin_locks
//
// These macros are used if the host OS does not support a mutex object.
// Map the OSL Mutex interfaces to binary semaphores.
// The module name is used primarily for error and debug messages.
// The __FILE__ macro is not very useful for this, because it
// usually includes the entire pathname to the module making the
// debug output difficult to read.
// Opcodes for "Field" operators
// ACPI 5.0
// ACPI 5.0
// Argument types for the AML Parser
// Each field in the arg_types u32 is 5 bits, allowing for a maximum of 6 arguments.
// There can be up to 31 unique argument types
// Zero is reserved as end-of-list indicator
// name_string | local_term | arg_term
// For object_type only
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
macro_rules! ACPI_CAST16 {
    ($ptr:expr) => {
        ACPI_CAST_PTR!(u16, $ptr)
    };
}

macro_rules! ACPI_CAST32 {
    ($ptr:expr) => {
        ACPI_CAST_PTR!(u32, $ptr)
    };
}

/// Extract data using a pointer. Any more than a byte and we
/// get into potential alignment issues -- see the STORE macros below.
/// Use with care.
macro_rules! ACPI_CAST8 {
    ($ptr:expr) => {
        ACPI_CAST_PTR!(u8, $ptr)
    };
}

macro_rules! ACPI_CAST_PTR {
    ($t:ty, $p:expr) => {
        (($p) as u64) as *mut $t
    };
}

macro_rules! ACPI_DEBUG_PRINT__2 {
    ($plist__0:expr, $plist__1:expr, $plist__3:expr, $plist__4:expr, $plist__5:expr, $plist__7:expr, $plist__8:expr, $plist__9:expr) => {
        ACPI_DO_DEBUG_PRINT!(
            $plist__0,
            $plist__3,
            $plist__4,
            $plist__5,
            $plist__1,
            $plist__7,
            $plist__8,
            $plist__9
        );
    };
}

macro_rules! ACPI_DEBUG_PRINT__4 {
    ($plist__0:expr, $plist__1:expr, $plist__3:expr, $plist__4:expr, $plist__5:expr, $plist__7:expr, $plist__8:expr, $plist__9:expr, $plist__10:expr, $plist__11:expr) => {
        ACPI_DO_DEBUG_PRINT!(
            $plist__0,
            $plist__3,
            $plist__4,
            $plist__5,
            $plist__1,
            $plist__7,
            $plist__8,
            $plist__9,
            $plist__10,
            $plist__11
        );
    };
}

macro_rules! ACPI_DO_DEBUG_PRINT {
    ($level:expr, $line:expr, $filename:expr, $modulename:expr, $component:expr, $__VA_ARGS____0:expr $(, $__VA_ARGS__:expr)*) => {
        if ACPI_IS_DEBUG_ENABLED!($level, $component) {
            unsafe {
                acpi_debug_print(
                    $level,
                    ($line) as u32,
                    ($filename) as *const u8,
                    $modulename,
                    ($component) as u32,
                    ($__VA_ARGS____0) as *const u8,
                    $($__VA_ARGS__,)*
                )
            };
        }
    };
}

/// Ascii error messages can be configured out
///
/// Error reporting. The callers module and line number are inserted by AE_INFO,
/// the plist contains a set of parens to allow variable-length lists.
/// These macros are used for both the debug and non-debug versions of the code.
macro_rules! ACPI_ERROR_NAMESPACE__18 {
    ($s:expr, $p:expr, $e:expr) => {
        unsafe {
            acpi_ut_prefixed_namespace_error(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                365u32,
                $s,
                ($p) as *const u8,
                $e,
            )
        };
    };
}

macro_rules! ACPI_ERROR {
    ($plist__0:expr, $plist__1:expr, $plist__2:expr $(, $plist:expr)*) => {
        unsafe {
            acpi_error(
                $plist__0,
                ($plist__1) as u32,
                ($plist__2) as *const u8,
                $($plist,)*
            )
        };
    };
}

macro_rules! ACPI_FAILURE {
    ($a:expr) => {
        $a
    };
}

macro_rules! ACPI_FUNCTION_TRACE_PTR__65 {
    ($pointer:expr) => {
        ACPI_TRACE_ENTRY__31!(*mut (), $pointer);
    };
}

macro_rules! ACPI_FUNCTION_TRACE_U32__7 {
    ($value:expr) => {
        ACPI_TRACE_ENTRY__37!(u32, $value);
    };
}

macro_rules! ACPI_FUNCTION_TRACE__97 {
    () => {
        unsafe {
            acpi_ut_trace(
                563u32,
                c"acpi_ps_get_next_field".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__139 {
    () => {
        unsafe {
            acpi_ut_trace(
                147u32,
                c"acpi_ps_get_next_namestring".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__213 {
    () => {
        unsafe {
            acpi_ut_trace(
                243u32,
                c"acpi_ps_get_next_namepath".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__218 {
    () => {
        unsafe {
            acpi_ut_trace(
                53u32,
                c"acpi_ps_get_next_package_length".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__275 {
    () => {
        unsafe {
            acpi_ut_trace(
                118u32,
                c"acpi_ps_get_next_package_end".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
            )
        };
    };
}

macro_rules! ACPI_GET16 {
    ($ptr:expr) => {
        unsafe { *ACPI_CAST16!($ptr) }
    };
}

macro_rules! ACPI_GET32 {
    ($ptr:expr) => {
        unsafe { *ACPI_CAST32!($ptr) }
    };
}

macro_rules! ACPI_GET8 {
    ($ptr:expr) => {
        unsafe { *ACPI_CAST8!($ptr) }
    };
}

macro_rules! ACPI_IS_DEBUG_ENABLED {
    ($level:expr, $component:expr) => {
        ($level) & unsafe { acpi_dbg_level } != 0
            && (($component) as u32) & unsafe { acpi_dbg_layer } != 0
    };
}

/// Carat
macro_rules! ACPI_IS_PARENT_PREFIX {
    ($c:expr) => {
        (($c) as i32) == ((0x5ei32 as u8) as i32)
    };
}

/// Carat
macro_rules! ACPI_IS_PARENT_PREFIX__2 {
    ($c:expr) => {
        ($c) == ((0x5ei32 as u8) as u32)
    };
}

/// Backslash
macro_rules! ACPI_IS_ROOT_PREFIX__2 {
    ($c:expr) => {
        ($c) == ((0x5ci32 as u8) as u32)
    };
}

/// Backslash
macro_rules! ACPI_IS_ROOT_PREFIX {
    ($c:expr) => {
        (($c) as i32) == ((0x5ci32 as u8) as i32)
    };
}

macro_rules! ACPI_MOVE_16_TO_64 {
    ($d:expr, $s:expr) => {
        unsafe {
            *((($d) as *mut ()) as *mut u64) = *((($s) as *mut ()) as *mut u16) as u64;
        }
    };
}

macro_rules! ACPI_MOVE_32_TO_32 {
    ($d:expr, $s:expr) => {
        unsafe {
            *((($d) as *mut ()) as *mut u32) = *((($s) as *mut ()) as *mut u32);
        }
    };
}

macro_rules! ACPI_MOVE_32_TO_64 {
    ($d:expr, $s:expr) => {
        unsafe {
            *((($d) as *mut ()) as *mut u64) = *((($s) as *mut ()) as *mut u32) as u64;
        }
    };
}

macro_rules! ACPI_MOVE_64_TO_64 {
    ($d:expr, $s:expr) => {
        unsafe {
            *((($d) as *mut ()) as *mut u64) = *((($s) as *mut ()) as *mut u64);
        }
    };
}

const ACPI_NAMESEG_SIZE: i32 = 4i32;

const ACPI_NS_DONT_OPEN_SCOPE: i32 = 0x0002i32;

const ACPI_NS_SEARCH_PARENT: i32 = 0x0001i32;

const ACPI_PARSE_EXECUTE: i32 = 0x0030i32;

const ACPI_PARSE_MODE_MASK: i32 = 0x0030i32;

macro_rules! ACPI_PTR_DIFF {
    ($a:expr, $b:expr) => {
        unsafe {
            (ACPI_CAST_PTR!(u8, $a).offset_from(ACPI_CAST_PTR!(u8, $b) as *mut u8)
                as i64) as u64
        }
    };
}

/// Success is always zero, failure is non-zero
macro_rules! ACPI_SUCCESS {
    ($a:expr) => {
        !(($a) != 0)
    };
}

macro_rules! ACPI_TRACE_ENTRY__31 {
    ($type:ty, $param:expr) => {
        unsafe {
            acpi_ut_trace_ptr(
                856u32,
                c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
                (($param) as $type) as *const (),
            )
        };
    };
}

macro_rules! ACPI_TRACE_ENTRY__37 {
    ($type:ty, $param:expr) => {
        unsafe {
            acpi_ut_trace_u32(
                406u32,
                c"acpi_ps_get_next_simple_arg".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000020u32,
                ($param) as $type,
            )
        };
    };
}

macro_rules! ACPI_TRACE_EXIT__78 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1005u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__193 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    325u32,
                    c"acpi_ps_get_next_namepath".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__197 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    931u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__414 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1014u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__490 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    252u32,
                    c"acpi_ps_get_next_namepath".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__525 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_value_exit(
                    97u32,
                    c"acpi_ps_get_next_package_length".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as u64,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__570 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    905u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__573 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    888u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__855 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    315u32,
                    c"acpi_ps_get_next_namepath".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__875 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1066u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__907 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    379u32,
                    c"acpi_ps_get_next_namepath".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__937 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_value_exit(
                    63u32,
                    c"acpi_ps_get_next_package_length".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as u64,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__963 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_value_exit(
                    73u32,
                    c"acpi_ps_get_next_package_length".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as u64,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__982 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    967u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__1003 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    976u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__1082 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    298u32,
                    c"acpi_ps_get_next_namepath".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__1083 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    874u32,
                    c"acpi_ps_get_next_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

const ACPI_TYPE_ANY: i32 = 0x00i32;

const ACPI_TYPE_METHOD: i32 = 0x08i32;

const ACPI_VAR_ARGS: u32 = !(0i32 as u32);

macro_rules! ACPI_WARNING {
    ($plist__0:expr, $plist__1:expr, $plist__2:expr $(, $plist:expr)*) => {
        unsafe {
            acpi_warning(
                $plist__0,
                ($plist__1) as u32,
                ($plist__2) as *const u8,
                $($plist,)*
            )
        };
    };
}

macro_rules! AE_AML_INTERNAL {
    () => {
        EXCEP_AML!(0x000fi32)
    };
}

macro_rules! AE_AML_OPERAND_TYPE {
    () => {
        EXCEP_AML!(0x0003i32)
    };
}

macro_rules! AE_AML_PACKAGE_LIMIT {
    () => {
        EXCEP_AML!(0x000bi32)
    };
}

macro_rules! AE_NOT_FOUND {
    () => {
        EXCEP_ENV!(0x0005i32)
    };
}

macro_rules! AE_NO_MEMORY {
    () => {
        EXCEP_ENV!(0x0004i32)
    };
}

const AE_OK: u32 = 0x0000i32 as u32;

const AML_BUFFER_OP: u16 = 0x11i32 as u16;

const AML_BYTE_OP: u16 = 0x0ai32 as u16;

const AML_CONDITIONAL_REF_OF_OP: u16 = 0x5b12i32 as u16;

const AML_DWORD_OP: u16 = 0x0ci32 as u16;

const AML_INT_ACCESSFIELD_OP: u16 = 0x0032i32 as u16;

const AML_INT_BYTELIST_OP: u16 = 0x0033i32 as u16;

const AML_INT_CONNECTION_OP: u16 = 0x0038i32 as u16;

const AML_INT_EXTACCESSFIELD_OP: u16 = 0x0039i32 as u16;

const AML_INT_METHODCALL_OP: u16 = 0x0035i32 as u16;

const AML_INT_NAMEDFIELD_OP: u16 = 0x0030i32 as u16;

const AML_INT_NAMEPATH_OP: u16 = 0x002di32 as u16;

const AML_INT_RESERVEDFIELD_OP: u16 = 0x0031i32 as u16;

const AML_PACKAGE_OP: u16 = 0x12i32 as u16;

const AML_QWORD_OP: u16 = 0x0ei32 as u16;

const AML_STRING_OP: u16 = 0x0di32 as u16;

const AML_VARIABLE_PACKAGE_OP: u16 = 0x13i32 as u16;

const AML_WORD_OP: u16 = 0x0bi32 as u16;

const ARGP_SUPERNAME: i32 = 0x0ci32;

const ARGP_TARGET: i32 = 0x0di32;

macro_rules! EXCEP_AML {
    ($code:expr) => {
        (($code) | 0x3000) as u32
    };
}

/// Macros to insert the exception code classes
macro_rules! EXCEP_ENV {
    ($code:expr) => {
        (($code) | 0x0000) as u32
    };
}

macro_rules! GET_CURRENT_ARG_TYPE {
    ($list:expr) => {
        ($list) & (0x1fi32 as u32)
    };
}

macro_rules! return_ACPI_STATUS__33 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__875!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__152 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__193!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__221 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__197!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__294 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__982!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__295 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__78!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__302 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__570!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__343 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__490!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__456 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__573!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__544 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__1003!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__672 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__1083!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__891 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__907!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__927 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__1082!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__936 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__855!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__1093 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__414!(u32, $status);
        }
    };
}

macro_rules! return_PTR {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    672u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__4 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    687u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__6 {
    ($pointer:expr) => {
        {
            let _param: *mut () = ($pointer) as *mut ();
            unsafe {
                acpi_ut_ptr_exit(
                    793u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__7 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    569u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__11 {
    ($pointer:expr) => {
        {
            let _param: *mut () = ($pointer) as *mut ();
            unsafe {
                acpi_ut_ptr_exit(
                    207u32,
                    c"acpi_ps_get_next_namestring".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut u8;
        }
    };
}

macro_rules! return_PTR__12 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    187u32,
                    c"acpi_ps_get_next_namestring".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut u8;
        }
    };
}

macro_rules! return_PTR__15 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    722u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__17 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    609u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__18 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    203u32,
                    c"acpi_ps_get_next_namestring".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut u8;
        }
    };
}

macro_rules! return_PTR__19 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    158u32,
                    c"acpi_ps_get_next_namestring".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut u8;
        }
    };
}

macro_rules! return_PTR__24 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    623u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__26 {
    ($pointer:expr) => {
        {
            let _param: *mut () = $pointer;
            unsafe {
                acpi_ut_ptr_exit(
                    773u32,
                    c"acpi_ps_get_next_field".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut acpi_parse_object;
        }
    };
}

macro_rules! return_PTR__29 {
    ($pointer:expr) => {
        {
            let _param: *mut () = ($pointer) as *mut ();
            unsafe {
                acpi_ut_ptr_exit(
                    124u32,
                    c"acpi_ps_get_next_package_end".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                    _param as *mut u8,
                )
            };
            return _param as *mut u8;
        }
    };
}

macro_rules! return_UINT32__6 {
    ($value:expr) => {
        {
            ACPI_TRACE_EXIT__525!(u32, $value);
        }
    };
}

macro_rules! return_UINT32__9 {
    ($value:expr) => {
        {
            ACPI_TRACE_EXIT__963!(u32, $value);
        }
    };
}

macro_rules! return_UINT32__18 {
    ($value:expr) => {
        {
            ACPI_TRACE_EXIT__937!(u32, $value);
        }
    };
}

unsafe extern "C" {
    static mut acpi_dbg_level: u32;
    static mut acpi_dbg_layer: u32;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn acpi_error(arg0: *const u8, arg1: u32, arg2: *const u8, ...);
    fn acpi_warning(arg0: *const u8, arg1: u32, arg2: *const u8, ...);
    fn acpi_debug_print(
        arg0: u32,
        arg1: u32,
        arg2: *const u8,
        arg3: *const u8,
        arg4: u32,
        arg5: *const u8,
        ...
    );
    fn acpi_ut_get_argument_type_name(arg0: u32) -> *const u8;
    fn acpi_ut_trace(arg0: u32, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn acpi_ut_trace_ptr(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: *const (),
    );
    fn acpi_ut_trace_u32(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: u32,
    );
    fn acpi_ut_exit(arg0: u32, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn acpi_ut_status_exit(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: u32,
    );
    fn acpi_ut_value_exit(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: u64,
    );
    fn acpi_ut_ptr_exit(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: *mut u8,
    );
    fn acpi_ut_prefixed_namespace_error(
        arg0: *const u8,
        arg1: u32,
        arg2: *mut acpi_generic_state,
        arg3: *const u8,
        arg4: u32,
    );
    fn acpi_ps_peek_opcode(arg0: *mut acpi_parse_state) -> u16;
    fn acpi_ps_append_arg(arg0: *mut acpi_parse_object, arg1: *mut acpi_parse_object);
    fn acpi_ps_get_arg(
        arg0: *mut acpi_parse_object,
        arg1: u32,
    ) -> *mut acpi_parse_object;
    fn acpi_ps_init_op(arg0: *mut acpi_parse_object, arg1: u16);
    fn acpi_ps_alloc_op(arg0: u16, arg1: *mut u8) -> *mut acpi_parse_object;
    fn acpi_ps_free_op(arg0: *mut acpi_parse_object);
    fn acpi_ps_is_leading_char(arg0: u32) -> u8;
    fn acpi_ps_set_name(arg0: *mut acpi_parse_object, arg1: u32);
    fn acpi_ns_lookup(
        arg0: *mut acpi_generic_state,
        arg1: *mut u8,
        arg2: u32,
        arg3: u32,
        arg4: u32,
        arg5: *mut acpi_walk_state,
        arg6: *mut *mut acpi_namespace_node,
    ) -> u32;
    fn acpi_ns_get_attached_object(
        arg0: *mut acpi_namespace_node,
    ) -> *mut acpi_operand_object;
    fn acpi_ds_method_error(arg0: u32, arg1: *mut acpi_walk_state) -> u32;
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_name_union {
    integer: u32,
    ascii: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_namespace_node {
    object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    flags: u16,
    name: acpi_name_union,
    parent: *mut acpi_namespace_node,
    child: *mut acpi_namespace_node,
    peer: *mut acpi_namespace_node,
    owner_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_handler_info {
    address: Option<unsafe extern "C" fn(*mut (), u32, *mut ()) -> u32>,
    context: *mut (),
    method_node: *mut acpi_namespace_node,
    original_flags: u8,
    originally_enabled: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_notify_info {
    device_node: *mut acpi_namespace_node,
    next: *mut acpi_gpe_notify_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_gpe_dispatch_info {
    method_node: *mut acpi_namespace_node,
    handler: *mut acpi_gpe_handler_info,
    notify_list: *mut acpi_gpe_notify_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_event_info {
    dispatch: acpi_gpe_dispatch_info,
    register_info: *mut acpi_gpe_register_info,
    flags: u8,
    gpe_number: u8,
    runtime_count: u8,
    disable_for_dispatch: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_address {
    space_id: u8,
    address: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_register_info {
    status_address: acpi_gpe_address,
    enable_address: acpi_gpe_address,
    base_gpe_number: u16,
    enable_for_wake: u8,
    enable_for_run: u8,
    mask_for_run: u8,
    enable_mask: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_block_info {
    node: *mut acpi_namespace_node,
    previous: *mut acpi_gpe_block_info,
    next: *mut acpi_gpe_block_info,
    xrupt_block: *mut acpi_gpe_xrupt_info,
    register_info: *mut acpi_gpe_register_info,
    event_info: *mut acpi_gpe_event_info,
    address: u64,
    register_count: u32,
    gpe_count: u16,
    block_base_number: u16,
    space_id: u8,
    initialized: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_xrupt_info {
    previous: *mut acpi_gpe_xrupt_info,
    next: *mut acpi_gpe_xrupt_info,
    gpe_block_list_head: *mut acpi_gpe_block_info,
    interrupt_number: u32,
}

// To differentiate various internal objs
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_common_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_update_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    object: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_pkg_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    index: u32,
    source_object: *mut acpi_operand_object,
    dest_object: *mut acpi_operand_object,
    walk_state: *mut acpi_walk_state,
    this_target_obj: *mut (),
    num_packages: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_control_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    opcode: u16,
    predicate_op: *mut acpi_parse_object,
    aml_predicate_start: *mut u8,
    package_end: *mut u8,
    loop_timeout: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_scope_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    node: *mut acpi_namespace_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_pscope_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    arg_count: u32,
    op: *mut acpi_parse_object,
    arg_end: *mut u8,
    pkg_end: *mut u8,
    arg_list: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_thread_state {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    current_sync_level: u8,
    walk_state_list: *mut acpi_walk_state,
    acquired_mutex_list: *mut acpi_operand_object,
    thread_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_result_values {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    obj_desc: [*mut acpi_operand_object; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_global_notify_handler {
    handler: Option<unsafe extern "C" fn(*mut (), u32, *mut ())>,
    context: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_notify_info {
    next: *mut (),
    descriptor_type: u8,
    flags: u8,
    value: u16,
    state: u16,
    handler_list_id: u8,
    node: *mut acpi_namespace_node,
    handler_list_head: *mut acpi_operand_object,
    global: *mut acpi_global_notify_handler,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_generic_state {
    common: acpi_common_state,
    control: acpi_control_state,
    update: acpi_update_state,
    scope: acpi_scope_state,
    parse_scope: acpi_pscope_state,
    pkg: acpi_pkg_state,
    thread: acpi_thread_state,
    results: acpi_result_values,
    notify: acpi_notify_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_opcode_info {
    name: *mut u8,
    parse_args: u32,
    runtime_args: u32,
    flags: u16,
    object_type: u8,
    class: u8,
    r#type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_parse_value {
    integer: u64,
    size: u32,
    string: *mut u8,
    buffer: *mut u8,
    name: *mut u8,
    arg: *mut acpi_parse_object,
}

// Parent op
// To differentiate various internal objs
// Type of Op
// AML opcode
// Address of declaration in AML
// Next op
// For use by interpreter
// Value or args associated with the opcode
// Number of elements in the arg list
// Used during AML disassembly
// Subtype used for disassembly
// Used for C-style operator name strings
// Op name (debug only)
// Inline comment
// End of node comment
// Comment associated with the first parameter of the name node
// Comments that come after } on the same as }
// comments that appears before this node
// comments that at the end of a block but before ) or }
// Filename associated with this node. Used for ASL/ASL+ converter
// Parent filename associated with this node. Used for ASL/ASL+ converter
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_parse_obj_common {
    parent: *mut acpi_parse_object,
    descriptor_type: u8,
    flags: u8,
    aml_opcode: u16,
    aml: *mut u8,
    next: *mut acpi_parse_object,
    node: *mut acpi_namespace_node,
    value: acpi_parse_value,
    arg_list_length: u8,
    disasm_flags: u16,
    disasm_opcode: u8,
    operator_symbol: *mut u8,
    aml_op_name: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_parse_obj_named {
    parent: *mut acpi_parse_object,
    descriptor_type: u8,
    flags: u8,
    aml_opcode: u16,
    aml: *mut u8,
    next: *mut acpi_parse_object,
    node: *mut acpi_namespace_node,
    value: acpi_parse_value,
    arg_list_length: u8,
    disasm_flags: u16,
    disasm_opcode: u8,
    operator_symbol: *mut u8,
    aml_op_name: [u8; 16],
    path: *mut u8,
    data: *mut u8,
    length: u32,
    name: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_parse_obj_asl {
    parent: *mut acpi_parse_object,
    descriptor_type: u8,
    flags: u8,
    aml_opcode: u16,
    aml: *mut u8,
    next: *mut acpi_parse_object,
    node: *mut acpi_namespace_node,
    value: acpi_parse_value,
    arg_list_length: u8,
    disasm_flags: u16,
    disasm_opcode: u8,
    operator_symbol: *mut u8,
    aml_op_name: [u8; 16],
    child: *mut acpi_parse_object,
    parent_method: *mut acpi_parse_object,
    filename: *mut u8,
    file_changed: u8,
    parent_filename: *mut u8,
    external_name: *mut u8,
    namepath: *mut u8,
    name_seg: [u8; 4],
    extra_value: u32,
    column: u32,
    line_number: u32,
    logical_line_number: u32,
    logical_byte_offset: u32,
    end_line: u32,
    end_logical_line: u32,
    acpi_btype: u32,
    aml_length: u32,
    aml_subtree_length: u32,
    final_aml_length: u32,
    final_aml_offset: u32,
    compile_flags: u32,
    parse_opcode: u16,
    aml_opcode_length: u8,
    aml_pkg_len_bytes: u8,
    extra: u8,
    parse_op_name: [u8; 20],
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_parse_object {
    common: acpi_parse_obj_common,
    named: acpi_parse_obj_named,
    asl: acpi_parse_obj_asl,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_parse_state {
    aml_start: *mut u8,
    aml: *mut u8,
    aml_end: *mut u8,
    pkg_start: *mut u8,
    pkg_end: *mut u8,
    start_op: *mut acpi_parse_object,
    start_node: *mut acpi_namespace_node,
    scope: *mut acpi_generic_state,
    start_scope: *mut acpi_parse_object,
    aml_size: u32,
}

// Objects linked to parent NS node
// To differentiate various internal objs
// acpi_object_type
// For object deletion management
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_common {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_integer {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    fill: [u8; 3],
    value: u64,
}

// Note: The String and Buffer object must be identical through the
// pointer and length elements. There is code that depends on this.
//
// Fields common to both Strings and Buffers
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_string {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    pointer: *mut u8,
    length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_buffer {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    pointer: *mut u8,
    length: u32,
    aml_length: u32,
    aml_start: *mut u8,
    node: *mut acpi_namespace_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_package {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    node: *mut acpi_namespace_node,
    elements: *mut *mut acpi_operand_object,
    aml_start: *mut u8,
    aml_length: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_event {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    os_semaphore: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_mutex {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    sync_level: u8,
    acquisition_depth: u16,
    os_mutex: *mut (),
    thread_id: u64,
    owner_thread: *mut acpi_thread_state,
    prev: *mut acpi_operand_object,
    next: *mut acpi_operand_object,
    node: *mut acpi_namespace_node,
    original_sync_level: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_region {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    space_id: u8,
    node: *mut acpi_namespace_node,
    handler: *mut acpi_operand_object,
    next: *mut acpi_operand_object,
    address: u64,
    length: u32,
    pointer: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_method {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    info_flags: u8,
    param_count: u8,
    sync_level: u8,
    mutex: *mut acpi_operand_object,
    node: *mut acpi_operand_object,
    aml_start: *mut u8,
    dispatch: __SlateRecord_acobject_h_160,
    aml_length: u32,
    owner_id: u16,
    thread_count: u8,
}

// Common fields for objects that support ASL notifications
// Handlers for system/device notifies
// Handler for Address space
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_notify_common {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    notify_list: [*mut acpi_operand_object; 2],
    handler: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_device {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    notify_list: [*mut acpi_operand_object; 2],
    handler: *mut acpi_operand_object,
    gpe_block: *mut acpi_gpe_block_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_acobject_h_160 {
    implementation: Option<unsafe extern "C" fn(*mut acpi_walk_state) -> u32>,
    handler: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_power_resource {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    notify_list: [*mut acpi_operand_object; 2],
    handler: *mut acpi_operand_object,
    system_level: u32,
    resource_order: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_processor {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    proc_id: u8,
    length: u8,
    notify_list: [*mut acpi_operand_object; 2],
    handler: *mut acpi_operand_object,
    address: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_thermal_zone {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    notify_list: [*mut acpi_operand_object; 2],
    handler: *mut acpi_operand_object,
}

// Common bitfield for the field objects
// "Field Datum"  -- a datum from the actual field object
// "Buffer Datum" -- a datum from a user buffer, read from or to be written to the field
// Access, update, and lock bits
// From access_as keyword
// Read/Write size in bytes
// Link back to parent node
// Length of field in bits
// Byte offset within containing object
// Value to store into the Bank or Index register
// Bit offset within first field datum (0-63)
// For serial regions/fields
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_field_common {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    field_flags: u8,
    attribute: u8,
    access_byte_width: u8,
    node: *mut acpi_namespace_node,
    bit_length: u32,
    base_byte_offset: u32,
    value: u32,
    start_field_bit_offset: u8,
    access_length: u8,
    region_obj: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_region_field {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    field_flags: u8,
    attribute: u8,
    access_byte_width: u8,
    node: *mut acpi_namespace_node,
    bit_length: u32,
    base_byte_offset: u32,
    value: u32,
    start_field_bit_offset: u8,
    access_length: u8,
    resource_length: u16,
    region_obj: *mut acpi_operand_object,
    resource_buffer: *mut u8,
    pin_number_index: u16,
    internal_pcc_buffer: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_bank_field {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    field_flags: u8,
    attribute: u8,
    access_byte_width: u8,
    node: *mut acpi_namespace_node,
    bit_length: u32,
    base_byte_offset: u32,
    value: u32,
    start_field_bit_offset: u8,
    access_length: u8,
    region_obj: *mut acpi_operand_object,
    bank_obj: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_index_field {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    field_flags: u8,
    attribute: u8,
    access_byte_width: u8,
    node: *mut acpi_namespace_node,
    bit_length: u32,
    base_byte_offset: u32,
    value: u32,
    start_field_bit_offset: u8,
    access_length: u8,
    index_obj: *mut acpi_operand_object,
    data_obj: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_buffer_field {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    field_flags: u8,
    attribute: u8,
    access_byte_width: u8,
    node: *mut acpi_namespace_node,
    bit_length: u32,
    base_byte_offset: u32,
    value: u32,
    start_field_bit_offset: u8,
    access_length: u8,
    is_create_field: u8,
    buffer_obj: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_notify_handler {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    node: *mut acpi_namespace_node,
    handler_type: u32,
    handler: Option<unsafe extern "C" fn(*mut (), u32, *mut ())>,
    context: *mut (),
    next: [*mut acpi_operand_object; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_addr_handler {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    space_id: u8,
    handler_flags: u8,
    handler: Option<unsafe extern "C" fn(u32, u64, u32, *mut u64, *mut (), *mut ()) -> u32>,
    node: *mut acpi_namespace_node,
    context: *mut (),
    context_mutex: *mut (),
    setup: Option<unsafe extern "C" fn(*mut (), u32, *mut (), *mut *mut ()) -> u32>,
    region_list: *mut acpi_operand_object,
    next: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_reference {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    class: u8,
    target_type: u8,
    resolved: u8,
    object: *mut (),
    node: *mut acpi_namespace_node,
    r#where: *mut *mut acpi_operand_object,
    index_pointer: *mut u8,
    aml: *mut u8,
    value: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_extra {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    method_REG: *mut acpi_namespace_node,
    scope_node: *mut acpi_namespace_node,
    region_context: *mut (),
    aml_start: *mut u8,
    aml_length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_data {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    handler: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    pointer: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_object_cache_list {
    next_object: *mut acpi_operand_object,
    descriptor_type: u8,
    r#type: u8,
    reference_count: u16,
    flags: u8,
    next: *mut acpi_operand_object,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_operand_object {
    common: acpi_object_common,
    integer: acpi_object_integer,
    string: acpi_object_string,
    buffer: acpi_object_buffer,
    package: acpi_object_package,
    event: acpi_object_event,
    method: acpi_object_method,
    mutex: acpi_object_mutex,
    region: acpi_object_region,
    common_notify: acpi_object_notify_common,
    device: acpi_object_device,
    power_resource: acpi_object_power_resource,
    processor: acpi_object_processor,
    thermal_zone: acpi_object_thermal_zone,
    common_field: acpi_object_field_common,
    field: acpi_object_region_field,
    buffer_field: acpi_object_buffer_field,
    bank_field: acpi_object_bank_field,
    index_field: acpi_object_index_field,
    notify: acpi_object_notify_handler,
    address_space: acpi_object_addr_handler,
    reference: acpi_object_reference,
    extra: acpi_object_extra,
    data: acpi_object_data,
    cache: acpi_object_cache_list,
    node: acpi_namespace_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_walk_state {
    next: *mut acpi_walk_state,
    descriptor_type: u8,
    walk_type: u8,
    opcode: u16,
    next_op_info: u8,
    num_operands: u8,
    operand_index: u8,
    owner_id: u16,
    last_predicate: u8,
    current_result: u8,
    return_used: u8,
    scope_depth: u8,
    pass_number: u8,
    namespace_override: u8,
    result_size: u8,
    result_count: u8,
    aml: *mut u8,
    arg_types: u32,
    method_breakpoint: u32,
    user_breakpoint: u32,
    parse_flags: u32,
    parser_state: acpi_parse_state,
    prev_arg_types: u32,
    arg_count: u32,
    method_nesting_depth: u16,
    method_is_nested: u8,
    arguments: [acpi_namespace_node; 7],
    local_variables: [acpi_namespace_node; 8],
    operands: [*mut acpi_operand_object; 9],
    params: *mut *mut acpi_operand_object,
    aml_last_while: *mut u8,
    caller_return_desc: *mut *mut acpi_operand_object,
    control_state: *mut acpi_generic_state,
    deferred_node: *mut acpi_namespace_node,
    implicit_return_obj: *mut acpi_operand_object,
    method_call_node: *mut acpi_namespace_node,
    method_call_op: *mut acpi_parse_object,
    method_desc: *mut acpi_operand_object,
    method_node: *mut acpi_namespace_node,
    method_pathname: *mut u8,
    op: *mut acpi_parse_object,
    op_info: *const acpi_opcode_info,
    origin: *mut acpi_parse_object,
    result_obj: *mut acpi_operand_object,
    results: *mut acpi_generic_state,
    return_desc: *mut acpi_operand_object,
    scope_info: *mut acpi_generic_state,
    prev_op: *mut acpi_parse_object,
    next_op: *mut acpi_parse_object,
    thread: *mut acpi_thread_state,
    descending_callback: Option<unsafe extern "C" fn(*mut acpi_walk_state, *mut *mut acpi_parse_object) -> u32>,
    ascending_callback: Option<unsafe extern "C" fn(*mut acpi_walk_state) -> u32>,
}

const ACPI_IMODE_EXECUTE: u32 = 3;

static _acpi_module_name: [u8; 7] = *b"psargs\0";

// FUNCTION:    acpi_ps_get_next_package_length
//
// PARAMETERS:  parser_state        - Current parser state object
//
// RETURN:      Decoded package length. On completion, the AML pointer points
//              past the length byte or bytes.
//
// DESCRIPTION: Decode and return a package length field.
//              Note: Largest package length is 28 bits, from ACPI specification
/// Local prototypes
fn acpi_ps_get_next_package_length(parser_state: *mut acpi_parse_state) -> u32 {
    let aml: *mut u8 = unsafe { (*parser_state).aml };
    let mut package_length: u32 = 0;
    let mut byte_count: u32 = 0;
    let mut byte_zero_mask: u8 = 0x3f; // Default [0:5]
    let mut remaining: u32 = 0;
    ACPI_FUNCTION_TRACE__218!();
    // Byte 0 bits [6:7] contain the number of additional bytes
    // used to encode the package length, either 0,1,2, or 3
    // Check if we have at least one byte to read
    remaining = unsafe { ACPI_PTR_DIFF!((*parser_state).aml_end, aml) as u32 };
    if remaining == 0 {
        return_UINT32__18!(0i32);
    }
    byte_count = ((unsafe { *aml.wrapping_offset(0 as isize) as i32 }) >> 6i32) as u32;
    // Validate byte_count and ensure we have enough bytes to read
    if byte_count >= remaining {
        // Clamp to available bytes and advance to end
        unsafe {
            (*parser_state).aml = (*parser_state).aml_end;
        }
        return_UINT32__9!(0i32);
    }
    unsafe {
        (*parser_state).aml = (*parser_state).aml
            .wrapping_offset((byte_count as u64).wrapping_add(1) as isize);
    }
    // Get bytes 3, 2, 1 as needed
    while byte_count != 0 {
        // Final bit positions for the package length bytes:
        //      Byte3->[20:27]
        //      Byte2->[12:19]
        //      Byte1->[04:11]
        //      Byte0->[00:03]
        package_length |= ((unsafe { *aml.wrapping_offset(byte_count as isize) as i32 })
            << (byte_count << 3i32).wrapping_sub(4)) as u32;
        byte_zero_mask = 0x0f; // Use bits [0:3] of byte 0
        byte_count = byte_count.wrapping_sub(1);
    }
    // Byte 0 is a special case, either bits [0:3] or [0:5] are used
    package_length |= ((unsafe { *aml.wrapping_offset(0 as isize) as i32 })
        & (byte_zero_mask as i32)) as u32;
    return_UINT32__6!(package_length);
}

// FUNCTION:    acpi_ps_get_next_package_end
//
// PARAMETERS:  parser_state        - Current parser state object
//
// RETURN:      Pointer to end-of-package +1
//
// DESCRIPTION: Get next package length and return a pointer past the end of
//              the package. Consumes the package length field
#[unsafe(no_mangle)]
extern "C" fn acpi_ps_get_next_package_end(
    parser_state: *mut acpi_parse_state,
) -> *mut u8 {
    let start: *mut u8 = unsafe { (*parser_state).aml };
    let mut package_length: u32 = 0;
    ACPI_FUNCTION_TRACE__275!();
    // Function below updates parser_state->Aml
    package_length = acpi_ps_get_next_package_length(parser_state);
    return_PTR__29!(start.wrapping_offset(package_length as isize)); // end of package
    unsafe { core::mem::zeroed() }
}

// FUNCTION:    acpi_ps_get_next_namestring
//
// PARAMETERS:  parser_state        - Current parser state object
//
// RETURN:      Pointer to the start of the name string (pointer points into
//              the AML.
//
// DESCRIPTION: Get next raw namestring within the AML stream. Handles all name
//              prefix characters. Set parser state to point past the string.
//              (Name is consumed from the AML.)
#[unsafe(no_mangle)]
extern "C" fn acpi_ps_get_next_namestring(
    parser_state: *mut acpi_parse_state,
) -> *mut u8 {
    let mut start: *mut u8 = unsafe { (*parser_state).aml };
    let mut end: *mut u8 = unsafe { (*parser_state).aml };
    ACPI_FUNCTION_TRACE__139!();
    // Point past any namestring prefix characters (backslash or carat)
    while end < unsafe { (*parser_state).aml_end }
        && unsafe { ACPI_IS_ROOT_PREFIX!(*end) || ACPI_IS_PARENT_PREFIX!(*end) } {
        end = end.wrapping_offset(1 as isize);
    }
    if end >= unsafe { (*parser_state).aml_end } {
        unsafe {
            (*parser_state).aml = (*parser_state).aml_end;
        }
        return_PTR__19!(core::ptr::null_mut::<()>());
    }
    // Decode the path prefix character
    match unsafe { *end as i32 } {
        0 => {
            if end == start {
                start = core::ptr::null_mut::<u8>();
            } // null_name
            end = end.wrapping_offset(1 as isize);
        }
        0x2e => {
            end = end
                .wrapping_offset(
                    1i32.wrapping_add(2i32.wrapping_mul(ACPI_NAMESEG_SIZE)) as isize,
                ); // Two name segments
        }
        0x2f => {
            if end.wrapping_offset(1 as isize) >= unsafe { (*parser_state).aml_end } {
                unsafe {
                    (*parser_state).aml = (*parser_state).aml_end;
                }
                return_PTR__12!(core::ptr::null_mut::<()>());
            } // Multiple name segments, 4 chars each, count in next byte
            end = end
                .wrapping_offset(
                    2i32
                        .wrapping_add(
                            unsafe {
                                (*end.wrapping_offset(1 as isize) as i32)
                                    .wrapping_mul(ACPI_NAMESEG_SIZE)
                            },
                        ) as isize,
                );
        }
        _ => {
            end = end.wrapping_offset(ACPI_NAMESEG_SIZE as isize); // Single name segment
        }
    }
    if end > unsafe { (*parser_state).aml_end } {
        unsafe {
            (*parser_state).aml = (*parser_state).aml_end;
        }
        return_PTR__18!(core::ptr::null_mut::<()>());
    }
    unsafe {
        (*parser_state).aml = end;
    }
    return_PTR__11!(start as *mut u8);
}

// FUNCTION:    acpi_ps_get_next_namepath
//
// PARAMETERS:  parser_state        - Current parser state object
//              arg                 - Where the namepath will be stored
//              arg_count           - If the namepath points to a control method
//                                    the method's argument is returned here.
//              possible_method_call - Whether the namepath can possibly be the
//                                    start of a method call
//
// RETURN:      Status
//
// DESCRIPTION: Get next name (if method call, return # of required args).
//              Names are looked up in the internal namespace to determine
//              if the name represents a control method. If a method
//              is found, the number of arguments to the method is returned.
//              This information is critical for parsing to continue correctly.
#[unsafe(no_mangle)]
extern "C" fn acpi_ps_get_next_namepath(
    walk_state: *mut acpi_walk_state,
    parser_state: *mut acpi_parse_state,
    arg: *mut acpi_parse_object,
    possible_method_call: u8,
) -> u32 {
    let mut status: u32 = 0;
    let mut path: *mut u8 = core::ptr::null_mut();
    let mut name_op: *mut acpi_parse_object = core::ptr::null_mut();
    let mut method_desc: *mut acpi_operand_object = core::ptr::null_mut();
    let mut node: *mut acpi_namespace_node = core::ptr::null_mut();
    let start: *mut u8 = unsafe { (*parser_state).aml };
    ACPI_FUNCTION_TRACE__213!();
    path = acpi_ps_get_next_namestring(parser_state);
    unsafe { acpi_ps_init_op(arg, AML_INT_NAMEPATH_OP) };
    // Null path case is allowed, just exit
    if ::slate_support::opaque_is_null(path) {
        unsafe {
            (*arg).common.value.name = path;
        }
        return_ACPI_STATUS__343!(AE_OK);
    }
    // Lookup the name in the internal namespace, starting with the current
    // scope. We don't want to add anything new to the namespace here,
    // however, so we use MODE_EXECUTE.
    // Allow searching of the parent tree, but don't open a new scope -
    // we just want to lookup the object (must be mode EXECUTE to perform
    // the upsearch)
    status = unsafe {
        acpi_ns_lookup(
            (*walk_state).scope_info,
            path,
            ACPI_TYPE_ANY as u32,
            ACPI_IMODE_EXECUTE,
            (ACPI_NS_SEARCH_PARENT | ACPI_NS_DONT_OPEN_SCOPE) as u32,
            core::ptr::null_mut::<acpi_walk_state>(),
            core::ptr::addr_of_mut!(node),
        )
    };
    // If this name is a control method invocation, we must
    // setup the method call
    if ACPI_SUCCESS!(status) && possible_method_call != 0
        && (unsafe { (*node).r#type as i32 }) == ACPI_TYPE_METHOD {
        if (unsafe { GET_CURRENT_ARG_TYPE!((*walk_state).arg_types) })
            == (ARGP_SUPERNAME as u32)
            || (unsafe { GET_CURRENT_ARG_TYPE!((*walk_state).arg_types) })
                == (ARGP_TARGET as u32) {
            // acpi_ps_get_next_namestring has increased the AML pointer past
            // the method invocation namestring, so we need to restore the
            // saved AML pointer back to the original method invocation
            // namestring.
            unsafe {
                (*walk_state).parser_state.aml = start;
                (*walk_state).arg_count = 1;
            }
            unsafe { acpi_ps_init_op(arg, AML_INT_METHODCALL_OP) };
        }
        // This name is actually a control method invocation
        method_desc = unsafe { acpi_ns_get_attached_object(node) };
        unsafe {
            ACPI_DEBUG_PRINT__4!(
                0x00000040i32 as u32,
                0x00000020i32,
                292i32,
                c"acpi_ps_get_next_namepath".as_ptr() as *mut u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                c"Control Method invocation %4.4s - %p Desc %p Path=%p\n".as_ptr()
                    as *mut u8,
                (*node).name.ascii.as_mut_ptr(),
                node,
                method_desc,
                path
            );
        }
        name_op = unsafe { acpi_ps_alloc_op(AML_INT_NAMEPATH_OP, start) };
        if ::slate_support::opaque_is_null(name_op) {
            return_ACPI_STATUS__927!(AE_NO_MEMORY!());
        }
        // Change Arg into a METHOD CALL and attach name to it
        unsafe { acpi_ps_init_op(arg, AML_INT_METHODCALL_OP) };
        unsafe {
            (*name_op).common.value.name = path;
        }
        // Point METHODCALL/NAME to the METHOD Node
        unsafe {
            (*name_op).common.node = node;
        }
        unsafe { acpi_ps_append_arg(arg, name_op) };
        if ::slate_support::opaque_is_null(method_desc) {
            ACPI_ERROR!(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                312i32,
                c"Control Method %p has no attached object".as_ptr() as *mut u8,
                node
            );
            return_ACPI_STATUS__936!(AE_AML_INTERNAL!());
        }
        unsafe {
            ACPI_DEBUG_PRINT__2!(
                0x00000040i32 as u32,
                0x00000020i32,
                318i32,
                c"acpi_ps_get_next_namepath".as_ptr() as *mut u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                c"Control Method - %p Args %X\n".as_ptr() as *mut u8,
                node,
                (*method_desc).method.param_count as i32
            );
        }
        // Get the number of arguments to expect
        unsafe {
            (*walk_state).arg_count = (*method_desc).method.param_count as u32;
        }
        return_ACPI_STATUS__152!(AE_OK);
    }
    // Special handling if the name was not found during the lookup -
    // some not_found cases are allowed
    if status == AE_NOT_FOUND!() {
        // 1) not_found is ok during load pass 1/2 (allow forward references)
        if (unsafe { (*walk_state).parse_flags }) & (ACPI_PARSE_MODE_MASK as u32)
            != (ACPI_PARSE_EXECUTE as u32) {
            status = AE_OK;
        } else {
            if (unsafe { (*(*walk_state).op).common.aml_opcode as i32 })
                == (AML_CONDITIONAL_REF_OF_OP as i32) {
                status = AE_OK;
            } else {
                if !::slate_support::opaque_is_null(unsafe { (*arg).common.parent })
                    && ((unsafe { (*(*arg).common.parent).common.aml_opcode as i32 })
                        == (AML_PACKAGE_OP as i32)
                        || (unsafe { (*(*arg).common.parent).common.aml_opcode as i32 })
                            == (AML_VARIABLE_PACKAGE_OP as i32)) {
                    status = AE_OK;
                }
            }
        } // 2) not_found during a cond_ref_of(x) is ok by definition
        // 3) not_found while building a Package is ok at this point, we
        // may flag as an error later if slack mode is not enabled.
        // (Some ASL code depends on allowing this behavior)
    }
    // Final exception check (may have been changed from code above)
    if ACPI_FAILURE!(status) != 0 {
        unsafe {
            ACPI_ERROR_NAMESPACE__18!((*walk_state).scope_info, path, status);
        }
        if (unsafe { (*walk_state).parse_flags }) & (ACPI_PARSE_MODE_MASK as u32)
            == (ACPI_PARSE_EXECUTE as u32) {
            // Report a control method execution error
            status = unsafe { acpi_ds_method_error(status, walk_state) };
        }
    }
    // Save the namepath
    unsafe {
        (*arg).common.value.name = path;
    }
    return_ACPI_STATUS__891!(status);
}

// FUNCTION:    acpi_ps_get_next_simple_arg
//
// PARAMETERS:  parser_state        - Current parser state object
//              arg_type            - The argument type (AML_*_ARG)
//              arg                 - Where the argument is returned
//
// RETURN:      None
//
// DESCRIPTION: Get the next simple argument (constant, string, or namestring)
#[unsafe(no_mangle)]
extern "C" fn acpi_ps_get_next_simple_arg(
    parser_state: *mut acpi_parse_state,
    arg_type: u32,
    arg: *mut acpi_parse_object,
) {
    let mut length: u32 = 0;
    let mut opcode: u16 = 0;
    let aml: *mut u8 = unsafe { (*parser_state).aml };
    let remaining: u32 = unsafe { ACPI_PTR_DIFF!((*parser_state).aml_end, aml) as u32 };
    let mut partial_value: u64 = 0;
    ACPI_FUNCTION_TRACE_U32__7!(arg_type);
    match arg_type {
        0x01 => {
            opcode = AML_BYTE_OP; // Get 1 byte from the AML stream
            if remaining >= 1 {
                unsafe {
                    (*arg).common.value.integer = *aml as u64;
                }
                length = 1;
            } else {
                unsafe {
                    (*arg).common.value.integer = 0;
                }
                length = 0;
            }
        }
        0x10 => {
            opcode = AML_WORD_OP; // Get 2 bytes from the AML stream
            if remaining >= 2 {
                unsafe {
                    ACPI_MOVE_16_TO_64!(
                        core::ptr::addr_of_mut!((*arg).common.value.integer),
                        aml
                    );
                }
                length = 2;
            } else {
                unsafe {
                    (*arg).common.value.integer = 0;
                }
                length = 0;
                if remaining > 0 {
                    partial_value = 0;
                    unsafe {
                        memcpy(
                            core::ptr::addr_of_mut!(partial_value) as *mut (),
                            aml as *const (),
                            remaining as u64,
                        )
                    };
                    unsafe {
                        (*arg).common.value.integer = partial_value;
                    }
                    length = remaining;
                }
            }
        }
        0x06 => {
            opcode = AML_DWORD_OP; // Get 4 bytes from the AML stream
            if remaining >= 4 {
                unsafe {
                    ACPI_MOVE_32_TO_64!(
                        core::ptr::addr_of_mut!((*arg).common.value.integer),
                        aml
                    );
                }
                length = 4;
            } else {
                unsafe {
                    (*arg).common.value.integer = 0;
                }
                length = 0;
                if remaining > 0 {
                    partial_value = 0;
                    unsafe {
                        memcpy(
                            core::ptr::addr_of_mut!(partial_value) as *mut (),
                            aml as *const (),
                            remaining as u64,
                        )
                    };
                    unsafe {
                        (*arg).common.value.integer = partial_value;
                    }
                    length = remaining;
                }
            }
        }
        0x11 => {
            opcode = AML_QWORD_OP; // Get 8 bytes from the AML stream
            if remaining >= 8 {
                unsafe {
                    ACPI_MOVE_64_TO_64!(
                        core::ptr::addr_of_mut!((*arg).common.value.integer),
                        aml
                    );
                }
                length = 8;
            } else {
                unsafe {
                    (*arg).common.value.integer = 0;
                }
                length = 0;
                if remaining > 0 {
                    partial_value = 0;
                    unsafe {
                        memcpy(
                            core::ptr::addr_of_mut!(partial_value) as *mut (),
                            aml as *const (),
                            remaining as u64,
                        )
                    };
                    unsafe {
                        (*arg).common.value.integer = partial_value;
                    }
                    length = remaining;
                }
            }
        }
        0x03 => {
            opcode = AML_STRING_OP; // Get a pointer to the string, point past the string
            unsafe {
                (*arg).common.value.string = ACPI_CAST_PTR!(u8, aml);
            }
            // Find the null terminator
            length = 0;
            while length < remaining
                && (unsafe { *aml.wrapping_offset(length as isize) }) != 0 {
                length = length.wrapping_add(1);
            }
            if length < remaining {
                // Account for the terminating null
                length = length.wrapping_add(1);
            } else {
                // No terminator found - add null at buffer boundary
                // and report a warning
                unsafe {
                    ACPI_WARNING!(
                        core::ptr::addr_of!(_acpi_module_name) as *const u8,
                        505i32,
                        c"Invalid AML string: no null terminator, truncating at offset %u"
                            .as_ptr() as *mut u8,
                        (aml.offset_from((*parser_state).aml as *mut u8) as i64) as u32
                    );
                }
                // Add null terminator at the boundary
                if remaining > 0 {
                    unsafe {
                        *aml.wrapping_offset(remaining.wrapping_sub(1) as isize) = 0;
                    }
                    length = remaining;
                }
            }
        }
        0x08 | 0x09 => {
            unsafe { acpi_ps_init_op(arg, AML_INT_NAMEPATH_OP) };
            unsafe {
                (*arg).common.value.name = acpi_ps_get_next_namestring(parser_state);
            }
            unsafe {
                acpi_ut_exit(
                    523u32,
                    c"acpi_ps_get_next_simple_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                )
            };
            return;
        }
        _ => {
            ACPI_ERROR!(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                527i32,
                c"Invalid ArgType 0x%X".as_ptr() as *mut u8,
                arg_type
            );
            unsafe {
                acpi_ut_exit(
                    528u32,
                    c"acpi_ps_get_next_simple_arg".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000020u32,
                )
            };
            return;
        }
    }
    unsafe { acpi_ps_init_op(arg, opcode) };
    unsafe {
        (*parser_state).aml = (*parser_state).aml.wrapping_offset(length as isize);
    }
    unsafe {
        acpi_ut_exit(
            533u32,
            c"acpi_ps_get_next_simple_arg".as_ptr() as *const u8,
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            0x00000020u32,
        )
    };
    return;
}

// FUNCTION:    acpi_ps_get_next_field
//
// PARAMETERS:  parser_state        - Current parser state object
//
// RETURN:      A newly allocated FIELD op
//
// DESCRIPTION: Get next field (named_field, reserved_field, or access_field)
fn acpi_ps_get_next_field(
    parser_state: *mut acpi_parse_state,
) -> *mut acpi_parse_object {
    let mut aml: *mut u8 = core::ptr::null_mut();
    let mut field: *mut acpi_parse_object = core::ptr::null_mut();
    let mut arg: *mut acpi_parse_object = core::ptr::null_mut::<acpi_parse_object>();
    let mut opcode: u16 = 0;
    let mut name: u32 = 0;
    let mut access_type: u8 = 0;
    let mut access_attribute: u8 = 0;
    let mut access_length: u8 = 0;
    let mut pkg_length: u32 = 0;
    let mut pkg_end: *mut u8 = core::ptr::null_mut();
    let mut buffer_length: u32 = 0;
    ACPI_FUNCTION_TRACE__97!();
    aml = unsafe { (*parser_state).aml };
    if aml >= unsafe { (*parser_state).aml_end } {
        return_PTR__7!(core::ptr::null_mut::<()>());
    }
    // Determine field type
    match unsafe { ACPI_GET8!((*parser_state).aml) as i32 } {
        0x00 => {
            opcode = AML_INT_RESERVEDFIELD_OP;
            unsafe {
                (*parser_state).aml = (*parser_state).aml.wrapping_offset(1 as isize);
            }
        }
        0x01 => {
            opcode = AML_INT_ACCESSFIELD_OP;
            unsafe {
                (*parser_state).aml = (*parser_state).aml.wrapping_offset(1 as isize);
            }
        }
        0x02 => {
            opcode = AML_INT_CONNECTION_OP;
            unsafe {
                (*parser_state).aml = (*parser_state).aml.wrapping_offset(1 as isize);
            }
        }
        0x03 => {
            opcode = AML_INT_EXTACCESSFIELD_OP;
            unsafe {
                (*parser_state).aml = (*parser_state).aml.wrapping_offset(1 as isize);
            }
        }
        _ => {
            opcode = AML_INT_NAMEDFIELD_OP;
        }
    }
    // Allocate a new field op
    field = unsafe { acpi_ps_alloc_op(opcode, aml) };
    if ::slate_support::opaque_is_null(field) {
        return_PTR__17!(core::ptr::null_mut::<()>());
    }
    // Decode the field type
    '__slate_break_1: {
        match opcode as i32 {
            0x0030 => {
                if unsafe {
                    (*parser_state).aml.wrapping_offset(ACPI_NAMESEG_SIZE as isize)
                        > (*parser_state).aml_end
                } {
                    unsafe { acpi_ps_free_op(field) };
                    return_PTR__24!(core::ptr::null_mut::<()>());
                } // Get the 4-character name
                unsafe {
                    ACPI_MOVE_32_TO_32!(
                        core::ptr::addr_of_mut!(name),
                        (*parser_state).aml
                    );
                }
                unsafe { acpi_ps_set_name(field, name) };
                unsafe {
                    (*parser_state).aml = (*parser_state).aml
                        .wrapping_offset(ACPI_NAMESEG_SIZE as isize);
                }
                // Get the length which is encoded as a package length
                unsafe {
                    (*field).common.value.size = acpi_ps_get_next_package_length(
                        parser_state,
                    );
                }
            }
            0x0031 => {
                unsafe {
                    (*field).common.value.size = acpi_ps_get_next_package_length(
                        parser_state,
                    );
                } // Get the length which is encoded as a package length
            }
            0x0032 | 0x0039 => {
                if unsafe {
                    (*parser_state).aml.wrapping_offset(2 as isize)
                        > (*parser_state).aml_end
                } {
                    unsafe { acpi_ps_free_op(field) };
                    return_PTR!(core::ptr::null_mut::<()>());
                }
                // Get access_type and access_attrib and merge into the field Op
                // access_type is first operand, access_attribute is second. stuff
                // these bytes into the node integer value for convenience.
                // Get the two bytes (Type/Attribute)
                access_type = unsafe { ACPI_GET8!((*parser_state).aml) };
                unsafe {
                    (*parser_state).aml = (*parser_state).aml
                        .wrapping_offset(1 as isize);
                }
                access_attribute = unsafe { ACPI_GET8!((*parser_state).aml) };
                unsafe {
                    (*parser_state).aml = (*parser_state).aml
                        .wrapping_offset(1 as isize);
                    (*field).common.value.integer = access_type as u64;
                    (*field).common.value.integer |= (((access_attribute as i32) << 8i32)
                        as u16) as u64;
                }
                // This opcode has a third byte, access_length
                if (opcode as i32) == (AML_INT_EXTACCESSFIELD_OP as i32) {
                    if unsafe { (*parser_state).aml >= (*parser_state).aml_end } {
                        unsafe { acpi_ps_free_op(field) };
                        return_PTR__4!(core::ptr::null_mut::<()>());
                    }
                    access_length = unsafe { ACPI_GET8!((*parser_state).aml) };
                    unsafe {
                        (*parser_state).aml = (*parser_state).aml
                            .wrapping_offset(1 as isize);
                        (*field).common.value.integer |= (((access_length as i32)
                            << 16i32) as u32) as u64;
                    }
                }
            }
            0x0038 => {
                aml = unsafe { (*parser_state).aml };
                // Argument for Connection operator can be either a Buffer
                // (resource descriptor), or a name_string.
                if (unsafe { ACPI_GET8!((*parser_state).aml) as i32 })
                    == (AML_BUFFER_OP as i32) {
                    unsafe {
                        (*parser_state).aml = (*parser_state).aml
                            .wrapping_offset(1 as isize);
                    }
                    pkg_end = unsafe { (*parser_state).aml };
                    pkg_length = acpi_ps_get_next_package_length(parser_state);
                    pkg_end = pkg_end.wrapping_offset(pkg_length as isize);
                    if (unsafe { (*parser_state).aml }) < pkg_end {
                        // Non-empty list
                        arg = unsafe { acpi_ps_alloc_op(AML_INT_BYTELIST_OP, aml) };
                        if ::slate_support::opaque_is_null(arg) {
                            unsafe { acpi_ps_free_op(field) };
                            return_PTR__15!(core::ptr::null_mut::<()>());
                        }
                        // Get the actual buffer length argument
                        opcode = unsafe { ACPI_GET8!((*parser_state).aml) as u16 };
                        unsafe {
                            (*parser_state).aml = (*parser_state).aml
                                .wrapping_offset(1 as isize);
                        }
                        match opcode as i32 {
                            0x0a => {
                                buffer_length = unsafe {
                                    ACPI_GET8!((*parser_state).aml) as u32
                                }; // AML_BYTEDATA_ARG
                                unsafe {
                                    (*parser_state).aml = (*parser_state).aml
                                        .wrapping_offset(1 as isize);
                                }
                            }
                            0x0b => {
                                buffer_length = unsafe {
                                    ACPI_GET16!((*parser_state).aml) as u32
                                }; // AML_WORDDATA_ARG
                                unsafe {
                                    (*parser_state).aml = (*parser_state).aml
                                        .wrapping_offset(2 as isize);
                                }
                            }
                            0x0c => {
                                buffer_length = unsafe {
                                    ACPI_GET32!((*parser_state).aml)
                                }; // AML_DWORDATA_ARG
                                unsafe {
                                    (*parser_state).aml = (*parser_state).aml
                                        .wrapping_offset(4 as isize);
                                }
                            }
                            _ => {
                                buffer_length = 0;
                            }
                        }
                        // Fill in bytelist data
                        unsafe {
                            (*arg).named.value.size = buffer_length;
                            (*arg).named.data = (*parser_state).aml;
                        }
                    }
                    // Skip to End of byte data
                    unsafe {
                        (*parser_state).aml = pkg_end;
                    }
                } else {
                    arg = unsafe { acpi_ps_alloc_op(AML_INT_NAMEPATH_OP, aml) };
                    if ::slate_support::opaque_is_null(arg) {
                        unsafe { acpi_ps_free_op(field) };
                        return_PTR__26!(core::ptr::null_mut::<()>());
                    }
                    // Get the Namestring argument
                    unsafe {
                        (*arg).common.value.name = acpi_ps_get_next_namestring(
                            parser_state,
                        );
                    }
                }
                // Link the buffer/namestring to parent (CONNECTION_OP)
                unsafe { acpi_ps_append_arg(field, arg) };
            }
            _ => {
                break '__slate_break_1; // Opcode was set in previous switch
            }
        }
    }
    return_PTR__6!(field);
}

// FUNCTION:    acpi_ps_free_field_list
//
// PARAMETERS:  start               - First Op in field list
//
// RETURN:      None.
//
// DESCRIPTION: Free all Op objects inside a field list.
fn acpi_ps_free_field_list(start: *mut acpi_parse_object) {
    let mut cur: *mut acpi_parse_object = start;
    let mut next: *mut acpi_parse_object = core::ptr::null_mut();
    let mut arg: *mut acpi_parse_object = core::ptr::null_mut();
    while !::slate_support::opaque_is_null(cur) {
        next = unsafe { (*cur).common.next };
        // AML_INT_CONNECTION_OP can have a single argument
        arg = unsafe { acpi_ps_get_arg(cur, 0u32) };
        if !::slate_support::opaque_is_null(arg) {
            unsafe { acpi_ps_free_op(arg) };
        }
        unsafe { acpi_ps_free_op(cur) };
        cur = next;
    }
}

// FUNCTION:    acpi_ps_get_next_arg
//
// PARAMETERS:  walk_state          - Current state
//              parser_state        - Current parser state object
//              arg_type            - The argument type (AML_*_ARG)
//              return_arg          - Where the next arg is returned
//
// RETURN:      Status, and an op object containing the next argument.
//
// DESCRIPTION: Get next argument (including complex list arguments that require
//              pushing the parser stack)
#[unsafe(no_mangle)]
extern "C" fn acpi_ps_get_next_arg(
    walk_state: *mut acpi_walk_state,
    parser_state: *mut acpi_parse_state,
    arg_type: u32,
    return_arg: *mut *mut acpi_parse_object,
) -> u32 {
    let mut arg: *mut acpi_parse_object = core::ptr::null_mut::<acpi_parse_object>();
    let mut prev: *mut acpi_parse_object = core::ptr::null_mut::<acpi_parse_object>();
    let mut field: *mut acpi_parse_object = core::ptr::null_mut();
    let mut subop: u32 = 0;
    let mut status: u32 = AE_OK;
    ACPI_FUNCTION_TRACE_PTR__65!(parser_state);
    unsafe {
        ACPI_DEBUG_PRINT__2!(
            0x00000040i32 as u32,
            0x00000020i32,
            858i32,
            c"acpi_ps_get_next_arg".as_ptr() as *mut u8,
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            c"Expected argument type ARGP: %s (%2.2X)\n".as_ptr() as *mut u8,
            acpi_ut_get_argument_type_name(arg_type),
            arg_type
        );
    }
    match arg_type {
        0x01 | 0x03 | 0x06 | 0x08 | 0x09 | 0x10 => {
            arg = unsafe {
                acpi_ps_alloc_op(AML_BYTE_OP, (*parser_state).aml)
            }; // Constants, strings, and namestrings are all the same size
            if ::slate_support::opaque_is_null(arg) {
                return_ACPI_STATUS__672!(AE_NO_MEMORY!());
            }
            acpi_ps_get_next_simple_arg(parser_state, arg_type, arg);
        }
        0x0b => {
            unsafe {
                (*parser_state).pkg_end = acpi_ps_get_next_package_end(parser_state);
            } // Package length, nothing returned
            if unsafe {
                (*parser_state).pkg_end > (*parser_state).aml_end
                    || (*parser_state).pkg_end < (*parser_state).aml
            } {
                return_ACPI_STATUS__456!(AE_AML_PACKAGE_LIMIT!());
            }
        }
        0x07 => {
            if unsafe { (*parser_state).aml < (*parser_state).pkg_end } {
                // Non-empty list
                while unsafe { (*parser_state).aml < (*parser_state).pkg_end } {
                    field = acpi_ps_get_next_field(parser_state);
                    if ::slate_support::opaque_is_null(field) {
                        if !::slate_support::opaque_is_null(arg) {
                            acpi_ps_free_field_list(arg);
                        }
                        return_ACPI_STATUS__302!(AE_NO_MEMORY!());
                    }
                    if !::slate_support::opaque_is_null(prev) {
                        unsafe {
                            (*prev).common.next = field;
                        }
                    } else {
                        arg = field;
                    }
                    prev = field;
                }
                // Skip to End of byte data
                unsafe {
                    (*parser_state).aml = (*parser_state).pkg_end;
                }
            }
        }
        0x02 => {
            if unsafe { (*parser_state).aml < (*parser_state).pkg_end } {
                // Non-empty list
                arg = unsafe {
                    acpi_ps_alloc_op(AML_INT_BYTELIST_OP, (*parser_state).aml)
                };
                if ::slate_support::opaque_is_null(arg) {
                    return_ACPI_STATUS__221!(AE_NO_MEMORY!());
                }
                // Fill in bytelist data
                unsafe {
                    (*arg).common.value.size = ACPI_PTR_DIFF!(
                        (*parser_state).pkg_end,
                        (*parser_state).aml
                    ) as u32;
                    (*arg).named.data = (*parser_state).aml;
                }
                // Skip to End of byte data
                unsafe {
                    (*parser_state).aml = (*parser_state).pkg_end;
                }
            }
        }
        0x12 | 0x13 => {
            unsafe {
                ACPI_DEBUG_PRINT__2!(
                    0x00000040i32 as u32,
                    0x00000020i32,
                    950i32,
                    c"acpi_ps_get_next_arg".as_ptr() as *mut u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    c"**** SimpleName/NameOrRef: %s (%2.2X)\n".as_ptr() as *mut u8,
                    acpi_ut_get_argument_type_name(arg_type),
                    arg_type
                );
            }
            subop = unsafe { acpi_ps_peek_opcode(parser_state) as u32 };
            if subop == 0 || (unsafe { acpi_ps_is_leading_char(subop) }) != 0
                || ACPI_IS_ROOT_PREFIX__2!(subop) || ACPI_IS_PARENT_PREFIX__2!(subop) {
                // null_name or name_string
                arg = unsafe {
                    acpi_ps_alloc_op(AML_INT_NAMEPATH_OP, (*parser_state).aml)
                };
                if ::slate_support::opaque_is_null(arg) {
                    return_ACPI_STATUS__294!(AE_NO_MEMORY!());
                }
                status = acpi_ps_get_next_namepath(
                    walk_state,
                    parser_state,
                    arg,
                    false as u8,
                );
                if ACPI_FAILURE!(status) != 0 {
                    unsafe { acpi_ps_free_op(arg) };
                    return_ACPI_STATUS__544!(status);
                }
            } else {
                // Single complex argument, nothing returned
                unsafe {
                    (*walk_state).arg_count = 1;
                }
            }
        }
        0x0c | 0x0d => {
            unsafe {
                ACPI_DEBUG_PRINT__2!(
                    0x00000040i32 as u32,
                    0x00000020i32,
                    988i32,
                    c"acpi_ps_get_next_arg".as_ptr() as *mut u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    c"**** Target/Supername: %s (%2.2X)\n".as_ptr() as *mut u8,
                    acpi_ut_get_argument_type_name(arg_type),
                    arg_type
                );
            }
            subop = unsafe { acpi_ps_peek_opcode(parser_state) as u32 };
            if subop == 0 || (unsafe { acpi_ps_is_leading_char(subop) }) != 0
                || ACPI_IS_ROOT_PREFIX__2!(subop) || ACPI_IS_PARENT_PREFIX__2!(subop) {
                // NULL target (zero). Convert to a NULL namepath
                arg = unsafe {
                    acpi_ps_alloc_op(AML_INT_NAMEPATH_OP, (*parser_state).aml)
                };
                if ::slate_support::opaque_is_null(arg) {
                    return_ACPI_STATUS__295!(AE_NO_MEMORY!());
                }
                status = acpi_ps_get_next_namepath(
                    walk_state,
                    parser_state,
                    arg,
                    true as u8,
                );
                if ACPI_FAILURE!(status) != 0 {
                    unsafe { acpi_ps_free_op(arg) };
                    return_ACPI_STATUS__1093!(status);
                }
                if (unsafe { (*arg).common.aml_opcode as i32 })
                    == (AML_INT_METHODCALL_OP as i32) {
                    // Free method call op and corresponding namestring sub-ob
                    unsafe { acpi_ps_free_op((*arg).common.value.arg) };
                    unsafe { acpi_ps_free_op(arg) };
                    arg = core::ptr::null_mut::<acpi_parse_object>();
                    unsafe {
                        (*walk_state).arg_count = 1;
                    }
                }
            } else {
                // Single complex argument, nothing returned
                unsafe {
                    (*walk_state).arg_count = 1;
                }
            }
        }
        0x04 | 0x0e => {
            unsafe {
                ACPI_DEBUG_PRINT__2!(
                    0x00000040i32 as u32,
                    0x00000020i32,
                    1036i32,
                    c"acpi_ps_get_next_arg".as_ptr() as *mut u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    c"**** TermArg/DataObj: %s (%2.2X)\n".as_ptr() as *mut u8,
                    acpi_ut_get_argument_type_name(arg_type),
                    arg_type
                );
            }
            // Single complex argument, nothing returned
            unsafe {
                (*walk_state).arg_count = 1;
            }
        }
        0x05 | 0x0a | 0x0f => {
            if unsafe { (*parser_state).aml < (*parser_state).pkg_end } {
                // Non-empty list of variable arguments, nothing returned
                unsafe {
                    (*walk_state).arg_count = ACPI_VAR_ARGS;
                }
            }
        }
        _ => {
            ACPI_ERROR!(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                1060i32,
                c"Invalid ArgType: 0x%X".as_ptr() as *mut u8,
                arg_type
            );
            status = AE_AML_OPERAND_TYPE!();
        }
    }
    unsafe {
        *return_arg = arg;
    }
    return_ACPI_STATUS__33!(status);
}
