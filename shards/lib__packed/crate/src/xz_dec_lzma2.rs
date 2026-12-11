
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
//! SPDX-License-Identifier: 0BSD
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
//! @a is a power of 2 value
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
//! __get_unaligned_t - read an unaligned value from memory.
//! @type:	the type to load from the pointer.
//! @ptr:	the pointer to load from.
//!
//! Use memcpy to affect an unaligned type sized load avoiding undefined behavior
//! from approaches like type punning that require -fno-strict-aliasing in order
//! to be correct. As type may be const, use __unqual_scalar_typeof to map to a
//! non-const type - you can't memcpy into a const type. The
//! __get_unaligned_ctrl_type gives __unqual_scalar_typeof its required
//! expression rather than type, a pointer is used to avoid warnings about mixing
//! the use of 0 and NULL. The void* cast silences ubsan warnings.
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
//! Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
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
//! restart by calling sys_restart_syscall
//! cpumask_bits - get the bits in a cpumask
//! @maskp: the struct cpumask *
//!
//! You should only assume nr_cpu_ids bits of this mask are valid.  This is
//! a macro so it's const-correct.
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
//! This is the default CPU features testing macro to use in code.
//!
//! It is for detection of features which need kernel infrastructure to be
//! used.  It may *not* directly test the CPU itself.  Use the cpu_has() family
//! if you want true runtime testing of CPU features, like in hypervisor code
//! where you are supporting a possible guest feature where host support for it
//! is not relevant.
//! rescheduling necessary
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
//! These constants are defined in the MSan LLVM instrumentation pass.
//! get_task_state():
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
//! Helper macro to avoid gfp flags if they are the default one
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
//! ***DANGEROUS*** don't add guard page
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
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
// "sse"
// "pdpe1gb" GB pages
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
// __put_unaligned_t - write an unaligned value to memory.
// @type:	the type of the value to store.
// @val:	the value to store.
// @ptr:	the pointer to store to.
//
// Use memcpy to affect an unaligned type sized store avoiding undefined
// behavior from approaches like type punning that require -fno-strict-aliasing
// in order to be correct. The void* cast silences ubsan warnings.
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
// Try again
// Out of memory
// Device or resource busy
// Invalid argument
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
// Operation is not supported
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
// N 32-bit words worth of info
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
// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
// reset direct map and flush TLB on unmap, can't be freed in atomic context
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
const ALIGN_BITS: i32 = 4i32;

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! DEC_IS_DYNALLOC {
    ($mode:expr) => {
        ($mode) == XZ_DYNALLOC
    };
}

macro_rules! DEC_IS_MULTI {
    ($mode:expr) => {
        ($mode) != XZ_SINGLE
    };
}

macro_rules! DEC_IS_PREALLOC {
    ($mode:expr) => {
        ($mode) == XZ_PREALLOC
    };
}

macro_rules! DEC_IS_SINGLE {
    ($mode:expr) => {
        ($mode) == XZ_SINGLE
    };
}

const DICT_FLUSH_SUPPORTS_SKIPPING: i32 = 0i32;

const DIST_MODEL_END: i32 = 14i32;

const DIST_MODEL_START: i32 = 4i32;

const DIST_SLOTS: i32 = 1i32 << 6i32;

const DIST_STATES: i32 = 4i32;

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

const LEN_HIGH_SYMBOLS: i32 = 1i32 << 8i32;

const LEN_LOW_SYMBOLS: i32 = 1i32 << 3i32;

const LEN_MID_SYMBOLS: i32 = 1i32 << 3i32;

const LIT_STATES: i32 = 7i32;

const LZMA_IN_REQUIRED: i32 = 21i32;

const MATCH_LEN_MIN: i32 = 2i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

/// Total number of all probability variables
macro_rules! PROBS_TOTAL {
    () => {
        1846i32.wrapping_add((1i32 << 4i32).wrapping_mul(0x300))
    };
}

const RC_BIT_MODEL_TOTAL_BITS: i32 = 11i32;

const RC_BIT_MODEL_TOTAL: i32 = 1i32 << 11i32;

const RC_INIT_BYTES: i32 = 5i32;

const RC_MOVE_BITS: i32 = 5i32;

const RC_SHIFT_BITS: i32 = 8i32;

const RC_TOP_VALUE: i32 = 1i32 << 24i32;

const SIZE_MAX: u64 = !(0i32 as u64);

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

macro_rules! __or {
    () => {
        ___or!()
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

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
    };
}

macro_rules! kmalloc_index {
    ($s:expr) => {
        __kmalloc_index($s, 1i32 != 0i32)
    };
}

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! memzero {
    ($buf:expr, $size:expr) => {
        unsafe { memset(($buf) as *mut (), 0i32, $size) };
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

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memmove(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_208();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn vmalloc_noprof(arg0: u64) -> *mut ();
    fn vfree(arg0: *const ());
    fn __compiletime_assert_212();
    fn __compiletime_assert_215();
    fn __compiletime_assert_218();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xz_buf {
    r#in: *const u8,
    in_pos: u64,
    in_size: u64,
    out: *mut u8,
    out_pos: u64,
    out_size: u64,
}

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
struct codetag {
    flags: u32,
    lineno: u32,
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
            unsafe { __compiletime_assert_208() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "209: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 209b - ., 3; .popsection\n# {0}",
                const 209i32,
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
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_xz_dec_lzma2_c_277 {
    size: u64,
    buf: [u8; 63],
}

const XZ_SINGLE: u32 = 0;

const XZ_PREALLOC: u32 = 1;

const XZ_DYNALLOC: u32 = 2;

const XZ_OK: u32 = 0;

const XZ_STREAM_END: u32 = 1;

const XZ_MEM_ERROR: u32 = 3;

const XZ_MEMLIMIT_ERROR: u32 = 4;

const XZ_OPTIONS_ERROR: u32 = 6;

const XZ_DATA_ERROR: u32 = 7;

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const STATE_LIT_LIT: u32 = 0;

const STATE_SHORTREP_LIT_LIT: u32 = 3;

const STATE_LIT_MATCH: u32 = 7;

const STATE_LIT_LONGREP: u32 = 8;

const STATE_LIT_SHORTREP: u32 = 9;

const STATE_NONLIT_MATCH: u32 = 10;

const STATE_NONLIT_REP: u32 = 11;

const SEQ_CONTROL: u32 = 0;

const SEQ_UNCOMPRESSED_1: u32 = 1;

const SEQ_UNCOMPRESSED_2: u32 = 2;

const SEQ_COMPRESSED_0: u32 = 3;

const SEQ_COMPRESSED_1: u32 = 4;

const SEQ_PROPERTIES: u32 = 5;

const SEQ_LZMA_PREPARE: u32 = 6;

const SEQ_LZMA_RUN: u32 = 7;

const SEQ_COPY: u32 = 8;

#[unsafe(no_mangle)]
extern "C" fn xz_dec_lzma2_run(s: *mut xz_dec_lzma2, b: *mut xz_buf) -> u32 {
    let mut tmp: u32 = 0;
    while (unsafe { (*b).in_pos < (*b).in_size })
        || (unsafe { (*s).lzma2.sequence }) == SEQ_LZMA_RUN {
        match unsafe { (*s).lzma2.sequence } {
            SEQ_CONTROL => {
                let __v0: *const u8 = unsafe { (*b).r#in };
                let __v1: u64 = unsafe { (*b).in_pos };
                unsafe {
                    (*b).in_pos = __v1.wrapping_add(1);
                }
                tmp = unsafe { *__v0.wrapping_offset(__v1 as isize) as u32 };
                // LZMA2 control byte
                //
                // Exact values:
                //   0x00   End marker
                //   0x01   Dictionary reset followed by
                //          an uncompressed chunk
                //   0x02   Uncompressed chunk (no dictionary reset)
                //
                // Highest three bits (tmp & 0xE0):
                //   0xE0   Dictionary reset, new properties and state
                //          reset, followed by LZMA compressed chunk
                //   0xC0   New properties and state reset, followed
                //          by LZMA compressed chunk (no dictionary
                //          reset)
                //   0xA0   State reset using old properties,
                //          followed by LZMA compressed chunk (no
                //          dictionary reset)
                //   0x80   LZMA chunk (no dictionary or state reset)
                //
                // For LZMA compressed chunks, the lowest five bits
                // (tmp & 1F) are the highest bits of the
                // uncompressed size (bits 16-20).
                //
                // A new LZMA2 stream must begin with a dictionary
                // reset. The first LZMA chunk must set new
                // properties and reset the LZMA state.
                //
                // Values that don't match anything described above
                // are invalid and we return XZ_DATA_ERROR.
                if tmp == 0x00 {
                    return XZ_STREAM_END;
                }
                if tmp >= 0xe0 || tmp == 0x01 {
                    unsafe {
                        (*s).lzma2.need_props = true;
                        (*s).lzma2.need_dict_reset = false;
                    }
                    dict_reset(unsafe { core::ptr::addr_of_mut!((*s).dict) }, b);
                } else {
                    if unsafe { (*s).lzma2.need_dict_reset } {
                        return XZ_DATA_ERROR;
                    }
                }
                if tmp >= 0x80 {
                    unsafe {
                        (*s).lzma2.uncompressed = ((tmp & 0x1f) << 16i32) as u64;
                        (*s).lzma2.sequence = SEQ_UNCOMPRESSED_1;
                    }
                    if tmp >= 0xc0 {
                        // When there are new properties,
                        // state reset is done at
                        // SEQ_PROPERTIES.
                        unsafe {
                            (*s).lzma2.need_props = false;
                            (*s).lzma2.next_sequence = SEQ_PROPERTIES;
                        }
                    } else {
                        if unsafe { (*s).lzma2.need_props } {
                            return XZ_DATA_ERROR;
                        } else {
                            unsafe {
                                (*s).lzma2.next_sequence = SEQ_LZMA_PREPARE;
                            }
                            if tmp >= 0xa0 {
                                lzma_reset(s);
                            }
                        }
                    }
                } else {
                    if tmp > 0x02 {
                        return XZ_DATA_ERROR;
                    }
                    unsafe {
                        (*s).lzma2.sequence = SEQ_COMPRESSED_0;
                        (*s).lzma2.next_sequence = SEQ_COPY;
                    }
                }
            }
            SEQ_UNCOMPRESSED_1 => {
                let __v3: *const u8 = unsafe { (*b).r#in };
                let __v4: u64 = unsafe { (*b).in_pos };
                unsafe {
                    (*b).in_pos = __v4.wrapping_add(1);
                    (*s).lzma2.uncompressed = (*s).lzma2.uncompressed
                        .wrapping_add(
                            (*__v3.wrapping_offset(__v4 as isize) as u64) << 8i32,
                        );
                    (*s).lzma2.sequence = SEQ_UNCOMPRESSED_2;
                }
            }
            SEQ_UNCOMPRESSED_2 => {
                let __v5: *const u8 = unsafe { (*b).r#in };
                let __v6: u64 = unsafe { (*b).in_pos };
                unsafe {
                    (*b).in_pos = __v6.wrapping_add(1);
                    (*s).lzma2.uncompressed = (*s).lzma2.uncompressed
                        .wrapping_add(
                            (*__v5.wrapping_offset(__v6 as isize) as u64).wrapping_add(1),
                        );
                    (*s).lzma2.sequence = SEQ_COMPRESSED_0;
                }
            }
            SEQ_COMPRESSED_0 => {
                let __v7: *const u8 = unsafe { (*b).r#in };
                let __v8: u64 = unsafe { (*b).in_pos };
                unsafe {
                    (*b).in_pos = __v8.wrapping_add(1);
                    (*s).lzma2.compressed = (*__v7.wrapping_offset(__v8 as isize) as u64)
                        << 8i32;
                    (*s).lzma2.sequence = SEQ_COMPRESSED_1;
                }
            }
            SEQ_COMPRESSED_1 => {
                let __v9: *const u8 = unsafe { (*b).r#in };
                let __v10: u64 = unsafe { (*b).in_pos };
                unsafe {
                    (*b).in_pos = __v10.wrapping_add(1);
                    (*s).lzma2.compressed = (*s).lzma2.compressed
                        .wrapping_add(
                            (*__v9.wrapping_offset(__v10 as isize) as u64)
                                .wrapping_add(1),
                        );
                    (*s).lzma2.sequence = (*s).lzma2.next_sequence;
                }
            }
            SEQ_PROPERTIES => {
                let __v11: *const u8 = unsafe { (*b).r#in };
                let __v12: u64 = unsafe { (*b).in_pos };
                unsafe {
                    (*b).in_pos = __v12.wrapping_add(1);
                }
                if !lzma_props(s, unsafe { *__v11.wrapping_offset(__v12 as isize) }) {
                    return XZ_DATA_ERROR;
                }
                unsafe {
                    (*s).lzma2.sequence = SEQ_LZMA_PREPARE;
                }
                if (unsafe { (*s).lzma2.compressed }) < (RC_INIT_BYTES as u64) {
                    return XZ_DATA_ERROR;
                }
                if !rc_read_init(unsafe { core::ptr::addr_of_mut!((*s).rc) }, b) {
                    return XZ_OK;
                }
                unsafe {
                    (*s).lzma2.compressed = (*s).lzma2.compressed
                        .wrapping_sub(RC_INIT_BYTES as u64);
                    (*s).lzma2.sequence = SEQ_LZMA_RUN;
                }
                let mut __t1: u64;
                let __UNIQUE_ID_x__216: u64 = unsafe {
                    (*b).out_size.wrapping_sub((*b).out_pos)
                };
                let __UNIQUE_ID_y__217: u64 = unsafe { (*s).lzma2.uncompressed };
                if __types_ok!(__UNIQUE_ID_x__216, __UNIQUE_ID_y__217) == 0 {
                    unsafe { __compiletime_assert_218() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __t1 = if __UNIQUE_ID_x__216 < __UNIQUE_ID_y__217 {
                    __UNIQUE_ID_x__216
                } else {
                    __UNIQUE_ID_y__217
                };
                dict_limit(unsafe { core::ptr::addr_of_mut!((*s).dict) }, __t1);
                // Set dictionary limit to indicate how much we want
                // to be decoded at maximum. Decode new data into the
                // dictionary. Flush the new data from dictionary to
                // b->out. Check if we finished decoding this chunk.
                // In case the dictionary got full but we didn't fill
                // the output buffer yet, we may run this loop
                // multiple times without changing s->lzma2.sequence.
                if !lzma2_lzma(s, b) {
                    return XZ_DATA_ERROR;
                }
                let __t2: u64 = dict_flush(
                    unsafe { core::ptr::addr_of_mut!((*s).dict) },
                    b,
                );
                unsafe {
                    (*s).lzma2.uncompressed = (*s).lzma2.uncompressed.wrapping_sub(__t2);
                }
                if (unsafe { (*s).lzma2.uncompressed }) == 0 {
                    if (unsafe { (*s).lzma2.compressed }) > 0
                        || (unsafe { (*s).lzma.len }) > 0
                        || !rc_is_finished(
                            unsafe { core::ptr::addr_of_mut!((*s).rc) as *const rc_dec },
                        ) {
                        return XZ_DATA_ERROR;
                    }
                    rc_reset(unsafe { core::ptr::addr_of_mut!((*s).rc) });
                    unsafe {
                        (*s).lzma2.sequence = SEQ_CONTROL;
                    }
                } else {
                    if unsafe {
                        (*b).out_pos == (*b).out_size
                            || (*b).in_pos == (*b).in_size
                                && (*s).temp.size < (*s).lzma2.compressed
                    } {
                        return XZ_OK;
                    }
                }
            }
            SEQ_LZMA_PREPARE => {
                if (unsafe { (*s).lzma2.compressed }) < (RC_INIT_BYTES as u64) {
                    return XZ_DATA_ERROR;
                }
                if !rc_read_init(unsafe { core::ptr::addr_of_mut!((*s).rc) }, b) {
                    return XZ_OK;
                }
                unsafe {
                    (*s).lzma2.compressed = (*s).lzma2.compressed
                        .wrapping_sub(RC_INIT_BYTES as u64);
                    (*s).lzma2.sequence = SEQ_LZMA_RUN;
                }
                let mut __t3: u64;
                let __UNIQUE_ID_x__216: u64 = unsafe {
                    (*b).out_size.wrapping_sub((*b).out_pos)
                };
                let __UNIQUE_ID_y__217: u64 = unsafe { (*s).lzma2.uncompressed };
                if __types_ok!(__UNIQUE_ID_x__216, __UNIQUE_ID_y__217) == 0 {
                    unsafe { __compiletime_assert_218() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __t3 = if __UNIQUE_ID_x__216 < __UNIQUE_ID_y__217 {
                    __UNIQUE_ID_x__216
                } else {
                    __UNIQUE_ID_y__217
                };
                dict_limit(unsafe { core::ptr::addr_of_mut!((*s).dict) }, __t3);
                // Set dictionary limit to indicate how much we want
                // to be decoded at maximum. Decode new data into the
                // dictionary. Flush the new data from dictionary to
                // b->out. Check if we finished decoding this chunk.
                // In case the dictionary got full but we didn't fill
                // the output buffer yet, we may run this loop
                // multiple times without changing s->lzma2.sequence.
                if !lzma2_lzma(s, b) {
                    return XZ_DATA_ERROR;
                }
                let __t4: u64 = dict_flush(
                    unsafe { core::ptr::addr_of_mut!((*s).dict) },
                    b,
                );
                unsafe {
                    (*s).lzma2.uncompressed = (*s).lzma2.uncompressed.wrapping_sub(__t4);
                }
                if (unsafe { (*s).lzma2.uncompressed }) == 0 {
                    if (unsafe { (*s).lzma2.compressed }) > 0
                        || (unsafe { (*s).lzma.len }) > 0
                        || !rc_is_finished(
                            unsafe { core::ptr::addr_of_mut!((*s).rc) as *const rc_dec },
                        ) {
                        return XZ_DATA_ERROR;
                    }
                    rc_reset(unsafe { core::ptr::addr_of_mut!((*s).rc) });
                    unsafe {
                        (*s).lzma2.sequence = SEQ_CONTROL;
                    }
                } else {
                    if unsafe {
                        (*b).out_pos == (*b).out_size
                            || (*b).in_pos == (*b).in_size
                                && (*s).temp.size < (*s).lzma2.compressed
                    } {
                        return XZ_OK;
                    }
                }
            }
            SEQ_LZMA_RUN => {
                let mut __v13: u64;
                let __UNIQUE_ID_x__216: u64 = unsafe {
                    (*b).out_size.wrapping_sub((*b).out_pos)
                };
                let __UNIQUE_ID_y__217: u64 = unsafe { (*s).lzma2.uncompressed };
                if __types_ok!(__UNIQUE_ID_x__216, __UNIQUE_ID_y__217) == 0 {
                    unsafe { __compiletime_assert_218() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v13 = if __UNIQUE_ID_x__216 < __UNIQUE_ID_y__217 {
                    __UNIQUE_ID_x__216
                } else {
                    __UNIQUE_ID_y__217
                };
                dict_limit(unsafe { core::ptr::addr_of_mut!((*s).dict) }, __v13);
                // Set dictionary limit to indicate how much we want
                // to be decoded at maximum. Decode new data into the
                // dictionary. Flush the new data from dictionary to
                // b->out. Check if we finished decoding this chunk.
                // In case the dictionary got full but we didn't fill
                // the output buffer yet, we may run this loop
                // multiple times without changing s->lzma2.sequence.
                if !lzma2_lzma(s, b) {
                    return XZ_DATA_ERROR;
                }
                let __v14: u64 = dict_flush(
                    unsafe { core::ptr::addr_of_mut!((*s).dict) },
                    b,
                );
                unsafe {
                    (*s).lzma2.uncompressed = (*s).lzma2.uncompressed
                        .wrapping_sub(__v14);
                }
                if (unsafe { (*s).lzma2.uncompressed }) == 0 {
                    if (unsafe { (*s).lzma2.compressed }) > 0
                        || (unsafe { (*s).lzma.len }) > 0
                        || !rc_is_finished(
                            unsafe { core::ptr::addr_of_mut!((*s).rc) as *const rc_dec },
                        ) {
                        return XZ_DATA_ERROR;
                    }
                    rc_reset(unsafe { core::ptr::addr_of_mut!((*s).rc) });
                    unsafe {
                        (*s).lzma2.sequence = SEQ_CONTROL;
                    }
                } else {
                    if unsafe {
                        (*b).out_pos == (*b).out_size
                            || (*b).in_pos == (*b).in_size
                                && (*s).temp.size < (*s).lzma2.compressed
                    } {
                        return XZ_OK;
                    }
                }
            }
            SEQ_COPY => {
                unsafe {
                    dict_uncompressed(
                        core::ptr::addr_of_mut!((*s).dict),
                        b,
                        core::ptr::addr_of_mut!((*s).lzma2.compressed),
                    )
                };
                if (unsafe { (*s).lzma2.compressed }) > 0 {
                    return XZ_OK;
                }
                unsafe {
                    (*s).lzma2.sequence = SEQ_CONTROL;
                }
            }
            _ => {}
        }
    }
    XZ_OK
}

// Maximum number of position states. A position state is the lowest pb
// number of bits of the current uncompressed offset. In some places there
// are different sets of probabilities for different position states.
// Total number of states
fn lzma_state_literal(state: *mut u32) {
    if (unsafe { *state }) <= STATE_SHORTREP_LIT_LIT {
        unsafe {
            *state = STATE_LIT_LIT;
        }
    } else {
        if (unsafe { *state }) <= STATE_LIT_SHORTREP {
            unsafe {
                *state = (*state).wrapping_sub(3);
            }
        } else {
            unsafe {
                *state = (*state).wrapping_sub(6);
            }
        }
    }
}

fn lzma_state_match(state: *mut u32) {
    unsafe {
        *state = (if *state < (LIT_STATES as u32) {
            STATE_LIT_MATCH as i32
        } else {
            STATE_NONLIT_MATCH as i32
        }) as u32;
    }
}

fn lzma_state_long_rep(state: *mut u32) {
    unsafe {
        *state = (if *state < (LIT_STATES as u32) {
            STATE_LIT_LONGREP as i32
        } else {
            STATE_NONLIT_REP as i32
        }) as u32;
    }
}

fn lzma_state_short_rep(state: *mut u32) {
    unsafe {
        *state = (if *state < (LIT_STATES as u32) {
            STATE_LIT_SHORTREP as i32
        } else {
            STATE_NONLIT_REP as i32
        }) as u32;
    }
}

fn lzma_state_is_literal(state: u32) -> bool {
    state < (LIT_STATES as u32)
}

// Each literal coder is divided in three sections:
//   - 0x001-0x0FF: Without match byte
//   - 0x101-0x1FF: With match byte; match bit is 0
//   - 0x201-0x2FF: With match byte; match bit is 1
//
// Match byte is used when the previous LZMA symbol was something else than
// a literal (that is, it was some kind of match).
// Maximum number of literal coders
fn lzma_get_dist_state(len: u64) -> u64 {
    if len < (DIST_STATES.wrapping_add(MATCH_LEN_MIN) as u64) {
        len.wrapping_sub(MATCH_LEN_MIN as u64)
    } else {
        DIST_STATES.wrapping_sub(1) as u64
    }
}

// LZMA2 decoder
//
// Authors: Lasse Collin <lasse.collin@tukaani.org>
//          Igor Pavlov <https://7-zip.org/>
/// Dictionary (history buffer)
///
/// These are always true:
///    start <= pos <= full <= end
///    pos <= limit <= end
///
/// In multi-call mode, also these are true:
///    end == size
///    size <= size_max
///    allocated <= size
///
/// Most of these variables are size_t to support single-call mode,
/// in which the dictionary variables address the actual output
/// buffer directly.
#[repr(C)]
#[derive(Clone, Copy)]
struct dictionary {
    /// Beginning of the history buffer
    buf: *mut u8,
    /// Old position in buf (before decoding more data)
    start: u64,
    /// Position in buf
    pos: u64,
    /// How full dictionary is. This is used to detect corrupt input that
    /// would read beyond the beginning of the uncompressed stream.
    full: u64,
    /// Write limit; we don't write to buf[limit] or later bytes.
    limit: u64,
    /// End of the dictionary buffer. In multi-call mode, this is
    /// the same as the dictionary size. In single-call mode, this
    /// indicates the size of the output buffer.
    end: u64,
    /// Size of the dictionary as specified in Block Header. This is used
    /// together with "full" to detect corrupt input that would make us
    /// read beyond the beginning of the uncompressed stream.
    size: u32,
    /// Maximum allowed dictionary size in multi-call mode.
    /// This is ignored in single-call mode.
    size_max: u32,
    /// Amount of memory currently allocated for the dictionary.
    /// This is used only with XZ_DYNALLOC. (With XZ_PREALLOC,
    /// size_max is always the same as the allocated size.)
    allocated: u32,
    /// Operation mode
    mode: u32,
}

/// Range decoder
#[repr(C)]
#[derive(Clone, Copy)]
struct rc_dec {
    range: u32,
    code: u32,
    /// Number of initializing bytes remaining to be read
    /// by rc_read_init().
    init_bytes_left: u32,
    /// Buffer from which we read our input. It can be either
    /// temp.buf or the caller-provided input buffer.
    r#in: *const u8,
    in_pos: u64,
    in_limit: u64,
}

/// Probabilities for a length decoder.
#[repr(C)]
#[derive(Clone, Copy)]
struct lzma_len_dec {
    /// Probability of match length being at least 10
    choice: u16,
    /// Probability of match length being at least 18
    choice2: u16,
    /// Probabilities for match lengths 2-9
    low: [[u16; 8]; 16],
    /// Probabilities for match lengths 10-17
    mid: [[u16; 8]; 16],
    /// Probabilities for match lengths 18-273
    high: [u16; 256],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lzma_dec {
    /// Distances of latest four matches
    rep0: u32,
    rep1: u32,
    rep2: u32,
    rep3: u32,
    /// Length of a match. This is updated so that dict_repeat can
    /// be called again to finish repeating the whole match. This is
    /// size_t because a pointer to this is passed to dict_repeat,
    /// and there it's nicer to have size_t instead of uint32_t.
    len: u64,
    /// Types of the most recently seen LZMA symbols
    state: u32,
    /// LZMA properties or related bit masks (number of literal
    /// context bits, a mask derived from the number of literal
    /// position bits, and a mask derived from the number
    /// position bits)
    lc: u32,
    /// (1 << lp) - 1
    literal_pos_mask: u32,
    /// (1 << pb) - 1
    pos_mask: u32,
    /// If 1, it's a match. Otherwise it's a single 8-bit literal.
    is_match: [[u16; 16]; 12],
    /// If 1, it's a repeated match. The distance is one of rep0 .. rep3.
    is_rep: [u16; 12],
    /// If 0, distance of a repeated match is rep0.
    /// Otherwise check is_rep1.
    is_rep0: [u16; 12],
    /// If 0, distance of a repeated match is rep1.
    /// Otherwise check is_rep2.
    is_rep1: [u16; 12],
    /// If 0, distance of a repeated match is rep2. Otherwise it is rep3.
    is_rep2: [u16; 12],
    /// If 1, the repeated match has length of one byte. Otherwise
    /// the length is decoded from rep_len_decoder.
    is_rep0_long: [[u16; 16]; 12],
    /// Probability tree for the highest two bits of the match
    /// distance. There is a separate probability tree for match
    /// lengths of 2 (i.e. MATCH_LEN_MIN), 3, 4, and [5, 273].
    dist_slot: [[u16; 64]; 4],
    /// Probility trees for additional bits for match distance
    /// when the distance is in the range [4, 127].
    dist_special: [u16; 114],
    /// Probability tree for the lowest four bits of a match
    /// distance that is equal to or greater than 128.
    dist_align: [u16; 16],
    /// Length of a normal match
    match_len_dec: lzma_len_dec,
    /// Length of a repeated match
    rep_len_dec: lzma_len_dec,
    /// Probabilities of literals
    literal: [[u16; 768]; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct lzma2_dec {
    /// Position in xz_dec_lzma2_run().
    sequence: u32,
    /// Next position after decoding the compressed size of the chunk.
    next_sequence: u32,
    /// Uncompressed size of LZMA chunk (2 MiB at maximum)
    uncompressed: u64,
    /// Compressed size of LZMA chunk or compressed/uncompressed
    /// size of uncompressed chunk (64 KiB at maximum)
    compressed: u64,
    /// True if dictionary reset is needed. This is false before
    /// the first chunk (LZMA or uncompressed).
    need_dict_reset: bool,
    /// True if new LZMA properties are needed. This is false
    /// before the first LZMA chunk.
    need_props: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xz_dec_lzma2 {
    /// The order below is important on x86 to reduce code size and
    /// it shouldn't hurt on other platforms. Everything up to and
    /// including lzma.pos_mask are in the first 128 bytes on x86-32,
    /// which allows using smaller instructions to access those
    /// variables. On x86-64, fewer variables fit into the first 128
    /// bytes, but this is still the best order without sacrificing
    /// the readability by splitting the structures.
    rc: rc_dec,
    dict: dictionary,
    lzma2: lzma2_dec,
    lzma: lzma_dec,
    /// Temporary buffer which holds a small number of input bytes between
    /// decoder calls. See lzma2_lzma() for details.
    temp: __SlateRecord_xz_dec_lzma2_c_277,
}

// Dictionary *
/// Reset the dictionary state. When in single-call mode, set up the beginning
/// of the dictionary to point to the actual output buffer.
fn dict_reset(dict: *mut dictionary, b: *mut xz_buf) {
    if unsafe { DEC_IS_SINGLE!((*dict).mode) } {
        unsafe {
            (*dict).buf = (*b).out.wrapping_offset((*b).out_pos as isize);
            (*dict).end = (*b).out_size.wrapping_sub((*b).out_pos);
        }
    }
    unsafe {
        (*dict).start = 0;
        (*dict).pos = 0;
        (*dict).limit = 0;
        (*dict).full = 0;
    }
}

/// Set dictionary write limit
fn dict_limit(dict: *mut dictionary, out_max: u64) {
    if (unsafe { (*dict).end.wrapping_sub((*dict).pos) }) <= out_max {
        unsafe {
            (*dict).limit = (*dict).end;
        }
    } else {
        unsafe {
            (*dict).limit = (*dict).pos.wrapping_add(out_max);
        }
    }
}

/// Return true if at least one byte can be written into the dictionary.
fn dict_has_space(dict: *const dictionary) -> bool {
    unsafe { (*dict).pos < (*dict).limit }
}

/// Get a byte from the dictionary at the given distance. The distance is
/// assumed to valid, or as a special case, zero when the dictionary is
/// still empty. This special case is needed for single-call decoding to
/// avoid writing a '\0' to the end of the destination buffer.
fn dict_get(dict: *const dictionary, dist: u64) -> u32 {
    let mut offset: u64 = unsafe { (*dict).pos.wrapping_sub(dist).wrapping_sub(1) };
    if dist >= unsafe { (*dict).pos } {
        offset = offset.wrapping_add(unsafe { (*dict).end });
    }
    (if (unsafe { (*dict).full }) > 0 {
        unsafe { *(*dict).buf.wrapping_offset(offset as isize) as i32 }
    } else {
        0i32
    }) as u32
}

/// Put one byte into the dictionary. It is assumed that there is space for it.
fn dict_put(dict: *mut dictionary, byte: u8) {
    let __v0: *mut u8 = unsafe { (*dict).buf };
    let __v1: u64 = unsafe { (*dict).pos };
    unsafe {
        (*dict).pos = __v1.wrapping_add(1);
        *__v0.wrapping_offset(__v1 as isize) = byte;
    }
    if unsafe { (*dict).full < (*dict).pos } {
        unsafe {
            (*dict).full = (*dict).pos;
        }
    }
}

// Repeat given number of bytes from the given distance. If the distance is
// invalid, false is returned. On success, true is returned and *len is
// updated to indicate how many bytes were left to be repeated.
fn dict_repeat(dict: *mut dictionary, len: *mut u64, dist: u64) -> bool {
    let mut back: u64 = 0;
    let mut left: u64 = 0;
    if dist >= unsafe { (*dict).full } || dist >= unsafe { (*dict).size as u64 } {
        return false;
    }
    let mut __v0: u64;
    let __UNIQUE_ID_x__210: u64 = unsafe { (*dict).limit.wrapping_sub((*dict).pos) };
    let __UNIQUE_ID_y__211: u64 = unsafe { *len };
    if __types_ok!(__UNIQUE_ID_x__210, __UNIQUE_ID_y__211) == 0 {
        unsafe { __compiletime_assert_212() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__210 < __UNIQUE_ID_y__211 {
        __UNIQUE_ID_x__210
    } else {
        __UNIQUE_ID_y__211
    };
    left = __v0;
    unsafe {
        *len = (*len).wrapping_sub(left);
    }
    back = unsafe { (*dict).pos.wrapping_sub(dist).wrapping_sub(1) };
    if dist >= unsafe { (*dict).pos } {
        back = back.wrapping_add(unsafe { (*dict).end });
    }
    loop {
        let __v1: u64 = back;
        back = __v1.wrapping_add(1);
        let __v2: u8 = unsafe { *(*dict).buf.wrapping_offset(__v1 as isize) };
        let __v3: *mut u8 = unsafe { (*dict).buf };
        let __v4: u64 = unsafe { (*dict).pos };
        unsafe {
            (*dict).pos = __v4.wrapping_add(1);
            *__v3.wrapping_offset(__v4 as isize) = __v2;
        }
        if back == unsafe { (*dict).end } {
            back = 0;
        }
        let __v6: u64 = left.wrapping_sub(1);
        left = __v6;
        if __v6 <= 0 {
            break;
        }
    }
    if unsafe { (*dict).full < (*dict).pos } {
        unsafe {
            (*dict).full = (*dict).pos;
        }
    }
    true
}

// Copy uncompressed data as is from input to dictionary and output buffers.
fn dict_uncompressed(dict: *mut dictionary, b: *mut xz_buf, left: *mut u64) {
    let mut copy_size: u64 = 0;
    while (unsafe { *left }) > 0 && unsafe { (*b).in_pos < (*b).in_size }
        && unsafe { (*b).out_pos < (*b).out_size } {
        let mut __v0: u64;
        let __UNIQUE_ID_x__213: u64 = unsafe { (*b).in_size.wrapping_sub((*b).in_pos) };
        let __UNIQUE_ID_y__214: u64 = unsafe {
            (*b).out_size.wrapping_sub((*b).out_pos)
        };
        if __types_ok!(__UNIQUE_ID_x__213, __UNIQUE_ID_y__214) == 0 {
            unsafe { __compiletime_assert_215() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = if __UNIQUE_ID_x__213 < __UNIQUE_ID_y__214 {
            __UNIQUE_ID_x__213
        } else {
            __UNIQUE_ID_y__214
        };
        copy_size = __v0;
        if copy_size > unsafe { (*dict).end.wrapping_sub((*dict).pos) } {
            copy_size = unsafe { (*dict).end.wrapping_sub((*dict).pos) };
        }
        if copy_size > unsafe { *left } {
            copy_size = unsafe { *left };
        }
        unsafe {
            *left = (*left).wrapping_sub(copy_size);
        }
        // If doing in-place decompression in single-call mode and the
        // uncompressed size of the file is larger than the caller
        // thought (i.e. it is invalid input!), the buffers below may
        // overlap and cause undefined behavior with memcpy().
        // With valid inputs memcpy() would be fine here.
        unsafe {
            memmove(
                (*dict).buf.wrapping_offset((*dict).pos as isize) as *mut (),
                (*b).r#in.wrapping_offset((*b).in_pos as isize) as *const (),
                copy_size,
            )
        };
        unsafe {
            (*dict).pos = (*dict).pos.wrapping_add(copy_size);
        }
        if unsafe { (*dict).full < (*dict).pos } {
            unsafe {
                (*dict).full = (*dict).pos;
            }
        }
        if unsafe { DEC_IS_MULTI!((*dict).mode) } {
            if unsafe { (*dict).pos == (*dict).end } {
                unsafe {
                    (*dict).pos = 0;
                }
            }
            // Like above but for multi-call mode: use memmove()
            // to avoid undefined behavior with invalid input.
            unsafe {
                memmove(
                    (*b).out.wrapping_offset((*b).out_pos as isize) as *mut (),
                    (*b).r#in.wrapping_offset((*b).in_pos as isize) as *const (),
                    copy_size,
                )
            };
        }
        unsafe {
            (*dict).start = (*dict).pos;
            (*b).out_pos = (*b).out_pos.wrapping_add(copy_size);
            (*b).in_pos = (*b).in_pos.wrapping_add(copy_size);
        }
    }
}

/// Flush pending data from dictionary to b->out. It is assumed that there is
/// enough space in b->out. This is guaranteed because caller uses dict_limit()
/// before decoding data into the dictionary.
fn dict_flush(dict: *mut dictionary, b: *mut xz_buf) -> u64 {
    let copy_size: u64 = unsafe { (*dict).pos.wrapping_sub((*dict).start) };
    if unsafe { DEC_IS_MULTI!((*dict).mode) } {
        if unsafe { (*dict).pos == (*dict).end } {
            unsafe {
                (*dict).pos = 0;
            }
        }
        // These buffers cannot overlap even if doing in-place
        // decompression because in multi-call mode dict->buf
        // has been allocated by us in this file; it's not
        // provided by the caller like in single-call mode.
        //
        // With MicroLZMA, b->out can be NULL to skip bytes that
        // the caller doesn't need. This cannot be done with XZ
        // because it would break BCJ filters.
        if DICT_FLUSH_SUPPORTS_SKIPPING == 0
            || !::slate_support::opaque_is_null(unsafe { (*b).out }) {
            unsafe {
                memcpy(
                    (*b).out.wrapping_offset((*b).out_pos as isize) as *mut (),
                    (*dict).buf.wrapping_offset((*dict).start as isize) as *const (),
                    copy_size,
                )
            };
        }
    }
    unsafe {
        (*dict).start = (*dict).pos;
        (*b).out_pos = (*b).out_pos.wrapping_add(copy_size);
    }
    copy_size
}

// Range decoder *
/// Reset the range decoder.
fn rc_reset(rc: *mut rc_dec) {
    unsafe {
        (*rc).range = -1i32 as u32;
        (*rc).code = 0;
        (*rc).init_bytes_left = RC_INIT_BYTES as u32;
    }
}

/// Read the first five initial bytes into rc->code if they haven't been
/// read already. (Yes, the first byte gets completely ignored.)
fn rc_read_init(rc: *mut rc_dec, b: *mut xz_buf) -> bool {
    while (unsafe { (*rc).init_bytes_left }) > 0 {
        if unsafe { (*b).in_pos == (*b).in_size } {
            return false;
        }
        let __v0: u32 = (unsafe { (*rc).code }) << 8i32;
        let __v1: *const u8 = unsafe { (*b).r#in };
        let __v2: u64 = unsafe { (*b).in_pos };
        unsafe {
            (*b).in_pos = __v2.wrapping_add(1);
            (*rc).code = __v0.wrapping_add(*__v1.wrapping_offset(__v2 as isize) as u32);
            (*rc).init_bytes_left = (*rc).init_bytes_left.wrapping_sub(1);
        }
    }
    true
}

/// Return true if there may not be enough input for the next decoding loop.
fn rc_limit_exceeded(rc: *const rc_dec) -> bool {
    unsafe { (*rc).in_pos > (*rc).in_limit }
}

/// Return true if it is possible (from point of view of range decoder) that
/// we have reached the end of the LZMA chunk.
fn rc_is_finished(rc: *const rc_dec) -> bool {
    (unsafe { (*rc).code }) == 0
}

/// Read the next input byte if needed.
#[inline(always)]
fn rc_normalize(rc: *mut rc_dec) {
    if (unsafe { (*rc).range }) < (RC_TOP_VALUE as u32) {
        unsafe {
            (*rc).range <<= RC_SHIFT_BITS;
        }
        let __v0: u32 = (unsafe { (*rc).code }) << RC_SHIFT_BITS;
        let __v1: *const u8 = unsafe { (*rc).r#in };
        let __v2: u64 = unsafe { (*rc).in_pos };
        unsafe {
            (*rc).in_pos = __v2.wrapping_add(1);
            (*rc).code = __v0.wrapping_add(*__v1.wrapping_offset(__v2 as isize) as u32);
        }
    }
}

/// Decode one bit. In some versions, this function has been split in three
/// functions so that the compiler is supposed to be able to more easily avoid
/// an extra branch. In this particular version of the LZMA decoder, this
/// doesn't seem to be a good idea (tested with GCC 3.3.6, 3.4.6, and 4.3.3
/// on x86). Using a non-split version results in nicer looking code too.
///
/// NOTE: This must return an int. Do not make it return a bool or the speed
/// of the code generated by GCC 3.x decreases 10-15 %. (GCC 4.3 doesn't care,
/// and it generates 10-20 % faster code than GCC 3.x from this file anyway.)
#[inline(always)]
fn rc_bit(rc: *mut rc_dec, prob: *mut u16) -> i32 {
    let mut bound: u32 = 0;
    let mut bit: i32 = 0;
    rc_normalize(rc);
    bound = ((unsafe { (*rc).range }) >> RC_BIT_MODEL_TOTAL_BITS)
        .wrapping_mul(unsafe { *prob as u32 });
    if (unsafe { (*rc).code }) < bound {
        unsafe {
            (*rc).range = bound;
            *prob = (*prob as i32)
                .wrapping_add(
                    RC_BIT_MODEL_TOTAL.wrapping_sub(*prob as i32) >> RC_MOVE_BITS,
                ) as u16;
        }
        bit = 0;
    } else {
        unsafe {
            (*rc).range = (*rc).range.wrapping_sub(bound);
            (*rc).code = (*rc).code.wrapping_sub(bound);
            *prob = (*prob as i32).wrapping_sub((*prob as i32) >> RC_MOVE_BITS) as u16;
        }
        bit = 1;
    }
    bit
}

/// Decode a bittree starting from the most significant bit.
#[inline(always)]
fn rc_bittree(rc: *mut rc_dec, probs: *mut u16, limit: u32) -> u32 {
    let mut symbol: u32 = 1;
    loop {
        if rc_bit(rc, probs.wrapping_offset(symbol as isize)) != 0 {
            symbol = (symbol << 1i32).wrapping_add(1);
        } else {
            symbol <<= 1i32;
        }
        if symbol >= limit {
            break;
        }
    }
    symbol
}

/// Decode a bittree starting from the least significant bit.
#[inline(always)]
fn rc_bittree_reverse(rc: *mut rc_dec, probs: *mut u16, dest: *mut u32, limit: u32) {
    let mut symbol: u32 = 1;
    let mut i: u32 = 0;
    loop {
        if rc_bit(rc, probs.wrapping_offset(symbol as isize)) != 0 {
            symbol = (symbol << 1i32).wrapping_add(1);
            unsafe {
                *dest = (*dest).wrapping_add((1i32 << i) as u32);
            }
        } else {
            symbol <<= 1i32;
        }
        let __v1: u32 = i.wrapping_add(1);
        i = __v1;
        if __v1 >= limit {
            break;
        }
    }
}

/// Decode direct bits (fixed fifty-fifty probability)
fn rc_direct(rc: *mut rc_dec, dest: *mut u32, mut limit: u32) {
    let mut mask: u32 = 0;
    loop {
        rc_normalize(rc);
        unsafe {
            (*rc).range >>= 1i32;
            (*rc).code = (*rc).code.wrapping_sub((*rc).range);
        }
        mask = (0i32 as u32).wrapping_sub((unsafe { (*rc).code }) >> 31i32);
        unsafe {
            (*rc).code = (*rc).code.wrapping_add((*rc).range & mask);
            *dest = (*dest << 1i32).wrapping_add(mask.wrapping_add(1));
        }
        let __v1: u32 = limit.wrapping_sub(1);
        limit = __v1;
        if __v1 <= 0 {
            break;
        }
    }
}

// LZMA *
/// Get pointer to literal coder probability array.
fn lzma_literal_probs(s: *mut xz_dec_lzma2) -> *mut u16 {
    let prev_byte: u32 = dict_get(
        unsafe { core::ptr::addr_of_mut!((*s).dict) as *const dictionary },
        0u64,
    );
    let low: u32 = prev_byte >> 8u32.wrapping_sub(unsafe { (*s).lzma.lc });
    let high: u32 = unsafe {
        (((*s).dict.pos & ((*s).lzma.literal_pos_mask as u64)) << (*s).lzma.lc) as u32
    };
    unsafe {
        (*(*s).lzma.literal
                .as_mut_ptr()
                .wrapping_offset(low.wrapping_add(high) as isize))
            .as_mut_ptr()
    }
}

/// Decode a literal (one 8-bit byte)
fn lzma_literal(s: *mut xz_dec_lzma2) {
    let mut probs: *mut u16 = core::ptr::null_mut();
    let mut symbol: u32 = 0;
    let mut match_byte: u32 = 0;
    let mut match_bit: u32 = 0;
    let mut offset: u32 = 0;
    let mut i: u32 = 0;
    probs = lzma_literal_probs(s);
    if lzma_state_is_literal(unsafe { (*s).lzma.state }) {
        symbol = rc_bittree(
            unsafe { core::ptr::addr_of_mut!((*s).rc) },
            probs,
            0x100u32,
        );
    } else {
        symbol = 1;
        match_byte = (unsafe {
            dict_get(
                core::ptr::addr_of_mut!((*s).dict) as *const dictionary,
                (*s).lzma.rep0 as u64,
            )
        }) << 1i32;
        offset = 0x100;
        loop {
            match_bit = match_byte & offset;
            match_byte <<= 1i32;
            i = offset.wrapping_add(match_bit).wrapping_add(symbol);
            if rc_bit(
                unsafe { core::ptr::addr_of_mut!((*s).rc) },
                probs.wrapping_offset(i as isize),
            ) != 0 {
                symbol = (symbol << 1i32).wrapping_add(1);
                offset &= match_bit;
            } else {
                symbol <<= 1i32;
                offset &= !match_bit;
            }
            if symbol >= 0x100 {
                break;
            }
        }
    }
    dict_put(unsafe { core::ptr::addr_of_mut!((*s).dict) }, symbol as u8);
    lzma_state_literal(unsafe { core::ptr::addr_of_mut!((*s).lzma.state) });
}

/// Decode the length of the match into s->lzma.len.
fn lzma_len(s: *mut xz_dec_lzma2, l: *mut lzma_len_dec, pos_state: u32) {
    let mut probs: *mut u16 = core::ptr::null_mut();
    let mut limit: u32 = 0;
    if (unsafe {
        rc_bit(core::ptr::addr_of_mut!((*s).rc), core::ptr::addr_of_mut!((*l).choice))
    }) == 0 {
        probs = unsafe {
            (*(*l).low.as_mut_ptr().wrapping_offset(pos_state as isize)).as_mut_ptr()
        };
        limit = LEN_LOW_SYMBOLS as u32;
        unsafe {
            (*s).lzma.len = MATCH_LEN_MIN as u64;
        }
    } else {
        if (unsafe {
            rc_bit(
                core::ptr::addr_of_mut!((*s).rc),
                core::ptr::addr_of_mut!((*l).choice2),
            )
        }) == 0 {
            probs = unsafe {
                (*(*l).mid.as_mut_ptr().wrapping_offset(pos_state as isize)).as_mut_ptr()
            };
            limit = LEN_MID_SYMBOLS as u32;
            unsafe {
                (*s).lzma.len = MATCH_LEN_MIN.wrapping_add(LEN_LOW_SYMBOLS) as u64;
            }
        } else {
            probs = unsafe { (*l).high.as_mut_ptr() };
            limit = LEN_HIGH_SYMBOLS as u32;
            unsafe {
                (*s).lzma.len = MATCH_LEN_MIN
                    .wrapping_add(LEN_LOW_SYMBOLS)
                    .wrapping_add(LEN_MID_SYMBOLS) as u64;
            }
        }
    }
    let __v0: u32 = rc_bittree(unsafe { core::ptr::addr_of_mut!((*s).rc) }, probs, limit)
        .wrapping_sub(limit);
    unsafe {
        (*s).lzma.len = (*s).lzma.len.wrapping_add(__v0 as u64);
    }
}

/// Decode a match. The distance will be stored in s->lzma.rep0.
fn lzma_match(s: *mut xz_dec_lzma2, pos_state: u32) {
    let mut probs: *mut u16 = core::ptr::null_mut();
    let mut dist_slot: u32 = 0;
    let mut limit: u32 = 0;
    lzma_state_match(unsafe { core::ptr::addr_of_mut!((*s).lzma.state) });
    unsafe {
        (*s).lzma.rep3 = (*s).lzma.rep2;
        (*s).lzma.rep2 = (*s).lzma.rep1;
        (*s).lzma.rep1 = (*s).lzma.rep0;
    }
    lzma_len(s, unsafe { core::ptr::addr_of_mut!((*s).lzma.match_len_dec) }, pos_state);
    probs = unsafe {
        (*(*s).lzma.dist_slot
                .as_mut_ptr()
                .wrapping_offset(lzma_get_dist_state((*s).lzma.len) as isize))
            .as_mut_ptr()
    };
    dist_slot = rc_bittree(
            unsafe { core::ptr::addr_of_mut!((*s).rc) },
            probs,
            DIST_SLOTS as u32,
        )
        .wrapping_sub(DIST_SLOTS as u32);
    if dist_slot < (DIST_MODEL_START as u32) {
        unsafe {
            (*s).lzma.rep0 = dist_slot;
        }
    } else {
        limit = (dist_slot >> 1i32).wrapping_sub(1);
        unsafe {
            (*s).lzma.rep0 = 2u32.wrapping_add(dist_slot & 1);
        }
        if dist_slot < (DIST_MODEL_END as u32) {
            unsafe {
                (*s).lzma.rep0 <<= limit;
            }
            probs = unsafe {
                (*s).lzma.dist_special
                    .as_mut_ptr()
                    .wrapping_offset((*s).lzma.rep0 as isize)
                    .wrapping_offset(-(dist_slot as isize))
                    .wrapping_offset(-(1 as isize))
            };
            unsafe {
                rc_bittree_reverse(
                    core::ptr::addr_of_mut!((*s).rc),
                    probs,
                    core::ptr::addr_of_mut!((*s).lzma.rep0),
                    limit,
                )
            };
        } else {
            unsafe {
                rc_direct(
                    core::ptr::addr_of_mut!((*s).rc),
                    core::ptr::addr_of_mut!((*s).lzma.rep0),
                    limit.wrapping_sub(ALIGN_BITS as u32),
                )
            };
            unsafe {
                (*s).lzma.rep0 <<= ALIGN_BITS;
            }
            unsafe {
                rc_bittree_reverse(
                    core::ptr::addr_of_mut!((*s).rc),
                    (*s).lzma.dist_align.as_mut_ptr(),
                    core::ptr::addr_of_mut!((*s).lzma.rep0),
                    ALIGN_BITS as u32,
                )
            };
        }
    }
}

/// Decode a repeated match. The distance is one of the four most recently
/// seen matches. The distance will be stored in s->lzma.rep0.
fn lzma_rep_match(s: *mut xz_dec_lzma2, pos_state: u32) {
    let mut tmp: u32 = 0;
    if (unsafe {
        rc_bit(
            core::ptr::addr_of_mut!((*s).rc),
            (*s).lzma.is_rep0.as_mut_ptr().wrapping_offset((*s).lzma.state as isize),
        )
    }) == 0 {
        if (unsafe {
            rc_bit(
                core::ptr::addr_of_mut!((*s).rc),
                (*(*s).lzma.is_rep0_long
                        .as_mut_ptr()
                        .wrapping_offset((*s).lzma.state as isize))
                    .as_mut_ptr()
                    .wrapping_offset(pos_state as isize),
            )
        }) == 0 {
            lzma_state_short_rep(unsafe { core::ptr::addr_of_mut!((*s).lzma.state) });
            unsafe {
                (*s).lzma.len = 1;
            }
            return;
        }
    } else {
        if (unsafe {
            rc_bit(
                core::ptr::addr_of_mut!((*s).rc),
                (*s).lzma.is_rep1.as_mut_ptr().wrapping_offset((*s).lzma.state as isize),
            )
        }) == 0 {
            tmp = unsafe { (*s).lzma.rep1 };
        } else {
            if (unsafe {
                rc_bit(
                    core::ptr::addr_of_mut!((*s).rc),
                    (*s).lzma.is_rep2
                        .as_mut_ptr()
                        .wrapping_offset((*s).lzma.state as isize),
                )
            }) == 0 {
                tmp = unsafe { (*s).lzma.rep2 };
            } else {
                tmp = unsafe { (*s).lzma.rep3 };
                unsafe {
                    (*s).lzma.rep3 = (*s).lzma.rep2;
                }
            }
            unsafe {
                (*s).lzma.rep2 = (*s).lzma.rep1;
            }
        }
        unsafe {
            (*s).lzma.rep1 = (*s).lzma.rep0;
            (*s).lzma.rep0 = tmp;
        }
    }
    lzma_state_long_rep(unsafe { core::ptr::addr_of_mut!((*s).lzma.state) });
    lzma_len(s, unsafe { core::ptr::addr_of_mut!((*s).lzma.rep_len_dec) }, pos_state);
}

/// LZMA decoder core
fn lzma_main(s: *mut xz_dec_lzma2) -> bool {
    let mut pos_state: u32 = 0;
    // If the dictionary write limit was reached during the previous call,
    // try to finish the possibly pending repeat in the dictionary.
    if dict_has_space(unsafe { core::ptr::addr_of_mut!((*s).dict) as *const dictionary })
        && (unsafe { (*s).lzma.len }) > 0 {
        unsafe {
            dict_repeat(
                core::ptr::addr_of_mut!((*s).dict),
                core::ptr::addr_of_mut!((*s).lzma.len),
                (*s).lzma.rep0 as u64,
            )
        };
    }
    // Decode more LZMA symbols. One iteration may consume up to
    // LZMA_IN_REQUIRED - 1 bytes.
    while dict_has_space(
        unsafe { core::ptr::addr_of_mut!((*s).dict) as *const dictionary },
    )
        && !rc_limit_exceeded(
            unsafe { core::ptr::addr_of_mut!((*s).rc) as *const rc_dec },
        ) {
        pos_state = unsafe { ((*s).dict.pos & ((*s).lzma.pos_mask as u64)) as u32 };
        if (unsafe {
            rc_bit(
                core::ptr::addr_of_mut!((*s).rc),
                (*(*s).lzma.is_match
                        .as_mut_ptr()
                        .wrapping_offset((*s).lzma.state as isize))
                    .as_mut_ptr()
                    .wrapping_offset(pos_state as isize),
            )
        }) == 0 {
            lzma_literal(s);
        } else {
            if (unsafe {
                rc_bit(
                    core::ptr::addr_of_mut!((*s).rc),
                    (*s).lzma.is_rep
                        .as_mut_ptr()
                        .wrapping_offset((*s).lzma.state as isize),
                )
            }) != 0 {
                lzma_rep_match(s, pos_state);
            } else {
                lzma_match(s, pos_state);
            }
            if !unsafe {
                dict_repeat(
                    core::ptr::addr_of_mut!((*s).dict),
                    core::ptr::addr_of_mut!((*s).lzma.len),
                    (*s).lzma.rep0 as u64,
                )
            } {
                return false;
            }
        }
    }
    // Having the range decoder always normalized when we are outside
    // this function makes it easier to correctly handle end of the chunk.
    rc_normalize(unsafe { core::ptr::addr_of_mut!((*s).rc) });
    true
}

/// Reset the LZMA decoder and range decoder state. Dictionary is not reset
/// here, because LZMA state may be reset without resetting the dictionary.
fn lzma_reset(s: *mut xz_dec_lzma2) {
    let mut probs: *mut u16 = core::ptr::null_mut();
    unsafe {
        (*s).lzma.state = STATE_LIT_LIT;
        (*s).lzma.rep0 = 0;
        (*s).lzma.rep1 = 0;
        (*s).lzma.rep2 = 0;
        (*s).lzma.rep3 = 0;
        (*s).lzma.len = 0;
    }
    // All probabilities are initialized to the same value. This hack
    // makes the code smaller by avoiding a separate loop for each
    // probability array.
    //
    // This could be optimized so that only that part of literal
    // probabilities that are actually required. In the common case
    // we would write 12 KiB less.
    probs = unsafe {
        (*(*s).lzma.is_match.as_mut_ptr().wrapping_offset(0 as isize)).as_mut_ptr()
    };
    for i in 0..PROBS_TOTAL!() as u64 {
        unsafe {
            *probs.wrapping_offset(i as isize) = (RC_BIT_MODEL_TOTAL / 2) as u16;
        }
    }
    rc_reset(unsafe { core::ptr::addr_of_mut!((*s).rc) });
}

/// Decode and validate LZMA properties (lc/lp/pb) and calculate the bit masks
/// from the decoded lp and pb values. On success, the LZMA decoder state is
/// reset and true is returned.
fn lzma_props(s: *mut xz_dec_lzma2, mut props: u8) -> bool {
    if (props as i32)
        > 4i32.wrapping_mul(5i32).wrapping_add(4).wrapping_mul(9).wrapping_add(8) {
        return false;
    }
    unsafe {
        (*s).lzma.pos_mask = 0;
    }
    while (props as i32) >= 9i32.wrapping_mul(5i32) {
        props = (props as i32).wrapping_sub(9i32.wrapping_mul(5i32)) as u8;
        unsafe {
            (*s).lzma.pos_mask = (*s).lzma.pos_mask.wrapping_add(1);
        }
    }
    unsafe {
        (*s).lzma.pos_mask = (1i32 << (*s).lzma.pos_mask).wrapping_sub(1) as u32;
        (*s).lzma.literal_pos_mask = 0;
    }
    while (props as i32) >= 9 {
        props = (props as i32).wrapping_sub(9) as u8;
        unsafe {
            (*s).lzma.literal_pos_mask = (*s).lzma.literal_pos_mask.wrapping_add(1);
        }
    }
    unsafe {
        (*s).lzma.lc = props as u32;
    }
    if (unsafe { (*s).lzma.lc.wrapping_add((*s).lzma.literal_pos_mask) }) > 4 {
        return false;
    }
    unsafe {
        (*s).lzma.literal_pos_mask = (1i32 << (*s).lzma.literal_pos_mask).wrapping_sub(1)
            as u32;
    }
    lzma_reset(s);
    true
}

// LZMA2 *
/// The LZMA decoder assumes that if the input limit (s->rc.in_limit) hasn't
/// been exceeded, it is safe to read up to LZMA_IN_REQUIRED bytes. This
/// wrapper function takes care of making the LZMA decoder's assumption safe.
///
/// As long as there is plenty of input left to be decoded in the current LZMA
/// chunk, we decode directly from the caller-supplied input buffer until
/// there's LZMA_IN_REQUIRED bytes left. Those remaining bytes are copied into
/// s->temp.buf, which (hopefully) gets filled on the next call to this
/// function. We decode a few bytes from the temporary buffer so that we can
/// continue decoding from the caller-supplied input buffer again.
fn lzma2_lzma(s: *mut xz_dec_lzma2, b: *mut xz_buf) -> bool {
    let mut in_avail: u64 = 0;
    let mut tmp: u64 = 0;
    in_avail = unsafe { (*b).in_size.wrapping_sub((*b).in_pos) };
    if (unsafe { (*s).temp.size }) > 0 || (unsafe { (*s).lzma2.compressed }) == 0 {
        tmp = (2i32.wrapping_mul(LZMA_IN_REQUIRED) as u64)
            .wrapping_sub(unsafe { (*s).temp.size });
        if tmp > unsafe { (*s).lzma2.compressed.wrapping_sub((*s).temp.size) } {
            tmp = unsafe { (*s).lzma2.compressed.wrapping_sub((*s).temp.size) };
        }
        if tmp > in_avail {
            tmp = in_avail;
        }
        unsafe {
            memcpy(
                (*s).temp.buf.as_mut_ptr().wrapping_offset((*s).temp.size as isize)
                    as *mut (),
                (*b).r#in.wrapping_offset((*b).in_pos as isize) as *const (),
                tmp,
            )
        };
        if unsafe { (*s).temp.size.wrapping_add(tmp) == (*s).lzma2.compressed } {
            unsafe {
                memzero!(
                    (*s).temp.buf
                        .as_mut_ptr()
                        .wrapping_offset((*s).temp.size as isize)
                        .wrapping_offset(tmp as isize),
                    (core::mem::size_of::<[u8; 63]>() as u64)
                        .wrapping_sub((*s).temp.size)
                        .wrapping_sub(tmp)
                );
                (*s).rc.in_limit = (*s).temp.size.wrapping_add(tmp);
            }
        } else {
            if (unsafe { (*s).temp.size.wrapping_add(tmp) })
                < (LZMA_IN_REQUIRED as u64) {
                unsafe {
                    (*s).temp.size = (*s).temp.size.wrapping_add(tmp);
                    (*b).in_pos = (*b).in_pos.wrapping_add(tmp);
                }
                return true;
            } else {
                unsafe {
                    (*s).rc.in_limit = (*s).temp.size
                        .wrapping_add(tmp)
                        .wrapping_sub(LZMA_IN_REQUIRED as u64);
                }
            }
        }
        unsafe {
            (*s).rc.r#in = (*s).temp.buf.as_mut_ptr() as *const u8;
            (*s).rc.in_pos = 0;
        }
        if !lzma_main(s)
            || unsafe { (*s).rc.in_pos > (*s).temp.size.wrapping_add(tmp) } {
            return false;
        }
        unsafe {
            (*s).lzma2.compressed = (*s).lzma2.compressed.wrapping_sub((*s).rc.in_pos);
        }
        if unsafe { (*s).rc.in_pos < (*s).temp.size } {
            unsafe {
                (*s).temp.size = (*s).temp.size.wrapping_sub((*s).rc.in_pos);
            }
            unsafe {
                memmove(
                    (*s).temp.buf.as_mut_ptr() as *mut (),
                    (*s).temp.buf.as_mut_ptr().wrapping_offset((*s).rc.in_pos as isize)
                        as *const (),
                    (*s).temp.size,
                )
            };
            return true;
        }
        unsafe {
            (*b).in_pos = (*b).in_pos
                .wrapping_add((*s).rc.in_pos.wrapping_sub((*s).temp.size));
            (*s).temp.size = 0;
        }
    }
    in_avail = unsafe { (*b).in_size.wrapping_sub((*b).in_pos) };
    if in_avail >= (LZMA_IN_REQUIRED as u64) {
        unsafe {
            (*s).rc.r#in = (*b).r#in;
            (*s).rc.in_pos = (*b).in_pos;
        }
        if in_avail
            >= unsafe { (*s).lzma2.compressed.wrapping_add(LZMA_IN_REQUIRED as u64) } {
            unsafe {
                (*s).rc.in_limit = (*b).in_pos.wrapping_add((*s).lzma2.compressed);
            }
        } else {
            unsafe {
                (*s).rc.in_limit = (*b).in_size.wrapping_sub(LZMA_IN_REQUIRED as u64);
            }
        }
        if !lzma_main(s) {
            return false;
        }
        in_avail = unsafe { (*s).rc.in_pos.wrapping_sub((*b).in_pos) };
        if in_avail > unsafe { (*s).lzma2.compressed } {
            return false;
        }
        unsafe {
            (*s).lzma2.compressed = (*s).lzma2.compressed.wrapping_sub(in_avail);
            (*b).in_pos = (*s).rc.in_pos;
        }
    }
    in_avail = unsafe { (*b).in_size.wrapping_sub((*b).in_pos) };
    if in_avail < (LZMA_IN_REQUIRED as u64) {
        if in_avail > unsafe { (*s).lzma2.compressed } {
            in_avail = unsafe { (*s).lzma2.compressed };
        }
        unsafe {
            memcpy(
                (*s).temp.buf.as_mut_ptr() as *mut (),
                (*b).r#in.wrapping_offset((*b).in_pos as isize) as *const (),
                in_avail,
            )
        };
        unsafe {
            (*s).temp.size = in_avail;
            (*b).in_pos = (*b).in_pos.wrapping_add(in_avail);
        }
    }
    true
}

// Take care of the LZMA2 control layer, and forward the job of actual LZMA
// decoding or copying of uncompressed chunks to other functions.
#[unsafe(no_mangle)]
extern "C" fn xz_dec_lzma2_create(mode: u32, dict_max: u32) -> *mut xz_dec_lzma2 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __v0: *mut xz_dec_lzma2;
    let __obj_size: u64 = size_mul(core::mem::size_of::<xz_dec_lzma2>() as u64, 1u64);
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
    __v0 = __v1 as *mut xz_dec_lzma2;
    let s: *mut xz_dec_lzma2 = __v0;
    if ::slate_support::opaque_is_null(s) {
        return core::ptr::null_mut::<xz_dec_lzma2>();
    }
    unsafe {
        (*s).dict.mode = mode;
        (*s).dict.size_max = dict_max;
    }
    if DEC_IS_PREALLOC!(mode) {
        let mut __v5: *mut ();
        let mut __v6: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe { vmalloc_noprof(dict_max as u64) };
            alloc_tag_restore!();
        } else {
            _res = unsafe { vmalloc_noprof(dict_max as u64) };
        }
        __v6 = _res;
        __v5 = __v6;
        unsafe {
            (*s).dict.buf = __v5 as *mut u8;
        }
        if ::slate_support::opaque_is_null(unsafe { (*s).dict.buf }) {
            unsafe { kfree(s as *const ()) };
            return core::ptr::null_mut::<xz_dec_lzma2>();
        }
    } else {
        if DEC_IS_DYNALLOC!(mode) {
            unsafe {
                (*s).dict.buf = core::ptr::null_mut::<u8>();
                (*s).dict.allocated = 0;
            }
        }
    }
    s
}

#[unsafe(no_mangle)]
extern "C" fn xz_dec_lzma2_reset(s: *mut xz_dec_lzma2, props: u8) -> u32 {
    // This limits dictionary size to 3 GiB to keep parsing simpler.
    if (props as i32) > 39 {
        return XZ_OPTIONS_ERROR;
    }
    unsafe {
        (*s).dict.size = 2i32.wrapping_add((props as i32) & 1) as u32;
        (*s).dict.size <<= ((props as i32) >> 1i32).wrapping_add(11);
    }
    if unsafe { DEC_IS_MULTI!((*s).dict.mode) } {
        if unsafe { (*s).dict.size > (*s).dict.size_max } {
            return XZ_MEMLIMIT_ERROR;
        }
        unsafe {
            (*s).dict.end = (*s).dict.size as u64;
        }
        if unsafe { DEC_IS_DYNALLOC!((*s).dict.mode) } {
            if unsafe { (*s).dict.allocated < (*s).dict.size } {
                unsafe {
                    (*s).dict.allocated = (*s).dict.size;
                }
                unsafe { vfree((*s).dict.buf as *const ()) };
                let mut __v0: *mut ();
                let mut __v1: *mut ();
                let mut _res: *mut () = core::ptr::null_mut();
                if mem_alloc_profiling_enabled() {
                    let mut _old: *mut alloc_tag = core::ptr::null_mut();
                    _old = core::ptr::null_mut::<alloc_tag>();
                    _res = unsafe { vmalloc_noprof((*s).dict.size as u64) };
                    alloc_tag_restore!();
                } else {
                    _res = unsafe { vmalloc_noprof((*s).dict.size as u64) };
                }
                __v1 = _res;
                __v0 = __v1;
                unsafe {
                    (*s).dict.buf = __v0 as *mut u8;
                }
                if ::slate_support::opaque_is_null(unsafe { (*s).dict.buf }) {
                    unsafe {
                        (*s).dict.allocated = 0;
                    }
                    return XZ_MEM_ERROR;
                }
            }
        }
    }
    unsafe {
        (*s).lzma2.sequence = SEQ_CONTROL;
        (*s).lzma2.need_dict_reset = true;
        (*s).temp.size = 0;
    }
    XZ_OK
}

#[unsafe(no_mangle)]
extern "C" fn xz_dec_lzma2_end(s: *mut xz_dec_lzma2) {
    if unsafe { DEC_IS_MULTI!((*s).dict.mode) } {
        unsafe { vfree((*s).dict.buf as *const ()) };
    }
    unsafe { kfree(s as *const ()) };
}

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";
