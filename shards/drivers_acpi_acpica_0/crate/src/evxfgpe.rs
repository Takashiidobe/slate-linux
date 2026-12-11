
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
//! Module Name: evxfgpe - External Interfaces for General Purpose Events (GPEs)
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
//! Value returned by acpi_os_get_thread_id. There is no standard "thread_id"
//! across operating systems or even the various UNIX systems. Since ACPICA
//! only needs the thread ID as a unique thread identifier, we use a u64
//! as the only common data type - it will accommodate any type of pointer or
//! any type of integer. It is up to the host-dependent OSL to cast the
//! native thread ID type to a u64 (in acpi_os_get_thread_id).
//! For values, see Producer/Consumer above
//! The module name is used primarily for error and debug messages.
//! The __FILE__ macro is not very useful for this, because it
//! usually includes the entire pathname to the module making the
//! debug output difficult to read.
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
// Synchronization objects - Mutexes, Semaphores, and spin_locks
//
// These macros are used if the host OS does not support a mutex object.
// Map the OSL Mutex interfaces to binary semaphores.
// Fixed by ACPI spec
// Constants with special meanings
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
macro_rules! ACPI_CAST_PTR {
    ($t:ty, $p:expr) => {
        (($p) as u64) as *mut $t
    };
}

macro_rules! ACPI_CAST_PTR__2 {
    ($p:expr) => {
        (($p) as u64) as *mut ()
    };
}

macro_rules! ACPI_CLEAR_BIT {
    ($target:expr, $bit:expr) => {
        $target = ((($target) as i32) & !(($bit) as i32)) as u8;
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

macro_rules! ACPI_FREE {
    ($a:expr) => {
        acpi_os_free(($a) as *mut ());
    };
}

macro_rules! ACPI_FUNCTION_TRACE__2 {
    () => {
        unsafe {
            acpi_ut_trace(
                990u32,
                c"acpi_remove_gpe_block".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__9 {
    () => {
        unsafe {
            acpi_ut_trace(
                784u32,
                c"acpi_enable_all_runtime_gpes".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__21 {
    () => {
        unsafe {
            acpi_ut_trace(
                753u32,
                c"acpi_disable_all_gpes".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__26 {
    () => {
        unsafe {
            acpi_ut_trace(
                237u32,
                c"acpi_set_gpe".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__63 {
    () => {
        unsafe {
            acpi_ut_trace(
                687u32,
                c"acpi_dispatch_gpe".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__75 {
    () => {
        unsafe {
            acpi_ut_trace(
                394u32,
                c"acpi_setup_gpe_for_wake".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__98 {
    () => {
        unsafe {
            acpi_ut_trace(
                532u32,
                c"acpi_set_gpe_wake_mask".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__121 {
    () => {
        unsafe {
            acpi_ut_trace(
                815u32,
                c"acpi_enable_all_wakeup_gpes".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__137 {
    () => {
        unsafe {
            acpi_ut_trace(
                186u32,
                c"acpi_disable_gpe".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__155 {
    () => {
        unsafe {
            acpi_ut_trace(
                344u32,
                c"acpi_mark_gpe_for_wake".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__186 {
    () => {
        unsafe {
            acpi_ut_trace(
                894u32,
                c"acpi_install_gpe_block".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__191 {
    () => {
        unsafe {
            acpi_ut_trace(
                48u32,
                c"acpi_update_all_gpes".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__207 {
    () => {
        unsafe {
            acpi_ut_trace(
                849u32,
                c"acpi_any_gpe_status_set".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__221 {
    () => {
        unsafe {
            acpi_ut_trace(
                102u32,
                c"acpi_enable_gpe_cond".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__225 {
    () => {
        unsafe {
            acpi_ut_trace(
                716u32,
                c"acpi_finish_gpe".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__243 {
    () => {
        unsafe {
            acpi_ut_trace(
                297u32,
                c"acpi_mask_gpe".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__251 {
    () => {
        unsafe {
            acpi_ut_trace(
                606u32,
                c"acpi_clear_gpe".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__253 {
    () => {
        unsafe {
            acpi_ut_trace(
                1054u32,
                c"acpi_get_gpe_device".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__268 {
    () => {
        unsafe {
            acpi_ut_trace(
                649u32,
                c"acpi_get_gpe_status".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000004u32,
            )
        };
    };
}

const ACPI_GPE_AUTO_ENABLED: u8 = 0x20i32 as u8;

const ACPI_GPE_CAN_WAKE: u8 = 0x10i32 as u8;

const ACPI_GPE_DISABLE: i32 = 1i32;

const ACPI_GPE_DISPATCH_MASK: u8 = 0x07i32 as u8;

const ACPI_GPE_DISPATCH_NONE: u8 = 0x00i32 as u8;

const ACPI_GPE_DISPATCH_NOTIFY: u8 = 0x03i32 as u8;

macro_rules! ACPI_GPE_DISPATCH_TYPE {
    ($flags:expr) => {
        ((($flags) as i32) & ((0x07i32 as u8) as i32)) as u8
    };
}

const ACPI_GPE_ENABLE: i32 = 0i32;

macro_rules! ACPI_GPE_IS_POLLING_NEEDED {
    ($__gpe__:expr) => {
        (unsafe { (*$__gpe__).runtime_count as i32 }) == 1
            && (unsafe { (*$__gpe__).flags as i32 }) & ((0x40i32 as u8) as i32) != 0
            && (unsafe { (*$__gpe__).flags as i32 }) & ((0x08i32 as u8) as i32)
                == ((0x00i32 as u8) as i32)
    };
}

const ACPI_GPE_LEVEL_TRIGGERED: u8 = 0x08i32 as u8;

const ACPI_MTX_EVENTS: i32 = 3i32;

const ACPI_MTX_NAMESPACE: i32 = 1i32;

macro_rules! ACPI_SET_BIT {
    ($target:expr, $bit:expr) => {
        $target = ((($target) as i32) | (($bit) as i32)) as u8;
    };
}

/// Success is always zero, failure is non-zero
macro_rules! ACPI_SUCCESS {
    ($a:expr) => {
        !(($a) != 0)
    };
}

macro_rules! ACPI_TO_POINTER {
    ($i:expr) => {
        ACPI_CAST_PTR__2!(($i) as u64)
    };
}

macro_rules! ACPI_TRACE_EXIT__13 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    897u32,
                    c"acpi_install_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__47 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1077u32,
                    c"acpi_get_gpe_device".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__183 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    52u32,
                    c"acpi_update_all_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__229 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    788u32,
                    c"acpi_enable_all_runtime_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__231 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    667u32,
                    c"acpi_get_gpe_status".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__289 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    418u32,
                    c"acpi_setup_gpe_for_wake".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__296 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    794u32,
                    c"acpi_enable_all_runtime_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__318 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    819u32,
                    c"acpi_enable_all_wakeup_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__345 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    428u32,
                    c"acpi_setup_gpe_for_wake".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__364 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    403u32,
                    c"acpi_setup_gpe_for_wake".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__381 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    583u32,
                    c"acpi_set_gpe_wake_mask".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__478 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1061u32,
                    c"acpi_get_gpe_device".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__482 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    998u32,
                    c"acpi_remove_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__487 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    272u32,
                    c"acpi_set_gpe".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__549 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1018u32,
                    c"acpi_remove_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__569 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    757u32,
                    c"acpi_disable_all_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__631 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    360u32,
                    c"acpi_mark_gpe_for_wake".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__667 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1030u32,
                    c"acpi_remove_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__751 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    313u32,
                    c"acpi_mask_gpe".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__781 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    198u32,
                    c"acpi_disable_gpe".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__795 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    504u32,
                    c"acpi_setup_gpe_for_wake".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__801 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    763u32,
                    c"acpi_disable_all_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__806 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    622u32,
                    c"acpi_clear_gpe".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__839 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    825u32,
                    c"acpi_enable_all_wakeup_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__890 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1057u32,
                    c"acpi_get_gpe_device".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__939 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    137u32,
                    c"acpi_enable_gpe_cond".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__944 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    1073u32,
                    c"acpi_get_gpe_device".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__987 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    732u32,
                    c"acpi_finish_gpe".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__989 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    968u32,
                    c"acpi_install_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__1028 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    74u32,
                    c"acpi_update_all_gpes".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__1066 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    993u32,
                    c"acpi_remove_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__1068 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    902u32,
                    c"acpi_install_gpe_block".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000004u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

const ACPI_TYPE_DEVICE: i32 = 0x06i32;

macro_rules! AE_ALREADY_EXISTS {
    () => {
        EXCEP_ENV!(0x0007i32)
    };
}

/// Programmer exceptions
macro_rules! AE_BAD_PARAMETER {
    () => {
        EXCEP_PGM!(0x0001i32)
    };
}

macro_rules! AE_NOT_EXIST {
    () => {
        EXCEP_ENV!(0x0006i32)
    };
}

macro_rules! AE_NO_HANDLER {
    () => {
        EXCEP_ENV!(0x001ai32)
    };
}

macro_rules! AE_NO_MEMORY {
    () => {
        EXCEP_ENV!(0x0004i32)
    };
}

macro_rules! AE_NULL_OBJECT {
    () => {
        EXCEP_ENV!(0x0009i32)
    };
}

const AE_OK: u32 = 0x0000i32 as u32;

macro_rules! AE_TYPE {
    () => {
        EXCEP_ENV!(0x0008i32)
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

/// Macros to insert the exception code classes
macro_rules! EXCEP_ENV {
    ($code:expr) => {
        (($code) | 0x0000) as u32
    };
}

macro_rules! EXCEP_PGM {
    ($code:expr) => {
        (($code) | 0x1000) as u32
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

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! X86_EFLAGS_IF {
    () => {
        _BITUL!(9i32)
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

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

macro_rules! __or {
    () => {
        ___or!()
    };
}

macro_rules! acpi_ut_create_internal_object__28 {
    ($t:expr) => {
        unsafe {
            acpi_ut_create_internal_object_dbg(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                944u32,
                0x00000004u32,
                ($t) as u32,
            )
        }
    };
}

macro_rules! alloc_tag_restore {
    () => {};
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

macro_rules! return_ACPI_STATUS__21 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__939!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__27 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__569!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__31 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__631!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__32 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__781!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__77 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__482!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__106 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__229!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__129 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__801!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__139 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__795!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__176 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__890!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__188 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__231!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__200 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__989!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__379 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__1066!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__423 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__47!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__570 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__13!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__580 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__345!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__607 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__318!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__622 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__839!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__625 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__944!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__784 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__1068!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__810 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__549!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__850 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__751!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__865 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__296!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__923 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__987!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__937 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__289!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__963 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__1028!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__970 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__487!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__972 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__364!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__981 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__806!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__1007 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__381!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__1012 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__478!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__1020 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__183!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__1101 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__667!(u32, $status);
        }
    };
}

unsafe extern "C" {
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut acpi_current_gpe_count: u32;
    static mut acpi_gbl_gpe_lock: *mut spinlock;
    static mut acpi_gbl_root_node: *mut acpi_namespace_node;
    static mut acpi_gbl_all_gpes_initialized: u8;
    static mut acpi_gbl_gpe_xrupt_list_head: *mut acpi_gpe_xrupt_info;
    fn kfree(arg0: *const ());
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __compiletime_assert_208();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn acpi_os_acquire_lock(arg0: *mut spinlock) -> u64;
    fn acpi_os_release_lock(arg0: *mut spinlock, arg1: u64);
    fn acpi_hw_disable_all_gpes() -> u32;
    fn acpi_hw_enable_all_wakeup_gpes() -> u32;
    fn acpi_error(arg0: *const u8, arg1: u32, arg2: *const u8, ...);
    fn acpi_hw_get_gpe_register_bit(arg0: *mut acpi_gpe_event_info) -> u32;
    fn acpi_hw_low_set_gpe(arg0: *mut acpi_gpe_event_info, arg1: u32) -> u32;
    fn acpi_hw_clear_gpe(arg0: *mut acpi_gpe_event_info) -> u32;
    fn acpi_hw_get_gpe_status(arg0: *mut acpi_gpe_event_info, arg1: *mut u32) -> u32;
    fn acpi_hw_enable_all_runtime_gpes() -> u32;
    fn acpi_hw_check_all_gpes(arg0: *mut (), arg1: u32) -> u8;
    fn acpi_ut_trace(arg0: u32, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn acpi_ut_status_exit(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: u32,
    );
    fn acpi_ut_remove_reference(arg0: *mut acpi_operand_object);
    fn acpi_ut_create_internal_object_dbg(
        arg0: *const u8,
        arg1: u32,
        arg2: u32,
        arg3: u32,
    ) -> *mut acpi_operand_object;
    fn acpi_ut_acquire_mutex(arg0: u32) -> u32;
    fn acpi_ut_release_mutex(arg0: u32) -> u32;
    fn acpi_ev_gpe_detect(arg0: *mut acpi_gpe_xrupt_info) -> u32;
    fn acpi_ev_mask_gpe(arg0: *mut acpi_gpe_event_info, arg1: u8) -> u32;
    fn acpi_ev_add_gpe_reference(arg0: *mut acpi_gpe_event_info, arg1: u8) -> u32;
    fn acpi_ev_remove_gpe_reference(arg0: *mut acpi_gpe_event_info) -> u32;
    fn acpi_ev_get_gpe_event_info(arg0: *mut (), arg1: u32) -> *mut acpi_gpe_event_info;
    fn acpi_ev_finish_gpe(arg0: *mut acpi_gpe_event_info) -> u32;
    fn acpi_ev_detect_gpe(
        arg0: *mut acpi_namespace_node,
        arg1: *mut acpi_gpe_event_info,
        arg2: u32,
    ) -> u32;
    fn acpi_ev_create_gpe_block(
        arg0: *mut acpi_namespace_node,
        arg1: u64,
        arg2: u8,
        arg3: u32,
        arg4: u16,
        arg5: u32,
        arg6: *mut *mut acpi_gpe_block_info,
    ) -> u32;
    fn acpi_ev_initialize_gpe_block(
        arg0: *mut acpi_gpe_xrupt_info,
        arg1: *mut acpi_gpe_block_info,
        arg2: *mut (),
    ) -> u32;
    fn acpi_ev_delete_gpe_block(arg0: *mut acpi_gpe_block_info) -> u32;
    fn acpi_ev_walk_gpe_list(
        arg0: Option<unsafe extern "C" fn(*mut acpi_gpe_xrupt_info, *mut acpi_gpe_block_info, *mut ()) -> u32>,
        arg1: *mut (),
    ) -> u32;
    fn acpi_ev_get_gpe_device(
        arg0: *mut acpi_gpe_xrupt_info,
        arg1: *mut acpi_gpe_block_info,
        arg2: *mut (),
    ) -> u32;
    fn acpi_ns_attach_object(
        arg0: *mut acpi_namespace_node,
        arg1: *mut acpi_operand_object,
        arg2: u32,
    ) -> u32;
    fn acpi_ns_get_attached_object(
        arg0: *mut acpi_namespace_node,
    ) -> *mut acpi_operand_object;
    fn acpi_ns_validate_handle(arg0: *mut ()) -> *mut acpi_namespace_node;
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_188 {
    counter: i32,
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
struct raw_spinlock {
    raw_lock: qspinlock,
}

#[inline(always)]
fn native_save_fl() -> u64 {
    let mut flags: u64 = 0;
    // "=rm" is safe here, because "pop" adjusts the stack before
    // it evaluates its effective address -- this is part of the
    // documented behavior of the "pop" instruction.
    unsafe {
        core::arch::asm!(
            "# __raw_save_flags\n\tpushf ; pop {0:r}",
            lateout(reg) flags,
            options(nostack, att_syntax),
        );
    } // no input
    flags
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[inline(always)]
fn arch_local_save_flags() -> u64 {
    native_save_fl()
}

#[inline(always)]
fn arch_irqs_disabled_flags(flags: u64) -> i32 {
    (flags & X86_EFLAGS_IF!() == 0) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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

fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct acpi_generic_address {
    space_id: u8,
    bit_width: u8,
    bit_offset: u8,
    access_width: u8,
    address: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_name_union {
    integer: u32,
    ascii: [u8; 4],
}

fn acpi_os_free(memory: *mut ()) {
    unsafe { kfree(memory as *const ()) };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_gpe_device_info {
    index: u32,
    next_block_base_index: u32,
    status: u32,
    gpe_device: *mut acpi_namespace_node,
}

impl acpi_gpe_device_info {
    const ZERO: Self = Self {
        index: 0u32,
        next_block_base_index: 0u32,
        status: 0u32,
        gpe_device: core::ptr::null_mut(),
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_acobject_h_160 {
    implementation: Option<unsafe extern "C" fn(*mut acpi_walk_state) -> u32>,
    handler: *mut acpi_operand_object,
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

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_HIGH_BIT: u32 = 5;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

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

static _acpi_module_name: [u8; 8] = *b"evxfgpe\0";

// FUNCTION:    acpi_update_all_gpes
//
// PARAMETERS:  None
//
// RETURN:      Status
//
// DESCRIPTION: Complete GPE initialization and enable all GPEs that have
//              associated _Lxx or _Exx methods and are not pointed to by any
//              device _PRW methods (this indicates that these GPEs are
//              generally intended for system or device wakeup. Such GPEs
//              have to be enabled directly when the devices whose _PRW
//              methods point to them are set up for wakeup signaling.)
//
// NOTE: Should be called after any GPEs are added to the system. Primarily,
// after the system _PRW methods have been run, but also after a GPE Block
// Device has been added or if any new GPE methods have been added via a
// dynamic table load.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_update_all_gpes")]
extern "C" fn acpi_update_all_gpes() -> u32 {
    let mut status: u32 = 0;
    let mut is_polling_needed: u8 = false as u8;
    ACPI_FUNCTION_TRACE__191!();
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_EVENTS as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__1020!(status);
    }
    if (unsafe { acpi_gbl_all_gpes_initialized }) == 0 {
        status = unsafe {
            acpi_ev_walk_gpe_list(
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut acpi_gpe_xrupt_info, *mut acpi_gpe_block_info, *mut ()) -> u32>>(
                    acpi_ev_initialize_gpe_block as *const (),
                ),
                core::ptr::addr_of_mut!(is_polling_needed) as *mut (),
            )
        };
        if ACPI_SUCCESS!(status) {
            unsafe {
                acpi_gbl_all_gpes_initialized = true as u8;
            }
        }
    }
    unsafe { acpi_ut_release_mutex(ACPI_MTX_EVENTS as u32) };
    if is_polling_needed != 0 && (unsafe { acpi_gbl_all_gpes_initialized }) != 0 {
        // Poll GPEs to handle already triggered events
        unsafe { acpi_ev_gpe_detect(acpi_gbl_gpe_xrupt_list_head) };
    }
    return_ACPI_STATUS__963!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_update_all_gpes_210: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> u32>, *mut ()>(
        Some(acpi_update_all_gpes),
    )
};

/// FUNCTION:    acpi_enable_gpe_cond
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///              dispatch_type       - GPE dispatch type to match
///
/// RETURN:      Status
///
/// DESCRIPTION: Add a reference to a GPE so long as its dispatch type matches
///              the supplied one, or it is different from ACPI_GPE_DISPATCH_NONE
///              if the supplied one is ACPI_GPE_DISPATCH_MASK. On the first
///              reference, the GPE is hardware-enabled.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_enable_gpe_cond")]
extern "C" fn acpi_enable_gpe_cond(
    gpe_device: *mut (),
    gpe_number: u32,
    mut dispatch_type: u8,
) -> u32 {
    let mut status: u32 = AE_BAD_PARAMETER!();
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__221!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number and that the dispatch type of
    // the GPE matches the supplied one (or it is not ACPI_GPE_DISPATCH_NONE
    // if the supplied one is ACPI_GPE_DISPATCH_MASK).
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if !::slate_support::opaque_is_null(gpe_event_info) {
        if (dispatch_type as i32) == (ACPI_GPE_DISPATCH_MASK as i32) {
            dispatch_type = unsafe { ACPI_GPE_DISPATCH_TYPE!((*gpe_event_info).flags) };
        } else {
            if (dispatch_type as i32)
                != unsafe { ACPI_GPE_DISPATCH_TYPE!((*gpe_event_info).flags) as i32 } {
                dispatch_type = ACPI_GPE_DISPATCH_NONE;
            }
        }
        if (dispatch_type as i32) != (ACPI_GPE_DISPATCH_NONE as i32) {
            status = unsafe { acpi_ev_add_gpe_reference(gpe_event_info, true as u8) };
            if ACPI_SUCCESS!(status) && ACPI_GPE_IS_POLLING_NEEDED!(gpe_event_info) {
                // Poll edge-triggered GPEs to handle existing events
                unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
                unsafe {
                    acpi_ev_detect_gpe(
                        gpe_device as *mut acpi_namespace_node,
                        gpe_event_info,
                        gpe_number,
                    )
                };
                flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
            }
        } else {
            status = AE_NO_HANDLER!();
        }
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__21!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_enable_gpe_cond_211: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32, u8) -> u32>, *mut ()>(
        Some(acpi_enable_gpe_cond),
    )
};

/// FUNCTION:    acpi_enable_gpe
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///
/// RETURN:      Status
///
/// DESCRIPTION: Add a reference to a GPE. On the first reference, the GPE is
///              hardware-enabled.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_enable_gpe")]
extern "C" fn acpi_enable_gpe(gpe_device: *mut (), gpe_number: u32) -> u32 {
    // Ensure that there is some way of handling the GPE (handler or a GPE
    // method). In other words, we won't allow a valid GPE to be enabled if
    // there is no way to handle it.
    acpi_enable_gpe_cond(gpe_device, gpe_number, ACPI_GPE_DISPATCH_MASK)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_enable_gpe_212: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32) -> u32>, *mut ()>(
        Some(acpi_enable_gpe),
    )
};

// FUNCTION:    acpi_disable_gpe
//
// PARAMETERS:  gpe_device      - Parent GPE Device. NULL for GPE0/GPE1
//              gpe_number      - GPE level within the GPE block
//
// RETURN:      Status
//
// DESCRIPTION: Remove a reference to a GPE. When the last reference is
//              removed, only then is the GPE disabled (for runtime GPEs), or
//              the GPE mask bit disabled (for wake GPEs)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_disable_gpe")]
extern "C" fn acpi_disable_gpe(gpe_device: *mut (), gpe_number: u32) -> u32 {
    let mut status: u32 = AE_BAD_PARAMETER!();
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__137!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if !::slate_support::opaque_is_null(gpe_event_info) {
        status = unsafe { acpi_ev_remove_gpe_reference(gpe_event_info) };
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__32!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_disable_gpe_213: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32) -> u32>, *mut ()>(
        Some(acpi_disable_gpe),
    )
};

/// FUNCTION:    acpi_set_gpe
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///              action              - ACPI_GPE_ENABLE or ACPI_GPE_DISABLE
///
/// RETURN:      Status
///
/// DESCRIPTION: Enable or disable an individual GPE. This function bypasses
///              the reference count mechanism used in the acpi_enable_gpe(),
///              acpi_disable_gpe() interfaces.
///              This API is typically used by the GPE raw handler mode driver
///              to switch between the polling mode and the interrupt mode after
///              the driver has enabled the GPE.
///              The APIs should be invoked in this order:
///               acpi_enable_gpe()            <- Ensure the reference count > 0
///               acpi_set_gpe(ACPI_GPE_DISABLE) <- Enter polling mode
///               acpi_set_gpe(ACPI_GPE_ENABLE) <- Leave polling mode
///               acpi_disable_gpe()           <- Decrease the reference count
///
/// Note: If a GPE is shared by 2 silicon components, then both the drivers
///       should support GPE polling mode or disabling the GPE for long period
///       for one driver may break the other. So use it with care since all
///       firmware _Lxx/_Exx handlers currently rely on the GPE interrupt mode.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_set_gpe")]
extern "C" fn acpi_set_gpe(gpe_device: *mut (), gpe_number: u32, action: u8) -> u32 {
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut status: u32 = 0;
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__26!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if ::slate_support::opaque_is_null(gpe_event_info) {
        status = AE_BAD_PARAMETER!();
    } else {
        // Perform the action
        match action as i32 {
            0 => {
                status = unsafe {
                    acpi_hw_low_set_gpe(gpe_event_info, ACPI_GPE_ENABLE as u32)
                };
                unsafe {
                    (*gpe_event_info).disable_for_dispatch = false as u8;
                }
            }
            1 => {
                status = unsafe {
                    acpi_hw_low_set_gpe(gpe_event_info, ACPI_GPE_DISABLE as u32)
                };
                unsafe {
                    (*gpe_event_info).disable_for_dispatch = true as u8;
                }
            }
            _ => {
                status = AE_BAD_PARAMETER!();
            }
        }
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__970!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_set_gpe_214: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32, u8) -> u32>, *mut ()>(
        Some(acpi_set_gpe),
    )
};

/// FUNCTION:    acpi_mask_gpe
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///              is_masked           - Whether the GPE is masked or not
///
/// RETURN:      Status
///
/// DESCRIPTION: Unconditionally mask/unmask the an individual GPE, ex., to
///              prevent a GPE flooding.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_mask_gpe")]
extern "C" fn acpi_mask_gpe(gpe_device: *mut (), gpe_number: u32, is_masked: u8) -> u32 {
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut status: u32 = 0;
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__243!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if ::slate_support::opaque_is_null(gpe_event_info) {
        status = AE_BAD_PARAMETER!();
    } else {
        status = unsafe { acpi_ev_mask_gpe(gpe_event_info, is_masked) };
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__850!(status);
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_acpi_update_all_gpes: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_enable_gpe_cond: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_enable_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_disable_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_set_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_mask_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_mark_gpe_for_wake: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_setup_gpe_for_wake: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_set_gpe_wake_mask: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_clear_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_get_gpe_status: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_dispatch_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_finish_gpe: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_disable_all_gpes: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_enable_all_runtime_gpes: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_enable_all_wakeup_gpes: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_any_gpe_status_set: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_install_gpe_block: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_remove_gpe_block: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_acpi_get_gpe_device: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous",
    sym acpi_update_all_gpes,
    sym acpi_enable_gpe_cond,
    sym acpi_enable_gpe,
    sym acpi_disable_gpe,
    sym acpi_set_gpe,
    sym acpi_mask_gpe,
    sym acpi_mark_gpe_for_wake,
    sym acpi_setup_gpe_for_wake,
    sym acpi_set_gpe_wake_mask,
    sym acpi_clear_gpe,
    sym acpi_get_gpe_status,
    sym acpi_dispatch_gpe,
    sym acpi_finish_gpe,
    sym acpi_disable_all_gpes,
    sym acpi_enable_all_runtime_gpes,
    sym acpi_enable_all_wakeup_gpes,
    sym acpi_any_gpe_status_set,
    sym acpi_install_gpe_block,
    sym acpi_remove_gpe_block,
    sym acpi_get_gpe_device,
    options(att_syntax),
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_mask_gpe_215: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32, u8) -> u32>, *mut ()>(
        Some(acpi_mask_gpe),
    )
};

/// FUNCTION:    acpi_mark_gpe_for_wake
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///
/// RETURN:      Status
///
/// DESCRIPTION: Mark a GPE as having the ability to wake the system. Simply
///              sets the ACPI_GPE_CAN_WAKE flag.
///
/// Some potential callers of acpi_setup_gpe_for_wake may know in advance that
/// there won't be any notify handlers installed for device wake notifications
/// from the given GPE (one example is a button GPE in Linux). For these cases,
/// acpi_mark_gpe_for_wake should be used instead of acpi_setup_gpe_for_wake.
/// This will set the ACPI_GPE_CAN_WAKE flag for the GPE without trying to
/// setup implicit wake notification for it (since there's no handler method).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_mark_gpe_for_wake")]
extern "C" fn acpi_mark_gpe_for_wake(gpe_device: *mut (), gpe_number: u32) -> u32 {
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut status: u32 = AE_BAD_PARAMETER!();
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__155!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if !::slate_support::opaque_is_null(gpe_event_info) {
        // Mark the GPE as a possible wake event
        unsafe {
            (*gpe_event_info).flags = (((*gpe_event_info).flags as i32)
                | (ACPI_GPE_CAN_WAKE as i32)) as u8;
        }
        status = AE_OK;
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__31!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_mark_gpe_for_wake_216: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32) -> u32>, *mut ()>(
        Some(acpi_mark_gpe_for_wake),
    )
};

/// FUNCTION:    acpi_setup_gpe_for_wake
///
/// PARAMETERS:  wake_device         - Device associated with the GPE (via _PRW)
///              gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///
/// RETURN:      Status
///
/// DESCRIPTION: Mark a GPE as having the ability to wake the system. This
///              interface is intended to be used as the host executes the
///              _PRW methods (Power Resources for Wake) in the system tables.
///              Each _PRW appears under a Device Object (The wake_device), and
///              contains the info for the wake GPE associated with the
///              wake_device.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_setup_gpe_for_wake")]
extern "C" fn acpi_setup_gpe_for_wake(
    wake_device: *mut (),
    gpe_device: *mut (),
    gpe_number: u32,
) -> u32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_7: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut status: u32 = 0;
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut device_node: *mut acpi_namespace_node = core::ptr::null_mut();
    let mut notify: *mut acpi_gpe_notify_info = core::ptr::null_mut();
    let mut new_notify: *mut acpi_gpe_notify_info = core::ptr::null_mut();
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__75!();
    // Parameter Validation
    if ::slate_support::opaque_is_null(wake_device) {
        // By forcing wake_device to be valid, we automatically enable the
        // implicit notify feature on all hosts.
        return_ACPI_STATUS__972!(AE_BAD_PARAMETER!());
    }
    // Handle root object case
    if wake_device == ACPI_TO_POINTER!(!(0i32 as u64)) {
        device_node = unsafe { acpi_gbl_root_node };
    } else {
        device_node = ACPI_CAST_PTR!(acpi_namespace_node, wake_device);
    }
    // Validate wake_device is of type Device
    if (unsafe { (*device_node).r#type as i32 }) != ACPI_TYPE_DEVICE {
        return_ACPI_STATUS__937!(AE_BAD_PARAMETER!());
    }
    // Allocate a new notify object up front, in case it is needed.
    // Memory allocation while holding a spinlock is a big no-no
    // on some hosts.
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        let mut __v2: i32;
        let mut _flags: u64 = 0;
        let mut __dummy: u64 = 0;
        let mut __dummy2: u64 = 0;
        core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
        _flags = arch_local_save_flags();
        let mut __v3: i32;
        let mut __dummy: u64 = 0;
        let mut __dummy2: u64 = 0;
        core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
        __v3 = arch_irqs_disabled_flags(_flags);
        __v2 = __v3;
        _res = _kzalloc_noprof(
            core::mem::size_of::<acpi_gpe_notify_info>() as u64,
            if __v2 != 0 {
                ((1u64 << (___GFP_HIGH_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            } else {
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
            },
            unsafe {
                *{
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        let mut __v5: i32;
        let mut _flags: u64 = 0;
        let mut __dummy: u64 = 0;
        let mut __dummy2: u64 = 0;
        core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
        _flags = arch_local_save_flags();
        let mut __v6: i32;
        let mut __dummy: u64 = 0;
        let mut __dummy2: u64 = 0;
        core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
        __v6 = arch_irqs_disabled_flags(_flags);
        __v5 = __v6;
        _res = _kzalloc_noprof(
            core::mem::size_of::<acpi_gpe_notify_info>() as u64,
            if __v5 != 0 {
                ((1u64 << (___GFP_HIGH_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            } else {
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
            },
            unsafe {
                *{
                    __slate_compound_7 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_7)
                }
            },
        );
    }
    __v1 = _res;
    __v0 = __v1;
    new_notify = __v0 as *mut acpi_gpe_notify_info;
    if ::slate_support::opaque_is_null(new_notify) {
        return_ACPI_STATUS__580!(AE_NO_MEMORY!());
    }
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    '__slate_break_8: {
        if ::slate_support::opaque_is_null(gpe_event_info) {
            status = AE_BAD_PARAMETER!();
        } else {
            // If there is no method or handler for this GPE, then the
            // wake_device will be notified whenever this GPE fires. This is
            // known as an "implicit notify". Note: The GPE is assumed to be
            // level-triggered (for windows compatibility).
            if (unsafe { ACPI_GPE_DISPATCH_TYPE!((*gpe_event_info).flags) as i32 })
                == (ACPI_GPE_DISPATCH_NONE as i32) {
                // This is the first device for implicit notify on this GPE.
                // Just set the flags here, and enter the NOTIFY block below.
                unsafe {
                    (*gpe_event_info).flags = ((ACPI_GPE_DISPATCH_NOTIFY as i32)
                        | (ACPI_GPE_LEVEL_TRIGGERED as i32)) as u8;
                }
            } else {
                if (unsafe { (*gpe_event_info).flags as i32 })
                    & (ACPI_GPE_AUTO_ENABLED as i32) != 0 {
                    // A reference to this GPE has been added during the GPE block
                    // initialization, so drop it now to prevent the GPE from being
                    // permanently enabled and clear its ACPI_GPE_AUTO_ENABLED flag.
                    unsafe { acpi_ev_remove_gpe_reference(gpe_event_info) };
                    unsafe {
                        (*gpe_event_info).flags = (((*gpe_event_info).flags as i32)
                            & !(ACPI_GPE_AUTO_ENABLED as i32)) as u8;
                    }
                }
            }
            // If we already have an implicit notify on this GPE, add
            // this device to the notify list.
            if (unsafe { ACPI_GPE_DISPATCH_TYPE!((*gpe_event_info).flags) as i32 })
                == (ACPI_GPE_DISPATCH_NOTIFY as i32) {
                // Ensure that the device is not already in the list
                notify = unsafe { (*gpe_event_info).dispatch.notify_list };
                while !::slate_support::opaque_is_null(notify) {
                    if (unsafe { (*notify).device_node }) == device_node {
                        status = AE_ALREADY_EXISTS!();
                        break '__slate_break_8;
                    }
                    notify = unsafe { (*notify).next };
                }
                // Add this device to the notify list for this GPE
                unsafe {
                    (*new_notify).device_node = device_node;
                    (*new_notify).next = (*gpe_event_info).dispatch.notify_list;
                    (*gpe_event_info).dispatch.notify_list = new_notify;
                }
                new_notify = core::ptr::null_mut::<acpi_gpe_notify_info>();
            }
            // Mark the GPE as a possible wake event
            unsafe {
                (*gpe_event_info).flags = (((*gpe_event_info).flags as i32)
                    | (ACPI_GPE_CAN_WAKE as i32)) as u8;
            }
            status = AE_OK;
        }
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    // Delete the notify object if it was not used above
    if !::slate_support::opaque_is_null(new_notify) {
        ACPI_FREE!(new_notify);
    }
    return_ACPI_STATUS__139!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_setup_gpe_for_wake_217: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), *mut (), u32) -> u32>, *mut ()>(
        Some(acpi_setup_gpe_for_wake),
    )
};

// FUNCTION:    acpi_set_gpe_wake_mask
//
// PARAMETERS:  gpe_device      - Parent GPE Device. NULL for GPE0/GPE1
//              gpe_number      - GPE level within the GPE block
//              action              - Enable or Disable
//
// RETURN:      Status
//
// DESCRIPTION: Set or clear the GPE's wakeup enable mask bit. The GPE must
//              already be marked as a WAKE GPE.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_set_gpe_wake_mask")]
extern "C" fn acpi_set_gpe_wake_mask(
    gpe_device: *mut (),
    gpe_number: u32,
    action: u8,
) -> u32 {
    let mut status: u32 = AE_OK;
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut gpe_register_info: *mut acpi_gpe_register_info = core::ptr::null_mut();
    let mut flags: u64 = 0;
    let mut register_bit: u32 = 0;
    ACPI_FUNCTION_TRACE__98!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number and that this GPE is in
    // fact a wake GPE
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if ::slate_support::opaque_is_null(gpe_event_info) {
        status = AE_BAD_PARAMETER!();
    } else {
        if (unsafe { (*gpe_event_info).flags as i32 }) & (ACPI_GPE_CAN_WAKE as i32)
            == 0 {
            status = AE_TYPE!();
        } else {
            gpe_register_info = unsafe { (*gpe_event_info).register_info };
            if ::slate_support::opaque_is_null(gpe_register_info) {
                status = AE_NOT_EXIST!();
            } else {
                register_bit = unsafe { acpi_hw_get_gpe_register_bit(gpe_event_info) };
                // Perform the action
                match action as i32 {
                    0 => {
                        unsafe {
                            ACPI_SET_BIT!(
                                (*gpe_register_info).enable_for_wake,
                                register_bit as u8
                            );
                        }
                    }
                    1 => {
                        unsafe {
                            ACPI_CLEAR_BIT!(
                                (*gpe_register_info).enable_for_wake,
                                register_bit as u8
                            );
                        }
                    }
                    _ => {
                        ACPI_ERROR!(
                            core::ptr::addr_of!(_acpi_module_name) as *const u8,
                            576i32,
                            c"%u, Invalid action".as_ptr() as *mut u8,
                            action as i32
                        );
                        status = AE_BAD_PARAMETER!();
                    }
                }
            }
        }
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__1007!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_set_gpe_wake_mask_218: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32, u8) -> u32>, *mut ()>(
        Some(acpi_set_gpe_wake_mask),
    )
};

/// FUNCTION:    acpi_clear_gpe
///
/// PARAMETERS:  gpe_device      - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number      - GPE level within the GPE block
///
/// RETURN:      Status
///
/// DESCRIPTION: Clear an ACPI event (general purpose)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_clear_gpe")]
extern "C" fn acpi_clear_gpe(gpe_device: *mut (), gpe_number: u32) -> u32 {
    let mut status: u32 = AE_OK;
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__251!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if ::slate_support::opaque_is_null(gpe_event_info) {
        status = AE_BAD_PARAMETER!();
    } else {
        status = unsafe { acpi_hw_clear_gpe(gpe_event_info) };
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__981!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_clear_gpe_219: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32) -> u32>, *mut ()>(
        Some(acpi_clear_gpe),
    )
};

/// FUNCTION:    acpi_get_gpe_status
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///              event_status        - Where the current status of the event
///                                    will be returned
///
/// RETURN:      Status
///
/// DESCRIPTION: Get the current status of a GPE (signalled/not_signalled)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_get_gpe_status")]
extern "C" fn acpi_get_gpe_status(
    gpe_device: *mut (),
    gpe_number: u32,
    event_status: *mut u32,
) -> u32 {
    let mut status: u32 = AE_OK;
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__268!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if ::slate_support::opaque_is_null(gpe_event_info) {
        status = AE_BAD_PARAMETER!();
    } else {
        // Obtain status on the requested GPE number
        status = unsafe { acpi_hw_get_gpe_status(gpe_event_info, event_status) };
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__188!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_get_gpe_status_220: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32, *mut u32) -> u32>, *mut ()>(
        Some(acpi_get_gpe_status),
    )
};

/// FUNCTION:    acpi_gispatch_gpe
///
/// PARAMETERS:  gpe_device          - Parent GPE Device. NULL for GPE0/GPE1
///              gpe_number          - GPE level within the GPE block
///
/// RETURN:      INTERRUPT_HANDLED or INTERRUPT_NOT_HANDLED
///
/// DESCRIPTION: Detect and dispatch a General Purpose Event to either a function
///              (e.g. EC) or method (e.g. _Lxx/_Exx) handler.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_dispatch_gpe")]
extern "C" fn acpi_dispatch_gpe(gpe_device: *mut (), gpe_number: u32) -> u32 {
    ACPI_FUNCTION_TRACE__63!();
    unsafe {
        acpi_ev_detect_gpe(
            gpe_device as *mut acpi_namespace_node,
            core::ptr::null_mut::<acpi_gpe_event_info>(),
            gpe_number,
        )
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_dispatch_gpe_221: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32) -> u32>, *mut ()>(
        Some(acpi_dispatch_gpe),
    )
};

/// FUNCTION:    acpi_finish_gpe
///
/// PARAMETERS:  gpe_device          - Namespace node for the GPE Block
///                                    (NULL for FADT defined GPEs)
///              gpe_number          - GPE level within the GPE block
///
/// RETURN:      Status
///
/// DESCRIPTION: Clear and conditionally re-enable a GPE. This completes the GPE
///              processing. Intended for use by asynchronous host-installed
///              GPE handlers. The GPE is only re-enabled if the enable_for_run bit
///              is set in the GPE info.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_finish_gpe")]
extern "C" fn acpi_finish_gpe(gpe_device: *mut (), gpe_number: u32) -> u32 {
    let mut gpe_event_info: *mut acpi_gpe_event_info = core::ptr::null_mut();
    let mut status: u32 = 0;
    let mut flags: u64 = 0;
    ACPI_FUNCTION_TRACE__225!();
    flags = unsafe { acpi_os_acquire_lock(acpi_gbl_gpe_lock) };
    // Ensure that we have a valid GPE number
    gpe_event_info = unsafe { acpi_ev_get_gpe_event_info(gpe_device, gpe_number) };
    if ::slate_support::opaque_is_null(gpe_event_info) {
        status = AE_BAD_PARAMETER!();
    } else {
        status = unsafe { acpi_ev_finish_gpe(gpe_event_info) };
    }
    unsafe { acpi_os_release_lock(acpi_gbl_gpe_lock, flags) };
    return_ACPI_STATUS__923!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_finish_gpe_222: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), u32) -> u32>, *mut ()>(
        Some(acpi_finish_gpe),
    )
};

// FUNCTION:    acpi_disable_all_gpes
//
// PARAMETERS:  None
//
// RETURN:      Status
//
// DESCRIPTION: Disable and clear all GPEs in all GPE blocks
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_disable_all_gpes")]
extern "C" fn acpi_disable_all_gpes() -> u32 {
    let mut status: u32 = 0;
    ACPI_FUNCTION_TRACE__21!();
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_EVENTS as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__27!(status);
    }
    status = unsafe { acpi_hw_disable_all_gpes() };
    unsafe { acpi_ut_release_mutex(ACPI_MTX_EVENTS as u32) };
    return_ACPI_STATUS__129!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_disable_all_gpes_223: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> u32>, *mut ()>(
        Some(acpi_disable_all_gpes),
    )
};

// FUNCTION:    acpi_enable_all_runtime_gpes
//
// PARAMETERS:  None
//
// RETURN:      Status
//
// DESCRIPTION: Enable all "runtime" GPEs, in all GPE blocks
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_enable_all_runtime_gpes")]
extern "C" fn acpi_enable_all_runtime_gpes() -> u32 {
    let mut status: u32 = 0;
    ACPI_FUNCTION_TRACE__9!();
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_EVENTS as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__106!(status);
    }
    status = unsafe { acpi_hw_enable_all_runtime_gpes() };
    unsafe { acpi_ut_release_mutex(ACPI_MTX_EVENTS as u32) };
    return_ACPI_STATUS__865!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_enable_all_runtime_gpes_224: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> u32>, *mut ()>(
        Some(acpi_enable_all_runtime_gpes),
    )
};

/// FUNCTION:    acpi_enable_all_wakeup_gpes
///
/// PARAMETERS:  None
///
/// RETURN:      Status
///
/// DESCRIPTION: Enable all "wakeup" GPEs and disable all of the other GPEs, in
///              all GPE blocks.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_enable_all_wakeup_gpes")]
extern "C" fn acpi_enable_all_wakeup_gpes() -> u32 {
    let mut status: u32 = 0;
    ACPI_FUNCTION_TRACE__121!();
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_EVENTS as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__607!(status);
    }
    status = unsafe { acpi_hw_enable_all_wakeup_gpes() };
    unsafe { acpi_ut_release_mutex(ACPI_MTX_EVENTS as u32) };
    return_ACPI_STATUS__622!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_enable_all_wakeup_gpes_225: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> u32>, *mut ()>(
        Some(acpi_enable_all_wakeup_gpes),
    )
};

/// FUNCTION:    acpi_any_gpe_status_set
///
/// PARAMETERS:  gpe_skip_number      - Number of the GPE to skip
///
/// RETURN:      Whether or not the status bit is set for any GPE
///
/// DESCRIPTION: Check the status bits of all enabled GPEs, except for the one
///              represented by the "skip" argument, and return TRUE if any of
///              them is set or FALSE otherwise.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_any_gpe_status_set")]
extern "C" fn acpi_any_gpe_status_set(gpe_skip_number: u32) -> u32 {
    let mut status: u32 = 0;
    let mut gpe_device: *mut () = core::ptr::null_mut();
    let mut ret: u8 = 0;
    ACPI_FUNCTION_TRACE__207!();
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_EVENTS as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return false as u32;
    }
    status = acpi_get_gpe_device(gpe_skip_number, core::ptr::addr_of_mut!(gpe_device));
    if ACPI_FAILURE!(status) != 0 {
        gpe_device = core::ptr::null_mut::<()>();
    }
    ret = unsafe { acpi_hw_check_all_gpes(gpe_device, gpe_skip_number) };
    unsafe { acpi_ut_release_mutex(ACPI_MTX_EVENTS as u32) };
    ret as u32
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_any_gpe_status_set_226: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> u32>, *mut ()>(
        Some(acpi_any_gpe_status_set),
    )
};

/// FUNCTION:    acpi_install_gpe_block
///
/// PARAMETERS:  gpe_device          - Handle to the parent GPE Block Device
///              gpe_block_address   - Address and space_ID
///              register_count      - Number of GPE register pairs in the block
///              interrupt_number    - H/W interrupt for the block
///
/// RETURN:      Status
///
/// DESCRIPTION: Create and Install a block of GPE registers. The GPEs are not
///              enabled here.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_install_gpe_block")]
extern "C" fn acpi_install_gpe_block(
    gpe_device: *mut (),
    gpe_block_address: *mut acpi_generic_address,
    register_count: u32,
    interrupt_number: u32,
) -> u32 {
    let mut status: u32 = 0;
    let mut obj_desc: *mut acpi_operand_object = core::ptr::null_mut();
    let mut node: *mut acpi_namespace_node = core::ptr::null_mut();
    let mut gpe_block: *mut acpi_gpe_block_info = core::ptr::null_mut();
    ACPI_FUNCTION_TRACE__186!();
    if ::slate_support::opaque_is_null(gpe_device)
        || ::slate_support::opaque_is_null(gpe_block_address) || register_count == 0 {
        return_ACPI_STATUS__570!(AE_BAD_PARAMETER!());
    }
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_NAMESPACE as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__784!(status);
    }
    node = unsafe { acpi_ns_validate_handle(gpe_device) };
    '__slate_break_0: {
        if ::slate_support::opaque_is_null(node) {
            status = AE_BAD_PARAMETER!();
        } else {
            // Validate the parent device
            if (unsafe { (*node).r#type as i32 }) != ACPI_TYPE_DEVICE {
                status = AE_TYPE!();
            } else {
                if !::slate_support::opaque_is_null(unsafe { (*node).object }) {
                    status = AE_ALREADY_EXISTS!();
                } else {
                    // For user-installed GPE Block Devices, the gpe_block_base_number
                    // is always zero
                    status = unsafe {
                        acpi_ev_create_gpe_block(
                            node,
                            (*gpe_block_address).address,
                            (*gpe_block_address).space_id,
                            register_count,
                            0u16,
                            interrupt_number,
                            core::ptr::addr_of_mut!(gpe_block),
                        )
                    };
                    if ACPI_FAILURE!(status) == 0 {
                        // Install block in the device_object attached to the node
                        obj_desc = unsafe { acpi_ns_get_attached_object(node) };
                        if ::slate_support::opaque_is_null(obj_desc) {
                            // No object, create a new one (Device nodes do not always have
                            // an attached object)
                            obj_desc = acpi_ut_create_internal_object__28!(
                                ACPI_TYPE_DEVICE
                            );
                            if ::slate_support::opaque_is_null(obj_desc) {
                                status = AE_NO_MEMORY!();
                                break '__slate_break_0;
                            }
                            status = unsafe {
                                acpi_ns_attach_object(
                                    node,
                                    obj_desc,
                                    ACPI_TYPE_DEVICE as u32,
                                )
                            };
                            // Remove local reference to the object
                            unsafe { acpi_ut_remove_reference(obj_desc) };
                            if ACPI_FAILURE!(status) != 0 {
                                break '__slate_break_0;
                            }
                        }
                        // Now install the GPE block in the device_object
                        unsafe {
                            (*obj_desc).device.gpe_block = gpe_block;
                        }
                    }
                }
            }
        }
    }
    unsafe { acpi_ut_release_mutex(ACPI_MTX_NAMESPACE as u32) };
    return_ACPI_STATUS__200!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_install_gpe_block_227: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut (), *mut acpi_generic_address, u32, u32) -> u32>, *mut ()>(
        Some(acpi_install_gpe_block),
    )
};

/// FUNCTION:    acpi_remove_gpe_block
///
/// PARAMETERS:  gpe_device          - Handle to the parent GPE Block Device
///
/// RETURN:      Status
///
/// DESCRIPTION: Remove a previously installed block of GPE registers
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_remove_gpe_block")]
extern "C" fn acpi_remove_gpe_block(gpe_device: *mut ()) -> u32 {
    let mut obj_desc: *mut acpi_operand_object = core::ptr::null_mut();
    let mut status: u32 = 0;
    let mut node: *mut acpi_namespace_node = core::ptr::null_mut();
    ACPI_FUNCTION_TRACE__2!();
    if ::slate_support::opaque_is_null(gpe_device) {
        return_ACPI_STATUS__379!(AE_BAD_PARAMETER!());
    }
    status = unsafe { acpi_ut_acquire_mutex(ACPI_MTX_NAMESPACE as u32) };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__77!(status);
    }
    node = unsafe { acpi_ns_validate_handle(gpe_device) };
    if ::slate_support::opaque_is_null(node) {
        status = AE_BAD_PARAMETER!();
    } else {
        // Validate the parent device
        if (unsafe { (*node).r#type as i32 }) != ACPI_TYPE_DEVICE {
            status = AE_TYPE!();
        } else {
            // Get the device_object attached to the node
            obj_desc = unsafe { acpi_ns_get_attached_object(node) };
            if ::slate_support::opaque_is_null(obj_desc)
                || ::slate_support::opaque_is_null(
                    unsafe { (*obj_desc).device.gpe_block },
                ) {
                return_ACPI_STATUS__810!(AE_NULL_OBJECT!());
            }
            // Delete the GPE block (but not the device_object)
            status = unsafe { acpi_ev_delete_gpe_block((*obj_desc).device.gpe_block) };
            if ACPI_SUCCESS!(status) {
                unsafe {
                    (*obj_desc).device.gpe_block = core::ptr::null_mut::<acpi_gpe_block_info>();
                }
            }
        }
    }
    unsafe { acpi_ut_release_mutex(ACPI_MTX_NAMESPACE as u32) };
    return_ACPI_STATUS__1101!(status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_remove_gpe_block_228: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut ()) -> u32>, *mut ()>(
        Some(acpi_remove_gpe_block),
    )
};

/// FUNCTION:    acpi_get_gpe_device
///
/// PARAMETERS:  index               - System GPE index (0-current_gpe_count)
///              gpe_device          - Where the parent GPE Device is returned
///
/// RETURN:      Status
///
/// DESCRIPTION: Obtain the GPE device associated with the input index. A NULL
///              gpe device indicates that the gpe number is contained in one of
///              the FADT-defined gpe blocks. Otherwise, the GPE block device.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.evxfgpe.acpi_get_gpe_device")]
extern "C" fn acpi_get_gpe_device(index: u32, gpe_device: *mut *mut ()) -> u32 {
    let mut info: acpi_gpe_device_info = acpi_gpe_device_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut status: u32 = 0;
    ACPI_FUNCTION_TRACE__253!();
    if ::slate_support::opaque_is_null(gpe_device) {
        return_ACPI_STATUS__176!(AE_BAD_PARAMETER!());
    }
    if index >= unsafe { acpi_current_gpe_count } {
        return_ACPI_STATUS__1012!(AE_NOT_EXIST!());
    }
    // Setup and walk the GPE list
    info.index = index;
    info.status = AE_NOT_EXIST!();
    info.gpe_device = core::ptr::null_mut::<acpi_namespace_node>();
    info.next_block_base_index = 0;
    status = unsafe {
        acpi_ev_walk_gpe_list(
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut acpi_gpe_xrupt_info, *mut acpi_gpe_block_info, *mut ()) -> u32>>(
                acpi_ev_get_gpe_device as *const (),
            ),
            core::ptr::addr_of_mut!(info) as *mut (),
        )
    };
    if ACPI_FAILURE!(status) != 0 {
        return_ACPI_STATUS__625!(status);
    }
    unsafe {
        *gpe_device = ACPI_CAST_PTR!(*mut (), info.gpe_device) as *mut ();
    }
    return_ACPI_STATUS__423!(info.status);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_acpi_get_gpe_device_229: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32, *mut *mut ()) -> u32>, *mut ()>(
        Some(acpi_get_gpe_device),
    )
};

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";
