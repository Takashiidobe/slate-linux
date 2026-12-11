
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
//! Module Name: exdump - Interpreter debug output routines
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
//! For values, see Producer/Consumer above
//! Debug level macros that are used in the DEBUG_PRINT macros
//! Operand Stack (in WALK_STATE), Must be large enough to contain METHOD_MAX_ARG
//! printf() format helper. This macro is a workaround for the difficulties
//! with emitting 64-bit integers and 64-bit pointers with the same code
//! for both 32-bit and 64-bit hosts.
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
// kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
// kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
// and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
// SLUB directly allocates requests fitting in to an order-1 page
// (PAGE_SIZE*2).  Larger requests are passed to the page allocator.
// Maximum size for which we actually use a slab cache
// Define gfp bits that should not be set for KMALLOC_NORMAL.
// The module name is used primarily for error and debug messages.
// The __FILE__ macro is not very useful for this, because it
// usually includes the entire pathname to the module making the
// debug output difficult to read.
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
macro_rules! ACPI_ADD_PTR__2 {
    ($t:ty, $a:expr, $b:expr) => {
        ACPI_CAST_PTR!(
            $t,
            ACPI_CAST_PTR!($t, $a).wrapping_offset((($b) as u64) as isize)
        )
    };
}

/// For internal use only (enables tracking)
macro_rules! ACPI_ALLOCATE_LOCAL_BUFFER {
    () => {
        2i32.wrapping_neg() as u64
    };
}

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

macro_rules! ACPI_DEBUG_PRINT__5 {
    ($plist__0:expr, $plist__1:expr, $plist__3:expr, $plist__4:expr, $plist__5:expr, $plist__7:expr, $plist__8:expr, $plist__9:expr, $plist__10:expr, $plist__11:expr, $plist__12:expr) => {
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
            $plist__11,
            $plist__12
        );
    };
}

macro_rules! ACPI_DEBUG_PRINT {
    ($plist__0:expr, $plist__1:expr, $plist__3:expr, $plist__4:expr, $plist__5:expr, $plist__7:expr, $plist__8:expr) => {
        ACPI_DO_DEBUG_PRINT!(
            $plist__0,
            $plist__3,
            $plist__4,
            $plist__5,
            $plist__1,
            $plist__7,
            $plist__8
        );
    };
}

const ACPI_DESC_TYPE_NAMED: i32 = 0x0fi32;

const ACPI_DESC_TYPE_OPERAND: i32 = 0x0ei32;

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

macro_rules! ACPI_DUMP_BUFFER__2 {
    ($a:expr, $b:expr) => {
        unsafe { acpi_ut_debug_dump_buffer($a, $b, 0x01u32, 0x00000080u32) };
    };
}

macro_rules! ACPI_DUMP_BUFFER__4 {
    ($a:expr, $b:expr) => {
        unsafe {
            acpi_ut_debug_dump_buffer(
                ($a) as *mut u8,
                ($b) as u32,
                0x01u32,
                0x00000080u32,
            )
        };
    };
}

macro_rules! ACPI_DUMP_ENTRY {
    ($a:expr, $b:expr) => {
        unsafe { acpi_ns_dump_entry(($a) as *mut (), ($b) as u32) };
    };
}

macro_rules! ACPI_FAILURE {
    ($a:expr) => {
        $a
    };
}

macro_rules! ACPI_FREE__2 {
    ($a:expr) => {
        acpi_os_free($a);
    };
}

macro_rules! ACPI_FUNCTION_ENTRY {
    () => {
        unsafe { acpi_ut_track_stack_ptr() };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__172 {
    () => {
        unsafe {
            acpi_ut_trace(
                874u32,
                c"acpi_ex_dump_operands".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000080u32,
            )
        };
    };
}

macro_rules! ACPI_FUNCTION_TRACE__188 {
    () => {
        unsafe {
            acpi_ut_trace(
                1126u32,
                c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000080u32,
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

macro_rules! ACPI_GET_DESCRIPTOR_TYPE {
    ($d:expr) => {
        unsafe { (*((($d) as *mut ()) as *mut acpi_descriptor)).common.descriptor_type }
    };
}

macro_rules! ACPI_HIDWORD {
    ($integer64:expr) => {
        ((($integer64) as u64) >> 32i32) as u32
    };
}

macro_rules! ACPI_IS_DEBUG_ENABLED {
    ($level:expr, $component:expr) => {
        ($level) & unsafe { acpi_dbg_level } != 0
            && (($component) as u32) & unsafe { acpi_dbg_layer } != 0
    };
}

macro_rules! ACPI_IS_DEBUG_ENABLED__2 {
    ($level:expr, $component:expr) => {
        (($level) as u32) & unsafe { acpi_dbg_level } != 0
            && (($component) as u32) & unsafe { acpi_dbg_layer } != 0
    };
}

macro_rules! ACPI_LODWORD {
    ($integer64:expr) => {
        (($integer64) as u64) as u32
    };
}

macro_rules! ACPI_LODWORD__2 {
    ($integer64:expr) => {
        ($integer64) as u32
    };
}

const ACPI_LV_EXEC: i32 = 0x00000200i32;

const ACPI_LV_OBJECTS: i32 = 0x00008000i32;

const ACPI_TYPE_BUFFER: i32 = 0x03i32;

const ACPI_TYPE_LOCAL_DATA: i32 = 0x1di32;

const ACPI_TYPE_LOCAL_MAX: i32 = 0x1di32;

const ACPI_TYPE_REGION: i32 = 0x0ai32;

const ACPI_UINT8_MAX: u8 = !((0i32 as u8) as i32) as u8;

const AML_FIELD_LOCK_RULE_MASK: i32 = 0x10i32;

const AML_FIELD_UPDATE_RULE_MASK: i32 = 0x60i32;

const AOPOBJ_DATA_VALID: i32 = 0x04i32;

const DB_DWORD_DISPLAY: i32 = 0x04i32;

const _COMPONENT: i32 = 0x00000080i32;

unsafe extern "C" {
    static mut acpi_dbg_level: u32;
    static mut acpi_dbg_layer: u32;
    fn kfree(arg0: *const ());
    fn acpi_os_printf(arg0: *const u8, ...);
    fn acpi_format_exception(arg0: u32) -> *const u8;
    fn acpi_debug_print(
        arg0: u32,
        arg1: u32,
        arg2: *const u8,
        arg3: *const u8,
        arg4: u32,
        arg5: *const u8,
        ...
    );
    fn acpi_ut_get_type_name(arg0: u32) -> *const u8;
    fn acpi_ut_get_node_name(arg0: *mut ()) -> *const u8;
    fn acpi_ut_get_descriptor_name(arg0: *mut ()) -> *const u8;
    fn acpi_ut_get_reference_name(arg0: *mut acpi_operand_object) -> *const u8;
    fn acpi_ut_get_object_type_name(arg0: *mut acpi_operand_object) -> *const u8;
    fn acpi_ut_get_region_name(arg0: u8) -> *const u8;
    fn acpi_ut_track_stack_ptr();
    fn acpi_ut_trace(arg0: u32, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn acpi_ut_exit(arg0: u32, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn acpi_ut_debug_dump_buffer(arg0: *mut u8, arg1: u32, arg2: u32, arg3: u32);
    fn acpi_ut_print_string(arg0: *mut u8, arg1: u16);
    fn acpi_ut_repair_name(arg0: *mut u8);
    fn acpi_ns_dump_entry(arg0: *mut (), arg1: u32);
    fn acpi_ns_handle_to_pathname(
        arg0: *mut (),
        arg1: *mut acpi_buffer,
        arg2: u8,
    ) -> u32;
}

// Value returned by acpi_os_get_thread_id. There is no standard "thread_id"
// across operating systems or even the various UNIX systems. Since ACPICA
// only needs the thread ID as a unique thread identifier, we use a u64
// as the only common data type - it will accommodate any type of pointer or
// any type of integer. It is up to the host-dependent OSL to cast the
// native thread ID type to a u64 (in acpi_os_get_thread_id).
// Synchronization objects - Mutexes, Semaphores, and spin_locks
//
// These macros are used if the host OS does not support a mutex object.
// Map the OSL Mutex interfaces to binary semaphores.
// Fixed by ACPI spec
// Byte/Word/Dword/Zero/One/Ones
// byte_const, multiple data_term/Constant/super_name
// Name, multiple Node
// Name, byte_const, multiple Code
// Name,byte_const,word_const,multi Node
// Name,byte_const,Dword_const,byte_const,multi nm_o
// Name, multiple Node
// These are object types that do not map directly to the ACPI
// object_type() operator. They are used for various internal purposes
// only. If new predefined ACPI_TYPEs are added (via the ACPI
// specification), these internal types must move upwards. (There
// is code that depends on these values being contiguous with the
// external types above.)
// Arg#, Local#, Name, Debug, ref_of, Index
#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_buffer {
    length: u64,
    pointer: *mut (),
}

impl acpi_buffer {
    const ZERO: Self = Self {
        length: 0u64,
        pointer: core::ptr::null_mut(),
    };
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
union __SlateRecord_acobject_h_160 {
    implementation: Option<unsafe extern "C" fn(*mut acpi_walk_state) -> u32>,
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
struct acpi_common_descriptor {
    common_pointer: *mut (),
    descriptor_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_descriptor {
    common: acpi_common_descriptor,
    object: acpi_operand_object,
    node: acpi_namespace_node,
    op: acpi_parse_object,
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

const ACPI_REFCLASS_TABLE: u32 = 4;

const ACPI_REFCLASS_NAME: u32 = 5;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct acpi_exdump_info {
    opcode: u8,
    offset: u8,
    name: *const u8,
}

// Operand object list
// Address Handler list
// Region list
// Namespace Node
static _acpi_module_name: [u8; 7] = *b"exdump\0";

// Object Descriptor info tables
//
// Note: The first table entry must be an INIT opcode and must contain
// the table length (number of table entries)
static mut acpi_ex_dump_integer: __SlateAlign16<[acpi_exdump_info; 2]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 2]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 5u8,
            offset: core::mem::offset_of!(acpi_operand_object, integer.value) as u8,
            name: c"Value".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_string: __SlateAlign16<[acpi_exdump_info; 4]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 4]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, string.length) as u8,
            name: c"Length".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, string.pointer) as u8,
            name: c"Pointer".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 9u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
    ],
);

static mut acpi_ex_dump_buffer: __SlateAlign16<[acpi_exdump_info; 5]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 5]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, buffer.length) as u8,
            name: c"Length".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, buffer.pointer) as u8,
            name: c"Pointer".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, buffer.node) as u8,
            name: c"Parent Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 10u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
    ],
);

static mut acpi_ex_dump_package: __SlateAlign16<[acpi_exdump_info; 6]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 6]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, package.node) as u8,
            name: c"Parent Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, package.flags) as u8,
            name: c"Flags".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, package.count) as u8,
            name: c"Element Count".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, package.elements) as u8,
            name: c"Element List".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 11u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
    ],
);

static mut acpi_ex_dump_device: __SlateAlign16<[acpi_exdump_info; 4]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 4]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 16u64 as u8,
            name: c"System Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 24u64 as u8,
            name: c"Device Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 15u8,
            offset: core::mem::offset_of!(acpi_operand_object, device.handler) as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_event: __SlateAlign16<[acpi_exdump_info; 2]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 2]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, event.os_semaphore) as u8,
            name: c"OsSemaphore".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_method: __SlateAlign16<[acpi_exdump_info; 9]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 9]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.info_flags) as u8,
            name: c"Info Flags".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.param_count) as u8,
            name: c"Parameter Count".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.sync_level) as u8,
            name: c"Sync Level".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.mutex) as u8,
            name: c"Mutex".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 3u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.owner_id) as u8,
            name: c"Owner Id".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.thread_count)
                as u8,
            name: c"Thread Count".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.aml_length) as u8,
            name: c"Aml Length".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, method.aml_start) as u8,
            name: c"Aml Start".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_mutex: __SlateAlign16<[acpi_exdump_info; 6]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 6]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, mutex.sync_level) as u8,
            name: c"Sync Level".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, mutex.original_sync_level)
                as u8,
            name: c"Original Sync Level".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, mutex.owner_thread) as u8,
            name: c"Owner Thread".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 3u8,
            offset: core::mem::offset_of!(acpi_operand_object, mutex.acquisition_depth)
                as u8,
            name: c"Acquire Depth".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, mutex.os_mutex) as u8,
            name: c"OsMutex".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_region: __SlateAlign16<[acpi_exdump_info; 8]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 8]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.space_id) as u8,
            name: c"Space Id".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.flags) as u8,
            name: c"Flags".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.node) as u8,
            name: c"Parent Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 8u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.address) as u8,
            name: c"Address".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.length) as u8,
            name: c"Length".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 15u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.handler) as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, region.next) as u8,
            name: c"Next".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_power: __SlateAlign16<[acpi_exdump_info; 6]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 6]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, power_resource.system_level)
                as u8,
            name: c"System Level".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, power_resource.resource_order)
                as u8,
            name: c"Resource Order".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 16u64 as u8,
            name: c"System Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 24u64 as u8,
            name: c"Device Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, power_resource.handler)
                as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_processor: __SlateAlign16<[acpi_exdump_info; 7]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 7]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, processor.proc_id) as u8,
            name: c"Processor ID".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, processor.length) as u8,
            name: c"Length".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 8u8,
            offset: core::mem::offset_of!(acpi_operand_object, processor.address) as u8,
            name: c"Address".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 16u64 as u8,
            name: c"System Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 24u64 as u8,
            name: c"Device Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, processor.handler) as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_thermal: __SlateAlign16<[acpi_exdump_info; 4]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 4]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 16u64 as u8,
            name: c"System Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 24u64 as u8,
            name: c"Device Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, thermal_zone.handler)
                as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_buffer_field: __SlateAlign16<[acpi_exdump_info; 3]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 3]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 12u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, buffer_field.buffer_obj)
                as u8,
            name: c"Buffer Object".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_region_field: __SlateAlign16<[acpi_exdump_info; 5]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 5]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 12u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, field.access_length)
                as u8,
            name: c"AccessLength".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, field.region_obj) as u8,
            name: c"Region Object".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, field.resource_buffer)
                as u8,
            name: c"ResourceBuffer".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_bank_field: __SlateAlign16<[acpi_exdump_info; 5]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 5]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 12u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, bank_field.value) as u8,
            name: c"Value".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, bank_field.region_obj)
                as u8,
            name: c"Region Object".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, bank_field.bank_obj)
                as u8,
            name: c"Bank Object".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_index_field: __SlateAlign16<[acpi_exdump_info; 5]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 5]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 12u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, index_field.value) as u8,
            name: c"Value".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, index_field.index_obj)
                as u8,
            name: c"Index Object".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, index_field.data_obj)
                as u8,
            name: c"Data Object".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_reference: __SlateAlign16<[acpi_exdump_info; 9]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 9]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.class) as u8,
            name: c"Class".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.target_type)
                as u8,
            name: c"Target Type".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.value) as u8,
            name: c"Value".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.object) as u8,
            name: c"Object Desc".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.node) as u8,
            name: c"Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.r#where) as u8,
            name: c"Where".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, reference.index_pointer)
                as u8,
            name: c"Index Pointer".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 13u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
    ],
);

static mut acpi_ex_dump_address_handler: __SlateAlign16<[acpi_exdump_info; 6]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 6]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, address_space.space_id)
                as u8,
            name: c"Space Id".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 15u8,
            offset: core::mem::offset_of!(acpi_operand_object, address_space.next) as u8,
            name: c"Next".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 16u8,
            offset: core::mem::offset_of!(acpi_operand_object, address_space.region_list)
                as u8,
            name: c"Region List".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, address_space.node) as u8,
            name: c"Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, address_space.context)
                as u8,
            name: c"Context".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_notify: __SlateAlign16<[acpi_exdump_info; 7]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 7]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, notify.node) as u8,
            name: c"Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, notify.handler_type)
                as u8,
            name: c"Handler Type".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, notify.handler) as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, notify.context) as u8,
            name: c"Context".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 48u64 as u8,
            name: c"Next System Notify".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: 56u64 as u8,
            name: c"Next Device Notify".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_extra: __SlateAlign16<[acpi_exdump_info; 6]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 6]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, extra.method_REG) as u8,
            name: c"_REG Method".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, extra.scope_node) as u8,
            name: c"Scope Node".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, extra.region_context)
                as u8,
            name: c"Region Context".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, extra.aml_start) as u8,
            name: c"Aml Start".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, extra.aml_length) as u8,
            name: c"Aml Length".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_data: __SlateAlign16<[acpi_exdump_info; 3]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 3]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, data.handler) as u8,
            name: c"Handler".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 7u8,
            offset: core::mem::offset_of!(acpi_operand_object, data.pointer) as u8,
            name: c"Raw Data".as_ptr() as *const u8,
        },
    ],
);

// Miscellaneous tables
static mut acpi_ex_dump_common: __SlateAlign16<[acpi_exdump_info; 5]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 5]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 1u8,
            offset: 0u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 3u8,
            offset: core::mem::offset_of!(acpi_operand_object, common.reference_count)
                as u8,
            name: c"Reference Count".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, common.flags) as u8,
            name: c"Flags".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 14u8,
            offset: core::mem::offset_of!(acpi_operand_object, common.next_object) as u8,
            name: c"Object List".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_field_common: __SlateAlign16<[acpi_exdump_info; 7]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 7]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, common_field.field_flags)
                as u8,
            name: c"Field Flags".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, common_field.access_byte_width)
                as u8,
            name: c"Access Byte Width".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, common_field.bit_length)
                as u8,
            name: c"Bit Length".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 2u8,
            offset: core::mem::offset_of!(acpi_operand_object, common_field.start_field_bit_offset)
                as u8,
            name: c"Field Bit Offset".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 4u8,
            offset: core::mem::offset_of!(acpi_operand_object, common_field.base_byte_offset)
                as u8,
            name: c"Base Byte Offset".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_operand_object, common_field.node) as u8,
            name: c"Parent Node".as_ptr() as *const u8,
        },
    ],
);

static mut acpi_ex_dump_node: __SlateAlign16<[acpi_exdump_info; 7]> = __SlateAlign16(
    [
        acpi_exdump_info {
            opcode: 0u8,
            offset: ((core::mem::size_of::<[acpi_exdump_info; 7]>() as u64)
                / (core::mem::size_of::<acpi_exdump_info>() as u64)) as u8,
            name: core::ptr::null::<u8>(),
        },
        acpi_exdump_info {
            opcode: 3u8,
            offset: core::mem::offset_of!(acpi_namespace_node, flags) as u8,
            name: c"Flags".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 3u8,
            offset: core::mem::offset_of!(acpi_namespace_node, owner_id) as u8,
            name: c"Owner Id".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 14u8,
            offset: core::mem::offset_of!(acpi_namespace_node, object) as u8,
            name: c"Object List".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_namespace_node, parent) as u8,
            name: c"Parent".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_namespace_node, child) as u8,
            name: c"Child".as_ptr() as *const u8,
        },
        acpi_exdump_info {
            opcode: 17u8,
            offset: core::mem::offset_of!(acpi_namespace_node, peer) as u8,
            name: c"Peer".as_ptr() as *const u8,
        },
    ],
);

// Dispatch table, indexed by object type
static mut acpi_ex_dump_info: __SlateAlign16<[*mut acpi_exdump_info; 30]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::addr_of_mut!(acpi_ex_dump_integer.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_string.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_buffer.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_package.0) as *mut acpi_exdump_info,
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::addr_of_mut!(acpi_ex_dump_device.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_event.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_method.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_mutex.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_region.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_power.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_processor.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_thermal.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_buffer_field.0)
                as *mut acpi_exdump_info,
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::addr_of_mut!(acpi_ex_dump_region_field.0)
                as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_bank_field.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_index_field.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_reference.0) as *mut acpi_exdump_info,
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::addr_of_mut!(acpi_ex_dump_notify.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_address_handler.0)
                as *mut acpi_exdump_info,
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::null_mut::<acpi_exdump_info>(),
            core::ptr::addr_of_mut!(acpi_ex_dump_extra.0) as *mut acpi_exdump_info,
            core::ptr::addr_of_mut!(acpi_ex_dump_data.0) as *mut acpi_exdump_info,
        ]
    },
);

// FUNCTION:    acpi_ex_dump_object
//
// PARAMETERS:  obj_desc            - Descriptor to dump
//              info                - Info table corresponding to this object
//                                    type
//
// RETURN:      None
//
// DESCRIPTION: Walk the info table for this object
fn acpi_ex_dump_object(
    obj_desc: *mut acpi_operand_object,
    mut info: *mut acpi_exdump_info,
) {
    let mut target: *mut u8 = core::ptr::null_mut();
    let mut name: *const u8 = core::ptr::null();
    let mut count: u8 = 0;
    let mut start: *mut acpi_operand_object = core::ptr::null_mut();
    let mut data: *mut acpi_operand_object = core::ptr::null_mut::<acpi_operand_object>();
    let mut next: *mut acpi_operand_object = core::ptr::null_mut();
    let mut node: *mut acpi_namespace_node = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(info) {
        unsafe {
            acpi_os_printf(
                c"ExDumpObject: Display not implemented for object type %s\n".as_ptr()
                    as *const u8,
                acpi_ut_get_object_type_name(obj_desc),
            )
        };
        return;
    }
    // First table entry must contain the table length (# of table entries)
    count = unsafe { (*info).offset };
    while count != 0 {
        if ::slate_support::opaque_is_null(obj_desc) {
            return;
        }
        target = unsafe { ACPI_ADD_PTR__2!(u8, obj_desc, (*info).offset) };
        name = unsafe { (*info).name };
        match unsafe { (*info).opcode as i32 } {
            0 => {}
            1 => {
                unsafe {
                    acpi_os_printf(
                        c"%20s : %2.2X [%s]\n".as_ptr() as *const u8,
                        c"Type".as_ptr() as *mut u8,
                        (*obj_desc).common.r#type as i32,
                        acpi_ut_get_object_type_name(obj_desc),
                    )
                };
            }
            2 => {
                unsafe {
                    acpi_os_printf(
                        c"%20s : %2.2X\n".as_ptr() as *const u8,
                        name,
                        *target as i32,
                    )
                };
            }
            3 => {
                unsafe {
                    acpi_os_printf(
                        c"%20s : %4.4X\n".as_ptr() as *const u8,
                        name,
                        ACPI_GET16!(target) as i32,
                    )
                };
            }
            4 => {
                unsafe {
                    acpi_os_printf(
                        c"%20s : %8.8X\n".as_ptr() as *const u8,
                        name,
                        ACPI_GET32!(target),
                    )
                };
            }
            5 => {
                unsafe {
                    acpi_os_printf(
                        c"%20s : %8.8X%8.8X\n".as_ptr() as *const u8,
                        c"Value".as_ptr() as *mut u8,
                        ACPI_HIDWORD!(*((target as u64) as *mut u64)),
                        ACPI_LODWORD__2!(*((target as u64) as *mut u64)),
                    )
                };
            }
            7 | 8 => {
                acpi_ex_out_pointer(
                    name,
                    unsafe { *((target as u64) as *mut *mut ()) as *const () },
                );
            }
            9 => {
                unsafe {
                    acpi_ut_print_string(
                        (*obj_desc).string.pointer,
                        ACPI_UINT8_MAX as u16,
                    )
                };
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            }
            10 => {
                unsafe {
                    ACPI_DUMP_BUFFER__2!(
                        (*obj_desc).buffer.pointer,
                        (*obj_desc).buffer.length
                    );
                }
            }
            11 => {
                unsafe {
                    acpi_os_printf(c"\nPackage Contents:\n".as_ptr() as *const u8)
                }; // Dump the package contents
                acpi_ex_dump_package_obj(obj_desc, 0u32, 0u32);
            }
            12 => {
                acpi_ex_dump_object(
                    obj_desc,
                    unsafe {
                        core::ptr::addr_of_mut!(acpi_ex_dump_field_common.0)
                            as *mut acpi_exdump_info
                    },
                );
            }
            13 => {
                acpi_ex_out_string(
                    c"Class Name".as_ptr() as *const u8,
                    unsafe { acpi_ut_get_reference_name(obj_desc) },
                );
                acpi_ex_dump_reference_obj(obj_desc);
            }
            14 => {
                start = unsafe {
                    *((target as u64) as *mut *mut ()) as *mut acpi_operand_object
                };
                next = start;
                unsafe {
                    acpi_os_printf(c"%20s : %p ".as_ptr() as *const u8, name, next)
                };
                if !::slate_support::opaque_is_null(next) {
                    unsafe {
                        acpi_os_printf(
                            c"%s (Type %2.2X)".as_ptr() as *const u8,
                            acpi_ut_get_object_type_name(next),
                            (*next).common.r#type as i32,
                        )
                    };
                    while !::slate_support::opaque_is_null(
                        unsafe { (*next).common.next_object },
                    ) {
                        if (unsafe { (*next).common.r#type as i32 })
                            == ACPI_TYPE_LOCAL_DATA
                            && ::slate_support::opaque_is_null(data) {
                            data = next;
                        }
                        next = unsafe { (*next).common.next_object };
                        unsafe {
                            acpi_os_printf(
                                c"->%p(%s %2.2X)".as_ptr() as *const u8,
                                next,
                                acpi_ut_get_object_type_name(next),
                                (*next).common.r#type as i32,
                            )
                        };
                        if next == start || next == data {
                            unsafe {
                                acpi_os_printf(
                                    c"\n**** Error: Object list appears to be circular linked"
                                        .as_ptr() as *const u8,
                                )
                            };
                            break;
                        }
                    }
                } else {
                    unsafe {
                        acpi_os_printf(c"- No attached objects".as_ptr() as *const u8)
                    };
                }
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            }
            15 => {
                start = unsafe {
                    *((target as u64) as *mut *mut ()) as *mut acpi_operand_object
                };
                next = start;
                unsafe {
                    acpi_os_printf(c"%20s : %p".as_ptr() as *const u8, name, next)
                };
                if !::slate_support::opaque_is_null(next) {
                    unsafe {
                        acpi_os_printf(
                            c"(%s %2.2X)".as_ptr() as *const u8,
                            acpi_ut_get_object_type_name(next),
                            (*next).address_space.space_id as i32,
                        )
                    };
                    while !::slate_support::opaque_is_null(
                        unsafe { (*next).address_space.next },
                    ) {
                        if (unsafe { (*next).common.r#type as i32 })
                            == ACPI_TYPE_LOCAL_DATA
                            && ::slate_support::opaque_is_null(data) {
                            data = next;
                        }
                        next = unsafe { (*next).address_space.next };
                        unsafe {
                            acpi_os_printf(
                                c"->%p(%s %2.2X)".as_ptr() as *const u8,
                                next,
                                acpi_ut_get_object_type_name(next),
                                (*next).address_space.space_id as i32,
                            )
                        };
                        if next == start || next == data {
                            unsafe {
                                acpi_os_printf(
                                    c"\n**** Error: Handler list appears to be circular linked"
                                        .as_ptr() as *const u8,
                                )
                            };
                            break;
                        }
                    }
                }
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            }
            16 => {
                start = unsafe {
                    *((target as u64) as *mut *mut ()) as *mut acpi_operand_object
                };
                next = start;
                unsafe {
                    acpi_os_printf(c"%20s : %p".as_ptr() as *const u8, name, next)
                };
                if !::slate_support::opaque_is_null(next) {
                    unsafe {
                        acpi_os_printf(
                            c"(%s %2.2X)".as_ptr() as *const u8,
                            acpi_ut_get_object_type_name(next),
                            (*next).common.r#type as i32,
                        )
                    };
                    while !::slate_support::opaque_is_null(
                        unsafe { (*next).region.next },
                    ) {
                        if (unsafe { (*next).common.r#type as i32 })
                            == ACPI_TYPE_LOCAL_DATA
                            && ::slate_support::opaque_is_null(data) {
                            data = next;
                        }
                        next = unsafe { (*next).region.next };
                        unsafe {
                            acpi_os_printf(
                                c"->%p(%s %2.2X)".as_ptr() as *const u8,
                                next,
                                acpi_ut_get_object_type_name(next),
                                (*next).common.r#type as i32,
                            )
                        };
                        if next == start || next == data {
                            unsafe {
                                acpi_os_printf(
                                    c"\n**** Error: Region list appears to be circular linked"
                                        .as_ptr() as *const u8,
                                )
                            };
                            break;
                        }
                    }
                }
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            }
            17 => {
                node = unsafe { *((target as u64) as *mut *mut acpi_namespace_node) };
                unsafe {
                    acpi_os_printf(c"%20s : %p".as_ptr() as *const u8, name, node)
                };
                if !::slate_support::opaque_is_null(node) {
                    unsafe {
                        acpi_os_printf(
                            c" [%4.4s]".as_ptr() as *const u8,
                            (*node).name.ascii.as_mut_ptr(),
                        )
                    };
                }
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            }
            _ => {
                unsafe {
                    acpi_os_printf(
                        c"**** Invalid table opcode [%X] ****\n".as_ptr() as *const u8,
                        (*info).opcode as i32,
                    )
                };
                return;
            }
        }
        info = info.wrapping_offset(1 as isize);
        count = (count as i32).wrapping_sub(1) as u8;
    }
}

// FUNCTION:    acpi_ex_dump_operand
//
// PARAMETERS:  *obj_desc       - Pointer to entry to be dumped
//              depth           - Current nesting depth
//
// RETURN:      None
//
// DESCRIPTION: Dump an operand object
#[unsafe(no_mangle)]
extern "C" fn acpi_ex_dump_operand(obj_desc: *mut acpi_operand_object, depth: u32) {
    let mut length: u32 = 0;
    let mut index: u32 = 0;
    // Check if debug output enabled
    if !ACPI_IS_DEBUG_ENABLED__2!(ACPI_LV_EXEC, _COMPONENT) {
        return;
    }
    if ::slate_support::opaque_is_null(obj_desc) {
        // This could be a null element of a package
        ACPI_DO_DEBUG_PRINT!(
            0x00000200i32 as u32,
            598i32,
            c"acpi_ex_dump_operand".as_ptr() as *mut u8,
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            0x00000080i32,
            c"Null Object Descriptor\n".as_ptr() as *mut u8
        );
        return;
    }
    if (ACPI_GET_DESCRIPTOR_TYPE!(obj_desc) as i32) == ACPI_DESC_TYPE_NAMED {
        ACPI_DEBUG_PRINT!(
            0x00000200i32 as u32,
            0x00000080i32,
            603i32,
            c"acpi_ex_dump_operand".as_ptr() as *mut u8,
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            c"%p Namespace Node: ".as_ptr() as *mut u8,
            obj_desc
        );
        ACPI_DUMP_ENTRY!(obj_desc, ACPI_LV_EXEC);
        return;
    }
    if (ACPI_GET_DESCRIPTOR_TYPE!(obj_desc) as i32) != ACPI_DESC_TYPE_OPERAND {
        unsafe {
            ACPI_DEBUG_PRINT__2!(
                0x00000200i32 as u32,
                0x00000080i32,
                610i32,
                c"acpi_ex_dump_operand".as_ptr() as *mut u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                c"%p is not a node or operand object: [%s]\n".as_ptr() as *mut u8,
                obj_desc,
                acpi_ut_get_descriptor_name(obj_desc as *mut ())
            );
        }
        ACPI_DUMP_BUFFER__4!(
            obj_desc,
            core::mem::size_of::<acpi_operand_object>() as u64
        );
        return;
    }
    // obj_desc is a valid object
    if depth > 0 {
        unsafe {
            ACPI_DEBUG_PRINT__5!(
                0x00000200i32 as u32,
                0x00000080i32,
                621i32,
                c"acpi_ex_dump_operand".as_ptr() as *mut u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                c"%*s[%u] %p Refs=%u ".as_ptr() as *mut u8,
                depth,
                c" ".as_ptr() as *mut u8,
                depth,
                obj_desc,
                (*obj_desc).common.reference_count as i32
            );
        }
    } else {
        unsafe {
            ACPI_DEBUG_PRINT__2!(
                0x00000200i32 as u32,
                0x00000080i32,
                625i32,
                c"acpi_ex_dump_operand".as_ptr() as *mut u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                c"%p Refs=%u ".as_ptr() as *mut u8,
                obj_desc,
                (*obj_desc).common.reference_count as i32
            );
        }
    }
    // Decode object type
    match unsafe { (*obj_desc).common.r#type as i32 } {
        0x14 => {
            unsafe {
                acpi_os_printf(
                    c"Reference: [%s] ".as_ptr() as *const u8,
                    acpi_ut_get_reference_name(obj_desc),
                )
            };
            match unsafe { (*obj_desc).reference.class as i32 } {
                6 => {
                    unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
                }
                3 => {
                    unsafe {
                        acpi_os_printf(
                            c"%p\n".as_ptr() as *const u8,
                            (*obj_desc).reference.object,
                        )
                    };
                }
                4 => {
                    unsafe {
                        acpi_os_printf(
                            c"Table Index %X\n".as_ptr() as *const u8,
                            (*obj_desc).reference.value,
                        )
                    };
                }
                2 => {
                    unsafe {
                        acpi_os_printf(
                            c"%p [%s]\n".as_ptr() as *const u8,
                            (*obj_desc).reference.object,
                            acpi_ut_get_type_name(
                                (*((*obj_desc).reference.object
                                    as *mut acpi_operand_object)).common.r#type as u32,
                            ),
                        )
                    };
                }
                5 => {
                    unsafe {
                        acpi_ut_repair_name(
                            (*(*obj_desc).reference.node).name.ascii.as_mut_ptr(),
                        )
                    };
                    unsafe {
                        acpi_os_printf(
                            c"- [%4.4s] (Node %p)\n".as_ptr() as *const u8,
                            (*(*obj_desc).reference.node).name.ascii.as_mut_ptr(),
                            (*obj_desc).reference.node,
                        )
                    };
                }
                0 | 1 => {
                    unsafe {
                        acpi_os_printf(
                            c"%X\n".as_ptr() as *const u8,
                            (*obj_desc).reference.value,
                        )
                    };
                }
                _ => {
                    unsafe {
                        acpi_os_printf(
                            c"%2.2X\n".as_ptr() as *const u8,
                            (*obj_desc).reference.class as i32,
                        )
                    }; // Unknown reference class
                }
            }
        }
        0x03 => {
            unsafe {
                acpi_os_printf(
                    c"Buffer length %.2X @ %p\n".as_ptr() as *const u8,
                    (*obj_desc).buffer.length,
                    (*obj_desc).buffer.pointer,
                )
            };
            // Debug only -- dump the buffer contents
            if !::slate_support::opaque_is_null(unsafe { (*obj_desc).buffer.pointer }) {
                length = unsafe { (*obj_desc).buffer.length };
                if length > 128 {
                    length = 128;
                }
                unsafe {
                    acpi_os_printf(
                        c"Buffer Contents: (displaying length 0x%.2X)\n".as_ptr()
                            as *const u8,
                        length,
                    )
                };
                unsafe {
                    ACPI_DUMP_BUFFER__2!((*obj_desc).buffer.pointer, length);
                }
            }
        }
        0x01 => {
            unsafe {
                acpi_os_printf(
                    c"Integer %8.8X%8.8X\n".as_ptr() as *const u8,
                    ACPI_HIDWORD!((*obj_desc).integer.value),
                    ACPI_LODWORD__2!((*obj_desc).integer.value),
                )
            };
        }
        0x04 => {
            unsafe {
                acpi_os_printf(
                    c"Package [Len %X] ElementArray %p\n".as_ptr() as *const u8,
                    (*obj_desc).package.count,
                    (*obj_desc).package.elements,
                )
            };
            // If elements exist, package element pointer is valid,
            // and debug_level exceeds 1, dump package's elements.
            if (unsafe { (*obj_desc).package.count }) != 0
                && !::slate_support::opaque_is_null(
                    unsafe { (*obj_desc).package.elements },
                ) && (unsafe { acpi_dbg_level }) > 1 {
                index = 0;
                while index < unsafe { (*obj_desc).package.count } {
                    acpi_ex_dump_operand(
                        unsafe {
                            *(*obj_desc).package.elements.wrapping_offset(index as isize)
                        },
                        depth.wrapping_add(1),
                    );
                    index = index.wrapping_add(1);
                }
            }
        }
        0x0a => {
            unsafe {
                acpi_os_printf(
                    c"Region %s (%X)".as_ptr() as *const u8,
                    acpi_ut_get_region_name((*obj_desc).region.space_id),
                    (*obj_desc).region.space_id as i32,
                )
            };
            // If the address and length have not been evaluated,
            // don't print them.
            if (unsafe { (*obj_desc).region.flags as i32 }) & AOPOBJ_DATA_VALID == 0 {
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            } else {
                unsafe {
                    acpi_os_printf(
                        c" base %8.8X%8.8X Length %X\n".as_ptr() as *const u8,
                        ACPI_HIDWORD!((*obj_desc).region.address),
                        ACPI_LODWORD!((*obj_desc).region.address),
                        (*obj_desc).region.length,
                    )
                };
            }
        }
        0x02 => {
            unsafe {
                acpi_os_printf(
                    c"String length %X @ %p ".as_ptr() as *const u8,
                    (*obj_desc).string.length,
                    (*obj_desc).string.pointer,
                )
            };
            unsafe {
                acpi_ut_print_string((*obj_desc).string.pointer, ACPI_UINT8_MAX as u16)
            };
            unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
        }
        0x12 => {
            unsafe { acpi_os_printf(c"BankField\n".as_ptr() as *const u8) };
        }
        0x11 => {
            unsafe {
                acpi_os_printf(
                    c"RegionField: Bits=%X AccWidth=%X Lock=%X Update=%X at byte=%X bit=%X of below:\n"
                        .as_ptr() as *const u8,
                    (*obj_desc).field.bit_length,
                    (*obj_desc).field.access_byte_width as i32,
                    ((*obj_desc).field.field_flags as i32) & AML_FIELD_LOCK_RULE_MASK,
                    ((*obj_desc).field.field_flags as i32) & AML_FIELD_UPDATE_RULE_MASK,
                    (*obj_desc).field.base_byte_offset,
                    (*obj_desc).field.start_field_bit_offset as i32,
                )
            };
            acpi_ex_dump_operand(
                unsafe { (*obj_desc).field.region_obj },
                depth.wrapping_add(1),
            );
        }
        0x13 => {
            unsafe { acpi_os_printf(c"IndexField\n".as_ptr() as *const u8) };
        }
        0x0e => {
            unsafe {
                acpi_os_printf(
                    c"BufferField: %X bits at byte %X bit %X of\n".as_ptr() as *const u8,
                    (*obj_desc).buffer_field.bit_length,
                    (*obj_desc).buffer_field.base_byte_offset,
                    (*obj_desc).buffer_field.start_field_bit_offset as i32,
                )
            };
            if ::slate_support::opaque_is_null(
                unsafe { (*obj_desc).buffer_field.buffer_obj },
            ) {
                ACPI_DO_DEBUG_PRINT!(
                    0x00000200i32 as u32,
                    799i32,
                    c"acpi_ex_dump_operand".as_ptr() as *mut u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000080i32,
                    c"*NULL*\n".as_ptr() as *mut u8
                );
            } else {
                if (unsafe {
                    (*(*obj_desc).buffer_field.buffer_obj).common.r#type as i32
                }) != ACPI_TYPE_BUFFER {
                    unsafe { acpi_os_printf(c"*not a Buffer*\n".as_ptr() as *const u8) };
                } else {
                    acpi_ex_dump_operand(
                        unsafe { (*obj_desc).buffer_field.buffer_obj },
                        depth.wrapping_add(1),
                    );
                }
            }
        }
        0x07 => {
            unsafe { acpi_os_printf(c"Event\n".as_ptr() as *const u8) };
        }
        0x08 => {
            unsafe {
                acpi_os_printf(
                    c"Method(%X) @ %p:%X\n".as_ptr() as *const u8,
                    (*obj_desc).method.param_count as i32,
                    (*obj_desc).method.aml_start,
                    (*obj_desc).method.aml_length,
                )
            };
        }
        0x09 => {
            unsafe { acpi_os_printf(c"Mutex\n".as_ptr() as *const u8) };
        }
        0x06 => {
            unsafe { acpi_os_printf(c"Device\n".as_ptr() as *const u8) };
        }
        0x0b => {
            unsafe { acpi_os_printf(c"Power\n".as_ptr() as *const u8) };
        }
        0x0c => {
            unsafe { acpi_os_printf(c"Processor\n".as_ptr() as *const u8) };
        }
        0x0d => {
            unsafe { acpi_os_printf(c"Thermal\n".as_ptr() as *const u8) };
        }
        _ => {
            unsafe {
                acpi_os_printf(
                    c"Unknown Type %X\n".as_ptr() as *const u8,
                    (*obj_desc).common.r#type as i32,
                )
            }; // Unknown Type
        }
    }
    return;
}

// FUNCTION:    acpi_ex_dump_operands
//
// PARAMETERS:  operands            - A list of Operand objects
// 		opcode_name	    - AML opcode name
// 		num_operands	    - Operand count for this opcode
//
// DESCRIPTION: Dump the operands associated with the opcode
#[unsafe(no_mangle)]
extern "C" fn acpi_ex_dump_operands(
    mut operands: *mut *mut acpi_operand_object,
    mut opcode_name: *const u8,
    mut num_operands: u32,
) {
    ACPI_FUNCTION_TRACE__172!();
    if ::slate_support::opaque_is_null(opcode_name) {
        opcode_name = c"UNKNOWN".as_ptr() as *const u8;
    }
    ACPI_DEBUG_PRINT__2!(
        0x00000200i32 as u32,
        0x00000080i32,
        880i32,
        c"acpi_ex_dump_operands".as_ptr() as *mut u8,
        core::ptr::addr_of!(_acpi_module_name) as *const u8,
        c"**** Start operand dump for opcode [%s], %u operands\n".as_ptr() as *mut u8,
        opcode_name,
        num_operands
    );
    if num_operands == 0 {
        num_operands = 1;
    }
    // Dump the individual operands
    while num_operands != 0 {
        acpi_ex_dump_operand(unsafe { *operands }, 0u32);
        operands = operands.wrapping_offset(1 as isize);
        num_operands = num_operands.wrapping_sub(1);
    }
    ACPI_DEBUG_PRINT!(
        0x00000200i32 as u32,
        0x00000080i32,
        896i32,
        c"acpi_ex_dump_operands".as_ptr() as *mut u8,
        core::ptr::addr_of!(_acpi_module_name) as *const u8,
        c"**** End operand dump for [%s]\n".as_ptr() as *mut u8,
        opcode_name
    );
    unsafe {
        acpi_ut_exit(
            898u32,
            c"acpi_ex_dump_operands".as_ptr() as *const u8,
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            0x00000080u32,
        )
    };
    return;
}

// FUNCTION:    acpi_ex_out* functions
//
// PARAMETERS:  title               - Descriptive text
//              value               - Value to be displayed
//
// DESCRIPTION: Object dump output formatting functions. These functions
//              reduce the number of format strings required and keeps them
//              all in one place for easy modification.
/// The following routines are used for debug output only
///
/// Local prototypes
fn acpi_ex_out_string(title: *const u8, value: *const u8) {
    unsafe { acpi_os_printf(c"%20s : %s\n".as_ptr() as *const u8, title, value) };
}

fn acpi_ex_out_pointer(title: *const u8, value: *const ()) {
    unsafe { acpi_os_printf(c"%20s : %p\n".as_ptr() as *const u8, title, value) };
}

// FUNCTION:    acpi_ex_dump_namespace_node
//
// PARAMETERS:  node                - Descriptor to dump
//              flags               - Force display if TRUE
//
// DESCRIPTION: Dumps the members of the given.Node
#[unsafe(no_mangle)]
extern "C" fn acpi_ex_dump_namespace_node(node: *mut acpi_namespace_node, flags: u32) {
    ACPI_FUNCTION_ENTRY!();
    if flags == 0 {
        // Check if debug output enabled
        if !ACPI_IS_DEBUG_ENABLED__2!(ACPI_LV_OBJECTS, _COMPONENT) {
            return;
        }
    }
    unsafe {
        acpi_os_printf(
            c"%20s : %4.4s\n".as_ptr() as *const u8,
            c"Name".as_ptr() as *mut u8,
            acpi_ut_get_node_name(node as *mut ()),
        )
    };
    unsafe {
        acpi_os_printf(
            c"%20s : %2.2X [%s]\n".as_ptr() as *const u8,
            c"Type".as_ptr() as *mut u8,
            (*node).r#type as i32,
            acpi_ut_get_type_name((*node).r#type as u32),
        )
    };
    acpi_ex_dump_object(
        ACPI_CAST_PTR!(acpi_operand_object, node),
        unsafe { core::ptr::addr_of_mut!(acpi_ex_dump_node.0) as *mut acpi_exdump_info },
    );
}

// FUNCTION:    acpi_ex_dump_reference_obj
//
// PARAMETERS:  object              - Descriptor to dump
//
// DESCRIPTION: Dumps a reference object
fn acpi_ex_dump_reference_obj(obj_desc: *mut acpi_operand_object) {
    let mut ret_buf: acpi_buffer = acpi_buffer::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ret_buf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut status: u32 = 0;
    ret_buf.length = ACPI_ALLOCATE_LOCAL_BUFFER!();
    if (unsafe { (*obj_desc).reference.class as i32 }) == (ACPI_REFCLASS_NAME as i32) {
        unsafe {
            acpi_os_printf(c" %p ".as_ptr() as *const u8, (*obj_desc).reference.node)
        };
        status = unsafe {
            acpi_ns_handle_to_pathname(
                (*obj_desc).reference.node as *mut (),
                core::ptr::addr_of_mut!(ret_buf),
                true as u8,
            )
        };
        if ACPI_FAILURE!(status) != 0 {
            unsafe {
                acpi_os_printf(
                    c" Could not convert name to pathname: %s\n".as_ptr() as *const u8,
                    acpi_format_exception(status),
                )
            };
        } else {
            unsafe {
                acpi_os_printf(
                    c"%s: %s\n".as_ptr() as *const u8,
                    acpi_ut_get_type_name((*(*obj_desc).reference.node).r#type as u32),
                    ret_buf.pointer as *mut u8,
                )
            };
            ACPI_FREE__2!(ret_buf.pointer);
        }
    } else {
        if !::slate_support::opaque_is_null(unsafe { (*obj_desc).reference.object }) {
            if (ACPI_GET_DESCRIPTOR_TYPE!(obj_desc) as i32) == ACPI_DESC_TYPE_OPERAND {
                unsafe {
                    acpi_os_printf(
                        c"%22s %p".as_ptr() as *const u8,
                        c"Target :".as_ptr() as *mut u8,
                        (*obj_desc).reference.object,
                    )
                };
                if (unsafe { (*obj_desc).reference.class as i32 })
                    == (ACPI_REFCLASS_TABLE as i32) {
                    unsafe {
                        acpi_os_printf(
                            c" Table Index: %X\n".as_ptr() as *const u8,
                            (*obj_desc).reference.value,
                        )
                    };
                } else {
                    unsafe {
                        acpi_os_printf(
                            c" [%s]\n".as_ptr() as *const u8,
                            acpi_ut_get_type_name(
                                (*((*obj_desc).reference.object
                                    as *mut acpi_operand_object)).common.r#type as u32,
                            ),
                        )
                    };
                }
            } else {
                unsafe {
                    acpi_os_printf(
                        c" Target: %p\n".as_ptr() as *const u8,
                        (*obj_desc).reference.object,
                    )
                };
            }
        }
    }
}

// FUNCTION:    acpi_ex_dump_package_obj
//
// PARAMETERS:  obj_desc            - Descriptor to dump
//              level               - Indentation Level
//              index               - Package index for this object
//
// DESCRIPTION: Dumps the elements of the package
fn acpi_ex_dump_package_obj(obj_desc: *mut acpi_operand_object, level: u32, index: u32) {
    let mut i: u32 = 0;
    // Indentation and index output
    if level > 0 {
        i = 0;
        while i < level {
            unsafe { acpi_os_printf(c" ".as_ptr() as *const u8) };
            i = i.wrapping_add(1);
        }
        unsafe { acpi_os_printf(c"[%.2d] ".as_ptr() as *const u8, index) };
    }
    unsafe { acpi_os_printf(c"%p ".as_ptr() as *const u8, obj_desc) };
    // Null package elements are allowed
    if ::slate_support::opaque_is_null(obj_desc) {
        unsafe { acpi_os_printf(c"[Null Object]\n".as_ptr() as *const u8) };
        return;
    }
    // Packages may only contain a few object types
    match unsafe { (*obj_desc).common.r#type as i32 } {
        0x01 => {
            unsafe {
                acpi_os_printf(
                    c"[Integer] = %8.8X%8.8X\n".as_ptr() as *const u8,
                    ACPI_HIDWORD!((*obj_desc).integer.value),
                    ACPI_LODWORD__2!((*obj_desc).integer.value),
                )
            };
        }
        0x02 => {
            unsafe { acpi_os_printf(c"[String] Value: ".as_ptr() as *const u8) };
            unsafe {
                acpi_ut_print_string((*obj_desc).string.pointer, ACPI_UINT8_MAX as u16)
            };
            unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
        }
        0x03 => {
            unsafe {
                acpi_os_printf(
                    c"[Buffer] Length %.2X = ".as_ptr() as *const u8,
                    (*obj_desc).buffer.length,
                )
            };
            if (unsafe { (*obj_desc).buffer.length }) != 0 {
                unsafe {
                    acpi_ut_debug_dump_buffer(
                        ACPI_CAST_PTR!(u8, (*obj_desc).buffer.pointer),
                        (*obj_desc).buffer.length,
                        DB_DWORD_DISPLAY as u32,
                        _COMPONENT as u32,
                    )
                };
            } else {
                unsafe { acpi_os_printf(c"\n".as_ptr() as *const u8) };
            }
        }
        0x04 => {
            unsafe {
                acpi_os_printf(
                    c"[Package] Contains %u Elements:\n".as_ptr() as *const u8,
                    (*obj_desc).package.count,
                )
            };
            i = 0;
            while i < unsafe { (*obj_desc).package.count } {
                acpi_ex_dump_package_obj(
                    unsafe { *(*obj_desc).package.elements.wrapping_offset(i as isize) },
                    level.wrapping_add(1),
                    i,
                );
                i = i.wrapping_add(1);
            }
        }
        0x14 => {
            unsafe {
                acpi_os_printf(
                    c"[Object Reference] Class [%s]".as_ptr() as *const u8,
                    acpi_ut_get_reference_name(obj_desc),
                )
            };
            acpi_ex_dump_reference_obj(obj_desc);
        }
        _ => {
            unsafe {
                acpi_os_printf(
                    c"[%s] Type: %2.2X\n".as_ptr() as *const u8,
                    acpi_ut_get_type_name((*obj_desc).common.r#type as u32),
                    (*obj_desc).common.r#type as i32,
                )
            };
        }
    }
}

// FUNCTION:    acpi_ex_dump_object_descriptor
//
// PARAMETERS:  obj_desc            - Descriptor to dump
//              flags               - Force display if TRUE
//
// DESCRIPTION: Dumps the members of the object descriptor given.
#[unsafe(no_mangle)]
extern "C" fn acpi_ex_dump_object_descriptor(
    mut obj_desc: *mut acpi_operand_object,
    flags: u32,
) {
    ACPI_FUNCTION_TRACE__188!();
    if ::slate_support::opaque_is_null(obj_desc) {
        unsafe {
            acpi_ut_exit(
                1129u32,
                c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000080u32,
            )
        };
        return;
    }
    if flags == 0 {
        // Check if debug output enabled
        if !ACPI_IS_DEBUG_ENABLED__2!(ACPI_LV_OBJECTS, _COMPONENT) {
            unsafe {
                acpi_ut_exit(
                    1137u32,
                    c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000080u32,
                )
            };
            return;
        }
    }
    if (ACPI_GET_DESCRIPTOR_TYPE!(obj_desc) as i32) == ACPI_DESC_TYPE_NAMED {
        acpi_ex_dump_namespace_node(obj_desc as *mut acpi_namespace_node, flags);
        obj_desc = unsafe { (*(obj_desc as *mut acpi_namespace_node)).object };
        if ::slate_support::opaque_is_null(obj_desc) {
            unsafe {
                acpi_ut_exit(
                    1147u32,
                    c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000080u32,
                )
            };
            return;
        }
        unsafe {
            acpi_os_printf(c"\nAttached Object %p".as_ptr() as *const u8, obj_desc)
        };
        if (ACPI_GET_DESCRIPTOR_TYPE!(obj_desc) as i32) == ACPI_DESC_TYPE_NAMED {
            unsafe { acpi_os_printf(c" - Namespace Node".as_ptr() as *const u8) };
        }
        unsafe { acpi_os_printf(c":\n".as_ptr() as *const u8) };
    } else {
        if (ACPI_GET_DESCRIPTOR_TYPE!(obj_desc) as i32) != ACPI_DESC_TYPE_OPERAND {
            unsafe {
                acpi_os_printf(
                    c"%p is not an ACPI operand object: [%s]\n".as_ptr() as *const u8,
                    obj_desc,
                    acpi_ut_get_descriptor_name(obj_desc as *mut ()),
                )
            };
            unsafe {
                acpi_ut_exit(
                    1162u32,
                    c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000080u32,
                )
            };
            return;
        }
        // Validate the object type
        if (unsafe { (*obj_desc).common.r#type as i32 }) > ACPI_TYPE_LOCAL_MAX {
            unsafe {
                acpi_os_printf(
                    c"Not a known object type: %2.2X\n".as_ptr() as *const u8,
                    (*obj_desc).common.r#type as i32,
                )
            };
            unsafe {
                acpi_ut_exit(
                    1170u32,
                    c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000080u32,
                )
            };
            return;
        }
    }
    if ::slate_support::opaque_is_null(obj_desc) {
        unsafe {
            acpi_ut_exit(
                1176u32,
                c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000080u32,
            )
        };
        return;
    }
    // Common Fields
    acpi_ex_dump_object(
        obj_desc,
        unsafe {
            core::ptr::addr_of_mut!(acpi_ex_dump_common.0) as *mut acpi_exdump_info
        },
    );
    // Object-specific fields
    acpi_ex_dump_object(
        obj_desc,
        unsafe { acpi_ex_dump_info.0[(*obj_desc).common.r#type as usize] },
    );
    if (unsafe { (*obj_desc).common.r#type as i32 }) == ACPI_TYPE_REGION {
        obj_desc = unsafe { (*obj_desc).common.next_object };
        if (unsafe { (*obj_desc).common.r#type as i32 }) > ACPI_TYPE_LOCAL_MAX {
            unsafe {
                acpi_os_printf(
                    c"Secondary object is not a known object type: %2.2X\n".as_ptr()
                        as *const u8,
                    (*obj_desc).common.r#type as i32,
                )
            };
            unsafe {
                acpi_ut_exit(
                    1194u32,
                    c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000080u32,
                )
            };
            return;
        }
        unsafe {
            acpi_os_printf(
                c"\nExtra attached Object (%p):\n".as_ptr() as *const u8,
                obj_desc,
            )
        };
        acpi_ex_dump_object(
            obj_desc,
            unsafe { acpi_ex_dump_info.0[(*obj_desc).common.r#type as usize] },
        );
    }
    unsafe {
        acpi_ut_exit(
            1202u32,
            c"acpi_ex_dump_object_descriptor".as_ptr() as *const u8,
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            0x00000080u32,
        )
    };
    return;
}
