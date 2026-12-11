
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
//! Module Name: nspredef - Validation of ACPI predefined methods and objects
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
// Fixed by ACPI spec
// Byte/Word/Dword/Zero/One/Ones
// Arg#, Local#, Name, Debug, ref_of, Index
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
const ACPI_DESC_TYPE_NAMED: i32 = 0x0fi32;

macro_rules! ACPI_FAILURE {
    ($a:expr) => {
        $a
    };
}

macro_rules! ACPI_FUNCTION_TRACE__203 {
    () => {
        unsafe {
            acpi_ut_trace(
                74u32,
                c"acpi_ns_check_return_value".as_ptr() as *const u8,
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                0x00000010u32,
            )
        };
    };
}

macro_rules! ACPI_GET_DESCRIPTOR_TYPE {
    ($d:expr) => {
        unsafe { (*((($d) as *mut ()) as *mut acpi_descriptor)).common.descriptor_type }
    };
}

const ACPI_NOT_PACKAGE_ELEMENT: u32 = !(0i32 as u32);

const ACPI_OBJECT_REPAIRED: i32 = 1i32;

const ACPI_RTYPE_ALL: i32 = 0x3fi32;

const ACPI_RTYPE_ANY: i32 = 0x00i32;

const ACPI_RTYPE_BUFFER: i32 = 0x08i32;

const ACPI_RTYPE_INTEGER: i32 = 0x02i32;

const ACPI_RTYPE_NONE: i32 = 0x01i32;

const ACPI_RTYPE_PACKAGE: i32 = 0x10i32;

const ACPI_RTYPE_REFERENCE: i32 = 0x20i32;

const ACPI_RTYPE_STRING: i32 = 0x04i32;

/// Success is always zero, failure is non-zero
macro_rules! ACPI_SUCCESS {
    ($a:expr) => {
        !(($a) != 0)
    };
}

macro_rules! ACPI_TRACE_EXIT__56 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    80u32,
                    c"acpi_ns_check_return_value".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000010u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__436 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    88u32,
                    c"acpi_ns_check_return_value".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000010u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__493 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    168u32,
                    c"acpi_ns_check_return_value".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000010u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

macro_rules! ACPI_TRACE_EXIT__531 {
    ($type:ty, $param:expr) => {
        {
            let _param: $type = ($param) as $type;
            unsafe {
                acpi_ut_status_exit(
                    107u32,
                    c"acpi_ns_check_return_value".as_ptr() as *const u8,
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    0x00000010u32,
                    _param,
                )
            };
            return _param;
        }
    };
}

const ACPI_TYPE_PACKAGE: i32 = 0x04i32;

macro_rules! ACPI_WARN_PREDEFINED {
    ($plist__0:expr, $plist__1:expr, $plist__2:expr, $plist__3:expr, $plist__4:expr $(, $plist:expr)*) => {
        unsafe {
            acpi_ut_predefined_warning(
                $plist__0,
                ($plist__1) as u32,
                $plist__2,
                $plist__3,
                ($plist__4) as *const u8,
                $($plist,)*
            )
        };
    };
}

macro_rules! AE_AML_OPERAND_TYPE {
    () => {
        EXCEP_AML!(0x0003i32)
    };
}

macro_rules! AE_AML_OPERAND_VALUE {
    () => {
        EXCEP_AML!(0x0004i32)
    };
}

/// Internal exceptions used for control
macro_rules! AE_CTRL_RETURN_VALUE {
    () => {
        EXCEP_CTL!(0x0001i32)
    };
}

const AE_OK: u32 = 0x0000i32 as u32;

const ANOBJ_EVALUATED: i32 = 0x20i32;

macro_rules! EXCEP_AML {
    ($code:expr) => {
        (($code) | 0x3000) as u32
    };
}

macro_rules! EXCEP_CTL {
    ($code:expr) => {
        (($code) | 0x4000) as u32
    };
}

macro_rules! return_ACPI_STATUS__56 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__436!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__578 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__493!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__730 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__531!(u32, $status);
        }
    };
}

macro_rules! return_ACPI_STATUS__1095 {
    ($status:expr) => {
        {
            ACPI_TRACE_EXIT__56!(u32, $status);
        }
    };
}

unsafe extern "C" {
    static mut acpi_gbl_disable_auto_repair: u8;
    fn acpi_ut_get_type_name(arg0: u32) -> *const u8;
    fn acpi_ut_get_reference_name(arg0: *mut acpi_operand_object) -> *const u8;
    fn acpi_ut_get_object_type_name(arg0: *mut acpi_operand_object) -> *const u8;
    fn acpi_ut_trace(arg0: u32, arg1: *const u8, arg2: *const u8, arg3: u32);
    fn acpi_ut_status_exit(
        arg0: u32,
        arg1: *const u8,
        arg2: *const u8,
        arg3: u32,
        arg4: u32,
    );
    fn acpi_ut_get_expected_return_types(arg0: *mut u8, arg1: u32);
    fn acpi_ut_predefined_warning(
        arg0: *const u8,
        arg1: u32,
        arg2: *mut u8,
        arg3: u16,
        arg4: *const u8,
        ...
    );
    fn acpi_ns_check_package(
        arg0: *mut acpi_evaluate_info,
        arg1: *mut *mut acpi_operand_object,
    ) -> u32;
    fn acpi_ns_simple_repair(
        arg0: *mut acpi_evaluate_info,
        arg1: u32,
        arg2: u32,
        arg3: *mut *mut acpi_operand_object,
    ) -> u32;
    fn acpi_ns_complex_repairs(
        arg0: *mut acpi_evaluate_info,
        arg1: *mut acpi_namespace_node,
        arg2: u32,
        arg3: *mut *mut acpi_operand_object,
    ) -> u32;
}

/// Optional: only supported since gcc >= 15, clang >= 19
///
///   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
/// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct acpi_name_info {
    name: [u8; 4],
    argument_list: u16,
    expected_btypes: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct acpi_package_info {
    r#type: u8,
    object_type1: u8,
    count1: u8,
    object_type2: u8,
    count2: u8,
    reserved: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_package_info2 {
    r#type: u8,
    count: u8,
    object_type: [u8; 4],
    reserved: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct acpi_package_info3 {
    r#type: u8,
    count: u8,
    object_type: [u8; 2],
    tail_object_type: u8,
    reserved: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct acpi_package_info4 {
    r#type: u8,
    object_type1: u8,
    count1: u8,
    sub_object_types: u8,
    pkg_count: u8,
    reserved: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union acpi_predefined_info {
    info: acpi_name_info,
    ret_info: acpi_package_info,
    ret_info2: acpi_package_info2,
    ret_info3: acpi_package_info3,
    ret_info4: acpi_package_info4,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct acpi_evaluate_info {
    prefix_node: *mut acpi_namespace_node,
    relative_pathname: *const u8,
    parameters: *mut *mut acpi_operand_object,
    node: *mut acpi_namespace_node,
    obj_desc: *mut acpi_operand_object,
    full_pathname: *mut u8,
    predefined: *const acpi_predefined_info,
    return_object: *mut acpi_operand_object,
    parent_package: *mut acpi_operand_object,
    return_flags: u32,
    return_btype: u32,
    param_count: u16,
    node_flags: u16,
    pass_number: u8,
    return_object_type: u8,
    flags: u8,
}

const ACPI_REFCLASS_NAME: u32 = 5;

const ACPI_PTYPE1_FIXED: u32 = 1;

const ACPI_PTYPE1_VAR: u32 = 2;

const ACPI_PTYPE1_OPTION: u32 = 3;

const ACPI_PTYPE2: u32 = 4;

const ACPI_PTYPE2_COUNT: u32 = 5;

const ACPI_PTYPE2_PKG_COUNT: u32 = 6;

const ACPI_PTYPE2_FIXED: u32 = 7;

const ACPI_PTYPE2_MIN: u32 = 8;

const ACPI_PTYPE2_REV_FIXED: u32 = 9;

const ACPI_PTYPE2_FIX_VAR: u32 = 10;

const ACPI_PTYPE2_VAR_VAR: u32 = 11;

const ACPI_PTYPE2_UUID_PAIR: u32 = 12;

const ACPI_PTYPE_CUSTOM: u32 = 13;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[unsafe(no_mangle)]
static acpi_gbl_predefined_methods: __SlateAlign16<[acpi_predefined_info; 341]> = __SlateAlign16(
    [
        {
            let mut __t0: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t0.info = acpi_name_info {
                name: *b"_AC0",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t0
        },
        {
            let mut __t1: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t1.info = acpi_name_info {
                name: *b"_AC1",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t1
        },
        {
            let mut __t2: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t2.info = acpi_name_info {
                name: *b"_AC2",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t2
        },
        {
            let mut __t3: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t3.info = acpi_name_info {
                name: *b"_AC3",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t3
        },
        {
            let mut __t4: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t4.info = acpi_name_info {
                name: *b"_AC4",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t4
        },
        {
            let mut __t5: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t5.info = acpi_name_info {
                name: *b"_AC5",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t5
        },
        {
            let mut __t6: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t6.info = acpi_name_info {
                name: *b"_AC6",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t6
        },
        {
            let mut __t7: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t7.info = acpi_name_info {
                name: *b"_AC7",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t7
        },
        {
            let mut __t8: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t8.info = acpi_name_info {
                name: *b"_AC8",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t8
        },
        {
            let mut __t9: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t9.info = acpi_name_info {
                name: *b"_AC9",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t9
        },
        {
            let mut __t10: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t10.info = acpi_name_info {
                name: *b"_ADR",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t10
        },
        {
            let mut __t11: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t11.info = acpi_name_info {
                name: *b"_AEI",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t11
        },
        {
            let mut __t12: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t12.info = acpi_name_info {
                name: *b"_AL0",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t12
        },
        {
            let mut __t13: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t13.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t13
        },
        {
            let mut __t14: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t14.info = acpi_name_info {
                name: *b"_AL1",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t14
        },
        {
            let mut __t15: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t15.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t15
        },
        {
            let mut __t16: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t16.info = acpi_name_info {
                name: *b"_AL2",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t16
        },
        {
            let mut __t17: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t17.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t17
        },
        {
            let mut __t18: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t18.info = acpi_name_info {
                name: *b"_AL3",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t18
        },
        {
            let mut __t19: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t19.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t19
        },
        {
            let mut __t20: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t20.info = acpi_name_info {
                name: *b"_AL4",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t20
        },
        {
            let mut __t21: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t21.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t21
        },
        {
            let mut __t22: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t22.info = acpi_name_info {
                name: *b"_AL5",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t22
        },
        {
            let mut __t23: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t23.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t23
        },
        {
            let mut __t24: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t24.info = acpi_name_info {
                name: *b"_AL6",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t24
        },
        {
            let mut __t25: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t25.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t25
        },
        {
            let mut __t26: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t26.info = acpi_name_info {
                name: *b"_AL7",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t26
        },
        {
            let mut __t27: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t27.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t27
        },
        {
            let mut __t28: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t28.info = acpi_name_info {
                name: *b"_AL8",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t28
        },
        {
            let mut __t29: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t29.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t29
        },
        {
            let mut __t30: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t30.info = acpi_name_info {
                name: *b"_AL9",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t30
        },
        {
            let mut __t31: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t31.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t31
        },
        {
            let mut __t32: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t32.info = acpi_name_info {
                name: *b"_ALC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t32
        },
        {
            let mut __t33: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t33.info = acpi_name_info {
                name: *b"_ALI",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t33
        },
        {
            let mut __t34: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t34.info = acpi_name_info {
                name: *b"_ALP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t34
        },
        {
            let mut __t35: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t35.info = acpi_name_info {
                name: *b"_ALR",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t35
        },
        {
            let mut __t36: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t36.info = acpi_name_info {
                name: [ACPI_PTYPE2 as u8, 0x02u8, 2u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t36
        },
        {
            let mut __t37: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t37.info = acpi_name_info {
                name: *b"_ALT",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t37
        },
        {
            let mut __t38: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t38.info = acpi_name_info {
                name: *b"_ART",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t38
        },
        {
            let mut __t39: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t39.info = acpi_name_info {
                name: [ACPI_PTYPE2_REV_FIXED as u8, 0x20u8, 2u8, 0x02u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 11i32) as u16,
                expected_btypes: 0u8,
            };
            __t39
        },
        {
            let mut __t40: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t40.info = acpi_name_info {
                name: *b"_BBN",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t40
        },
        {
            let mut __t41: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t41.info = acpi_name_info {
                name: *b"_BCL",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t41
        },
        {
            let mut __t42: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t42.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t42
        },
        {
            let mut __t43: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t43.info = acpi_name_info {
                name: *b"_BCM",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t43
        },
        {
            let mut __t44: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t44.info = acpi_name_info {
                name: *b"_BCT",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t44
        },
        {
            let mut __t45: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t45.info = acpi_name_info {
                name: *b"_BDN",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t45
        },
        {
            let mut __t46: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t46.info = acpi_name_info {
                name: *b"_BFS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t46
        },
        {
            let mut __t47: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t47.info = acpi_name_info {
                name: *b"_BIF",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t47
        },
        {
            let mut __t48: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t48.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 9u8, 0x04u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 4i32) as u16,
                expected_btypes: 0u8,
            };
            __t48
        },
        {
            let mut __t49: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t49.info = acpi_name_info {
                name: *b"_BIX",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t49
        },
        {
            let mut __t50: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t50.info = acpi_name_info {
                name: [ACPI_PTYPE_CUSTOM as u8, 0x02u8, 16u8, 0x04u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 4i32) as u16,
                expected_btypes: 0u8,
            };
            __t50
        },
        {
            let mut __t51: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t51.info = acpi_name_info {
                name: *b"_BLT",
                argument_list: (3i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32) as u16,
                expected_btypes: 0u8,
            };
            __t51
        },
        {
            let mut __t52: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t52.info = acpi_name_info {
                name: *b"_BMA",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t52
        },
        {
            let mut __t53: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t53.info = acpi_name_info {
                name: *b"_BMC",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t53
        },
        {
            let mut __t54: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t54.info = acpi_name_info {
                name: *b"_BMD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t54
        },
        {
            let mut __t55: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t55.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 5u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t55
        },
        {
            let mut __t56: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t56.info = acpi_name_info {
                name: *b"_BMS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t56
        },
        {
            let mut __t57: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t57.info = acpi_name_info {
                name: *b"_BPC",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t57
        },
        {
            let mut __t58: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t58.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 4u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t58
        },
        {
            let mut __t59: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t59.info = acpi_name_info {
                name: *b"_BPS",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t59
        },
        {
            let mut __t60: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t60.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 5u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t60
        },
        {
            let mut __t61: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t61.info = acpi_name_info {
                name: *b"_BPT",
                argument_list: (1i32 | 0x04i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t61
        },
        {
            let mut __t62: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t62.info = acpi_name_info {
                name: *b"_BQC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t62
        },
        {
            let mut __t63: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t63.info = acpi_name_info {
                name: *b"_BST",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t63
        },
        {
            let mut __t64: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t64.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 4u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t64
        },
        {
            let mut __t65: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t65.info = acpi_name_info {
                name: *b"_BTH",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t65
        },
        {
            let mut __t66: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t66.info = acpi_name_info {
                name: *b"_BTM",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t66
        },
        {
            let mut __t67: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t67.info = acpi_name_info {
                name: *b"_BTP",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t67
        },
        {
            let mut __t68: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t68.info = acpi_name_info {
                name: *b"_CBA",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t68
        },
        {
            let mut __t69: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t69.info = acpi_name_info {
                name: *b"_CBR",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t69
        },
        {
            let mut __t70: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t70.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 3u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t70
        },
        {
            let mut __t71: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t71.info = acpi_name_info {
                name: *b"_CCA",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t71
        },
        {
            let mut __t72: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t72.info = acpi_name_info {
                name: *b"_CDM",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t72
        },
        {
            let mut __t73: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t73.info = acpi_name_info {
                name: *b"_CID",
                argument_list: 0u16,
                expected_btypes: (0x02i32 | 0x04i32 | 0x10i32) as u8,
            };
            __t73
        },
        {
            let mut __t74: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t74.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, (0x02i32 | 0x04i32) as u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t74
        },
        {
            let mut __t75: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t75.info = acpi_name_info {
                name: *b"_CLS",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t75
        },
        {
            let mut __t76: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t76.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 3u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t76
        },
        {
            let mut __t77: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t77.info = acpi_name_info {
                name: *b"_CPC",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t77
        },
        {
            let mut __t78: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t78.info = acpi_name_info {
                name: [
                    ACPI_PTYPE1_VAR as u8,
                    (0x02i32 | 0x08i32 | 0x10i32) as u8,
                    0u8,
                    0u8,
                ],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t78
        },
        {
            let mut __t79: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t79.info = acpi_name_info {
                name: *b"_CR3",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t79
        },
        {
            let mut __t80: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t80.info = acpi_name_info {
                name: *b"_CRS",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t80
        },
        {
            let mut __t81: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t81.info = acpi_name_info {
                name: *b"_CRT",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t81
        },
        {
            let mut __t82: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t82.info = acpi_name_info {
                name: *b"_CSD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t82
        },
        {
            let mut __t83: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t83.info = acpi_name_info {
                name: [ACPI_PTYPE2_COUNT as u8, 0x02u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t83
        },
        {
            let mut __t84: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t84.info = acpi_name_info {
                name: *b"_CST",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t84
        },
        {
            let mut __t85: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t85.info = acpi_name_info {
                name: [ACPI_PTYPE2_PKG_COUNT as u8, 0x08u8, 1u8, 0x02u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t85
        },
        {
            let mut __t86: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t86.info = acpi_name_info {
                name: *b"_CWS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t86
        },
        {
            let mut __t87: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t87.info = acpi_name_info {
                name: *b"_DCK",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t87
        },
        {
            let mut __t88: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t88.info = acpi_name_info {
                name: *b"_DCS",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t88
        },
        {
            let mut __t89: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t89.info = acpi_name_info {
                name: *b"_DDC",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: (0x02i32 | 0x08i32) as u8,
            };
            __t89
        },
        {
            let mut __t90: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t90.info = acpi_name_info {
                name: *b"_DDN",
                argument_list: 0u16,
                expected_btypes: 0x04u8,
            };
            __t90
        },
        {
            let mut __t91: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t91.info = acpi_name_info {
                name: *b"_DEP",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t91
        },
        {
            let mut __t92: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t92.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t92
        },
        {
            let mut __t93: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t93.info = acpi_name_info {
                name: *b"_DGS",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t93
        },
        {
            let mut __t94: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t94.info = acpi_name_info {
                name: *b"_DIS",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t94
        },
        {
            let mut __t95: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t95.info = acpi_name_info {
                name: *b"_DLM",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t95
        },
        {
            let mut __t96: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t96.info = acpi_name_info {
                name: [
                    ACPI_PTYPE2_FIX_VAR as u8,
                    0x20u8,
                    1u8,
                    (0x20i32 | 0x08i32) as u8,
                ],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t96
        },
        {
            let mut __t97: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t97.info = acpi_name_info {
                name: *b"_DMA",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t97
        },
        {
            let mut __t98: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t98.info = acpi_name_info {
                name: *b"_DOD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t98
        },
        {
            let mut __t99: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t99.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t99
        },
        {
            let mut __t100: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t100.info = acpi_name_info {
                name: *b"_DOS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t100
        },
        {
            let mut __t101: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t101.info = acpi_name_info {
                name: *b"_DSC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t101
        },
        {
            let mut __t102: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t102.info = acpi_name_info {
                name: *b"_DSD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t102
        },
        {
            let mut __t103: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t103.info = acpi_name_info {
                name: [ACPI_PTYPE2_UUID_PAIR as u8, 0x08u8, 1u8, 0x10u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 1i32) as u16,
                expected_btypes: 0u8,
            };
            __t103
        },
        {
            let mut __t104: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t104.info = acpi_name_info {
                name: *b"_DSM",
                argument_list: (4i32 | 0x03i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32 | (0x04i32 | 0x00i32 << 12i32) | 0x8000i32) as u16,
                expected_btypes: 0x3fu8,
            };
            __t104
        },
        {
            let mut __t105: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t105.info = acpi_name_info {
                name: *b"_DSS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t105
        },
        {
            let mut __t106: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t106.info = acpi_name_info {
                name: *b"_DSW",
                argument_list: (3i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32) as u16,
                expected_btypes: 0u8,
            };
            __t106
        },
        {
            let mut __t107: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t107.info = acpi_name_info {
                name: *b"_DTI",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t107
        },
        {
            let mut __t108: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t108.info = acpi_name_info {
                name: *b"_EC_",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t108
        },
        {
            let mut __t109: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t109.info = acpi_name_info {
                name: *b"_EDL",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t109
        },
        {
            let mut __t110: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t110.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t110
        },
        {
            let mut __t111: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t111.info = acpi_name_info {
                name: *b"_EJ0",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t111
        },
        {
            let mut __t112: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t112.info = acpi_name_info {
                name: *b"_EJ1",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t112
        },
        {
            let mut __t113: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t113.info = acpi_name_info {
                name: *b"_EJ2",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t113
        },
        {
            let mut __t114: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t114.info = acpi_name_info {
                name: *b"_EJ3",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t114
        },
        {
            let mut __t115: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t115.info = acpi_name_info {
                name: *b"_EJ4",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t115
        },
        {
            let mut __t116: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t116.info = acpi_name_info {
                name: *b"_EJD",
                argument_list: 0u16,
                expected_btypes: 0x04u8,
            };
            __t116
        },
        {
            let mut __t117: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t117.info = acpi_name_info {
                name: *b"_ERR",
                argument_list: (3i32 | 0x01i32 << 3i32 | 0x02i32 << 6i32
                    | 0x01i32 << 9i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t117
        },
        {
            let mut __t118: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t118.info = acpi_name_info {
                name: *b"_EVT",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t118
        },
        {
            let mut __t119: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t119.info = acpi_name_info {
                name: *b"_FDE",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t119
        },
        {
            let mut __t120: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t120.info = acpi_name_info {
                name: *b"_FDI",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t120
        },
        {
            let mut __t121: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t121.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 16u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t121
        },
        {
            let mut __t122: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t122.info = acpi_name_info {
                name: *b"_FDM",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t122
        },
        {
            let mut __t123: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t123.info = acpi_name_info {
                name: *b"_FIF",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t123
        },
        {
            let mut __t124: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t124.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 4u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t124
        },
        {
            let mut __t125: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t125.info = acpi_name_info {
                name: *b"_FIT",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t125
        },
        {
            let mut __t126: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t126.info = acpi_name_info {
                name: *b"_FIX",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t126
        },
        {
            let mut __t127: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t127.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t127
        },
        {
            let mut __t128: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t128.info = acpi_name_info {
                name: *b"_FPS",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t128
        },
        {
            let mut __t129: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t129.info = acpi_name_info {
                name: [ACPI_PTYPE2_REV_FIXED as u8, 0x02u8, 5u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t129
        },
        {
            let mut __t130: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t130.info = acpi_name_info {
                name: *b"_FSL",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t130
        },
        {
            let mut __t131: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t131.info = acpi_name_info {
                name: *b"_FST",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t131
        },
        {
            let mut __t132: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t132.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 3u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t132
        },
        {
            let mut __t133: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t133.info = acpi_name_info {
                name: *b"_GAI",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t133
        },
        {
            let mut __t134: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t134.info = acpi_name_info {
                name: *b"_GCP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t134
        },
        {
            let mut __t135: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t135.info = acpi_name_info {
                name: *b"_GHL",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t135
        },
        {
            let mut __t136: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t136.info = acpi_name_info {
                name: *b"_GLK",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t136
        },
        {
            let mut __t137: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t137.info = acpi_name_info {
                name: *b"_GPD",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t137
        },
        {
            let mut __t138: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t138.info = acpi_name_info {
                name: *b"_GPE",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t138
        },
        {
            let mut __t139: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t139.info = acpi_name_info {
                name: *b"_GRT",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t139
        },
        {
            let mut __t140: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t140.info = acpi_name_info {
                name: *b"_GSB",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t140
        },
        {
            let mut __t141: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t141.info = acpi_name_info {
                name: *b"_GTF",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t141
        },
        {
            let mut __t142: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t142.info = acpi_name_info {
                name: *b"_GTM",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t142
        },
        {
            let mut __t143: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t143.info = acpi_name_info {
                name: *b"_GTS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t143
        },
        {
            let mut __t144: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t144.info = acpi_name_info {
                name: *b"_GWS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t144
        },
        {
            let mut __t145: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t145.info = acpi_name_info {
                name: *b"_HID",
                argument_list: 0u16,
                expected_btypes: (0x02i32 | 0x04i32) as u8,
            };
            __t145
        },
        {
            let mut __t146: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t146.info = acpi_name_info {
                name: *b"_HMA",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t146
        },
        {
            let mut __t147: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t147.info = acpi_name_info {
                name: *b"_HOT",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t147
        },
        {
            let mut __t148: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t148.info = acpi_name_info {
                name: *b"_HPP",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t148
        },
        {
            let mut __t149: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t149.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 4u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t149
        },
        {
            let mut __t150: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t150.info = acpi_name_info {
                name: *b"_HPX",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t150
        },
        {
            let mut __t151: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t151.info = acpi_name_info {
                name: [ACPI_PTYPE2_MIN as u8, 0x02u8, 5u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t151
        },
        {
            let mut __t152: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t152.info = acpi_name_info {
                name: *b"_VDM",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t152
        },
        {
            let mut __t153: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t153.info = acpi_name_info {
                name: *b"_HRV",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t153
        },
        {
            let mut __t154: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t154.info = acpi_name_info {
                name: *b"_IFT",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t154
        },
        {
            let mut __t155: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t155.info = acpi_name_info {
                name: *b"_INI",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t155
        },
        {
            let mut __t156: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t156.info = acpi_name_info {
                name: *b"_IRC",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t156
        },
        {
            let mut __t157: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t157.info = acpi_name_info {
                name: *b"_LCK",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t157
        },
        {
            let mut __t158: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t158.info = acpi_name_info {
                name: *b"_LID",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t158
        },
        {
            let mut __t159: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t159.info = acpi_name_info {
                name: *b"_LPD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t159
        },
        {
            let mut __t160: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t160.info = acpi_name_info {
                name: [ACPI_PTYPE2_REV_FIXED as u8, 0x02u8, 2u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t160
        },
        {
            let mut __t161: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t161.info = acpi_name_info {
                name: *b"_LPI",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t161
        },
        {
            let mut __t162: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t162.info = acpi_name_info {
                name: [
                    ACPI_PTYPE2_VAR_VAR as u8,
                    0x02u8,
                    3u8,
                    (0x02i32 | 0x08i32 | 0x04i32) as u8,
                ],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 10i32) as u16,
                expected_btypes: 0u8,
            };
            __t162
        },
        {
            let mut __t163: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t163.info = acpi_name_info {
                name: *b"_LSI",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t163
        },
        {
            let mut __t164: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t164.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 3u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t164
        },
        {
            let mut __t165: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t165.info = acpi_name_info {
                name: *b"_LSR",
                argument_list: (2i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32) as u16,
                expected_btypes: 0x10u8,
            };
            __t165
        },
        {
            let mut __t166: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t166.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 1u8, 0x08u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 1i32) as u16,
                expected_btypes: 0u8,
            };
            __t166
        },
        {
            let mut __t167: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t167.info = acpi_name_info {
                name: *b"_LSW",
                argument_list: (3i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x03i32 << 9i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t167
        },
        {
            let mut __t168: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t168.info = acpi_name_info {
                name: *b"_MAT",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t168
        },
        {
            let mut __t169: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t169.info = acpi_name_info {
                name: *b"_MBM",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t169
        },
        {
            let mut __t170: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t170.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 8u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t170
        },
        {
            let mut __t171: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t171.info = acpi_name_info {
                name: *b"_MLS",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t171
        },
        {
            let mut __t172: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t172.info = acpi_name_info {
                name: [ACPI_PTYPE2 as u8, 0x04u8, 1u8, 0x08u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 1i32) as u16,
                expected_btypes: 0u8,
            };
            __t172
        },
        {
            let mut __t173: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t173.info = acpi_name_info {
                name: *b"_MSG",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t173
        },
        {
            let mut __t174: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t174.info = acpi_name_info {
                name: *b"_MSM",
                argument_list: (4i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32 | 0x01i32 << 12i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t174
        },
        {
            let mut __t175: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t175.info = acpi_name_info {
                name: *b"_MTL",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t175
        },
        {
            let mut __t176: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t176.info = acpi_name_info {
                name: *b"_NBS",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t176
        },
        {
            let mut __t177: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t177.info = acpi_name_info {
                name: *b"_NCH",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t177
        },
        {
            let mut __t178: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t178.info = acpi_name_info {
                name: *b"_NIC",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t178
        },
        {
            let mut __t179: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t179.info = acpi_name_info {
                name: *b"_NIG",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t179
        },
        {
            let mut __t180: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t180.info = acpi_name_info {
                name: *b"_NIH",
                argument_list: (1i32 | 0x03i32 << 3i32) as u16,
                expected_btypes: 0x08u8,
            };
            __t180
        },
        {
            let mut __t181: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t181.info = acpi_name_info {
                name: *b"_NTT",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t181
        },
        {
            let mut __t182: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t182.info = acpi_name_info {
                name: *b"_OFF",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t182
        },
        {
            let mut __t183: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t183.info = acpi_name_info {
                name: *b"_ON_",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t183
        },
        {
            let mut __t184: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t184.info = acpi_name_info {
                name: *b"_OS_",
                argument_list: 0u16,
                expected_btypes: 0x04u8,
            };
            __t184
        },
        {
            let mut __t185: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t185.info = acpi_name_info {
                name: *b"_OSC",
                argument_list: (4i32 | 0x03i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32 | 0x03i32 << 12i32) as u16,
                expected_btypes: 0x08u8,
            };
            __t185
        },
        {
            let mut __t186: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t186.info = acpi_name_info {
                name: *b"_OST",
                argument_list: (3i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x03i32 << 9i32) as u16,
                expected_btypes: 0u8,
            };
            __t186
        },
        {
            let mut __t187: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t187.info = acpi_name_info {
                name: *b"_PAI",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t187
        },
        {
            let mut __t188: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t188.info = acpi_name_info {
                name: *b"_PCL",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t188
        },
        {
            let mut __t189: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t189.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t189
        },
        {
            let mut __t190: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t190.info = acpi_name_info {
                name: *b"_PCT",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t190
        },
        {
            let mut __t191: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t191.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x08u8, 2u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t191
        },
        {
            let mut __t192: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t192.info = acpi_name_info {
                name: *b"_PDC",
                argument_list: (1i32 | 0x03i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t192
        },
        {
            let mut __t193: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t193.info = acpi_name_info {
                name: *b"_PDL",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t193
        },
        {
            let mut __t194: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t194.info = acpi_name_info {
                name: *b"_PIC",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t194
        },
        {
            let mut __t195: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t195.info = acpi_name_info {
                name: *b"_PIF",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t195
        },
        {
            let mut __t196: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t196.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 3u8, 0x04u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t196
        },
        {
            let mut __t197: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t197.info = acpi_name_info {
                name: *b"_PLD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t197
        },
        {
            let mut __t198: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t198.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x08u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t198
        },
        {
            let mut __t199: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t199.info = acpi_name_info {
                name: *b"_PMC",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t199
        },
        {
            let mut __t200: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t200.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 11u8, 0x04u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t200
        },
        {
            let mut __t201: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t201.info = acpi_name_info {
                name: *b"_PMD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t201
        },
        {
            let mut __t202: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t202.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t202
        },
        {
            let mut __t203: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t203.info = acpi_name_info {
                name: *b"_PMM",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t203
        },
        {
            let mut __t204: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t204.info = acpi_name_info {
                name: *b"_PPC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t204
        },
        {
            let mut __t205: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t205.info = acpi_name_info {
                name: *b"_PPE",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t205
        },
        {
            let mut __t206: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t206.info = acpi_name_info {
                name: *b"_PR0",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t206
        },
        {
            let mut __t207: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t207.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t207
        },
        {
            let mut __t208: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t208.info = acpi_name_info {
                name: *b"_PR1",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t208
        },
        {
            let mut __t209: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t209.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t209
        },
        {
            let mut __t210: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t210.info = acpi_name_info {
                name: *b"_PR2",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t210
        },
        {
            let mut __t211: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t211.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t211
        },
        {
            let mut __t212: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t212.info = acpi_name_info {
                name: *b"_PR3",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t212
        },
        {
            let mut __t213: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t213.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t213
        },
        {
            let mut __t214: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t214.info = acpi_name_info {
                name: *b"_PRE",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t214
        },
        {
            let mut __t215: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t215.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t215
        },
        {
            let mut __t216: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t216.info = acpi_name_info {
                name: *b"_PRL",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t216
        },
        {
            let mut __t217: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t217.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t217
        },
        {
            let mut __t218: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t218.info = acpi_name_info {
                name: *b"_PRR",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t218
        },
        {
            let mut __t219: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t219.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x20u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t219
        },
        {
            let mut __t220: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t220.info = acpi_name_info {
                name: *b"_PRS",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t220
        },
        {
            let mut __t221: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t221.info = acpi_name_info {
                name: *b"_PRT",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t221
        },
        {
            let mut __t222: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t222.info = acpi_name_info {
                name: [ACPI_PTYPE2_FIXED as u8, 4u8, 0x02u8, 0x02u8],
                argument_list: (((0x02i32 as u16) as i32) << 8i32 | (0x02i32 | 0x20i32))
                    as u16,
                expected_btypes: 0u8,
            };
            __t222
        },
        {
            let mut __t223: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t223.info = acpi_name_info {
                name: *b"_PRW",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t223
        },
        {
            let mut __t224: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t224.info = acpi_name_info {
                name: [ACPI_PTYPE1_OPTION as u8, 2u8, (0x02i32 | 0x10i32) as u8, 0x02u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0x20i32) as u16,
                expected_btypes: 0u8,
            };
            __t224
        },
        {
            let mut __t225: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t225.info = acpi_name_info {
                name: *b"_PS0",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t225
        },
        {
            let mut __t226: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t226.info = acpi_name_info {
                name: *b"_PS1",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t226
        },
        {
            let mut __t227: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t227.info = acpi_name_info {
                name: *b"_PS2",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t227
        },
        {
            let mut __t228: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t228.info = acpi_name_info {
                name: *b"_PS3",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t228
        },
        {
            let mut __t229: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t229.info = acpi_name_info {
                name: *b"_PSC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t229
        },
        {
            let mut __t230: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t230.info = acpi_name_info {
                name: *b"_PSD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t230
        },
        {
            let mut __t231: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t231.info = acpi_name_info {
                name: [ACPI_PTYPE2_COUNT as u8, 0x02u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t231
        },
        {
            let mut __t232: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t232.info = acpi_name_info {
                name: *b"_PSE",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t232
        },
        {
            let mut __t233: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t233.info = acpi_name_info {
                name: *b"_PSL",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t233
        },
        {
            let mut __t234: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t234.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t234
        },
        {
            let mut __t235: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t235.info = acpi_name_info {
                name: *b"_PSR",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t235
        },
        {
            let mut __t236: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t236.info = acpi_name_info {
                name: *b"_PSS",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t236
        },
        {
            let mut __t237: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t237.info = acpi_name_info {
                name: [ACPI_PTYPE2 as u8, 0x02u8, 6u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t237
        },
        {
            let mut __t238: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t238.info = acpi_name_info {
                name: *b"_PSV",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t238
        },
        {
            let mut __t239: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t239.info = acpi_name_info {
                name: *b"_PSW",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t239
        },
        {
            let mut __t240: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t240.info = acpi_name_info {
                name: *b"_PTC",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t240
        },
        {
            let mut __t241: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t241.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x08u8, 2u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t241
        },
        {
            let mut __t242: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t242.info = acpi_name_info {
                name: *b"_PTP",
                argument_list: (2i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t242
        },
        {
            let mut __t243: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t243.info = acpi_name_info {
                name: *b"_PTS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t243
        },
        {
            let mut __t244: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t244.info = acpi_name_info {
                name: *b"_PUR",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t244
        },
        {
            let mut __t245: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t245.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 2u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t245
        },
        {
            let mut __t246: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t246.info = acpi_name_info {
                name: *b"_PXM",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t246
        },
        {
            let mut __t247: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t247.info = acpi_name_info {
                name: *b"_RDI",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t247
        },
        {
            let mut __t248: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t248.info = acpi_name_info {
                name: [ACPI_PTYPE2_VAR_VAR as u8, 0x02u8, 1u8, 0x20u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t248
        },
        {
            let mut __t249: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t249.info = acpi_name_info {
                name: *b"_REG",
                argument_list: (2i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32) as u16,
                expected_btypes: 0u8,
            };
            __t249
        },
        {
            let mut __t250: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t250.info = acpi_name_info {
                name: *b"_REV",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t250
        },
        {
            let mut __t251: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t251.info = acpi_name_info {
                name: *b"_RMV",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t251
        },
        {
            let mut __t252: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t252.info = acpi_name_info {
                name: *b"_ROM",
                argument_list: (2i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32) as u16,
                expected_btypes: 0x08u8,
            };
            __t252
        },
        {
            let mut __t253: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t253.info = acpi_name_info {
                name: *b"_RST",
                argument_list: 0u16,
                expected_btypes: 0u8,
            };
            __t253
        },
        {
            let mut __t254: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t254.info = acpi_name_info {
                name: *b"_RTV",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t254
        },
        {
            let mut __t255: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t255.info = acpi_name_info {
                name: *b"_S0_",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t255
        },
        {
            let mut __t256: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t256.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t256
        },
        {
            let mut __t257: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t257.info = acpi_name_info {
                name: *b"_S1_",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t257
        },
        {
            let mut __t258: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t258.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t258
        },
        {
            let mut __t259: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t259.info = acpi_name_info {
                name: *b"_S2_",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t259
        },
        {
            let mut __t260: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t260.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t260
        },
        {
            let mut __t261: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t261.info = acpi_name_info {
                name: *b"_S3_",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t261
        },
        {
            let mut __t262: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t262.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t262
        },
        {
            let mut __t263: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t263.info = acpi_name_info {
                name: *b"_S4_",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t263
        },
        {
            let mut __t264: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t264.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t264
        },
        {
            let mut __t265: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t265.info = acpi_name_info {
                name: *b"_S5_",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t265
        },
        {
            let mut __t266: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t266.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x02u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t266
        },
        {
            let mut __t267: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t267.info = acpi_name_info {
                name: *b"_S1D",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t267
        },
        {
            let mut __t268: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t268.info = acpi_name_info {
                name: *b"_S2D",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t268
        },
        {
            let mut __t269: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t269.info = acpi_name_info {
                name: *b"_S3D",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t269
        },
        {
            let mut __t270: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t270.info = acpi_name_info {
                name: *b"_S4D",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t270
        },
        {
            let mut __t271: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t271.info = acpi_name_info {
                name: *b"_S0W",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t271
        },
        {
            let mut __t272: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t272.info = acpi_name_info {
                name: *b"_S1W",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t272
        },
        {
            let mut __t273: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t273.info = acpi_name_info {
                name: *b"_S2W",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t273
        },
        {
            let mut __t274: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t274.info = acpi_name_info {
                name: *b"_S3W",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t274
        },
        {
            let mut __t275: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t275.info = acpi_name_info {
                name: *b"_S4W",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t275
        },
        {
            let mut __t276: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t276.info = acpi_name_info {
                name: *b"_SBA",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t276
        },
        {
            let mut __t277: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t277.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 4u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t277
        },
        {
            let mut __t278: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t278.info = acpi_name_info {
                name: *b"_SBI",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t278
        },
        {
            let mut __t279: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t279.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 1u8, 0x08u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 1i32) as u16,
                expected_btypes: 0u8,
            };
            __t279
        },
        {
            let mut __t280: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t280.info = acpi_name_info {
                name: *b"_SBR",
                argument_list: (3i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32) as u16,
                expected_btypes: 0x10u8,
            };
            __t280
        },
        {
            let mut __t281: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t281.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 2u8, (0x08i32 | 0x02i32) as u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 1i32) as u16,
                expected_btypes: 0u8,
            };
            __t281
        },
        {
            let mut __t282: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t282.info = acpi_name_info {
                name: *b"_SBS",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t282
        },
        {
            let mut __t283: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t283.info = acpi_name_info {
                name: *b"_SBT",
                argument_list: (4i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32 | 0x00i32 << 12i32) as u16,
                expected_btypes: 0x10u8,
            };
            __t283
        },
        {
            let mut __t284: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t284.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 2u8, (0x08i32 | 0x02i32) as u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 1i32) as u16,
                expected_btypes: 0u8,
            };
            __t284
        },
        {
            let mut __t285: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t285.info = acpi_name_info {
                name: *b"_SBW",
                argument_list: (5i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32
                    | 0x01i32 << 9i32 | 0x01i32 << 12i32 | 0x00i32 << 15i32) as u16,
                expected_btypes: 0x10u8,
            };
            __t285
        },
        {
            let mut __t286: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t286.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, (0x08i32 | 0x02i32) as u8, 1u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t286
        },
        {
            let mut __t287: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t287.info = acpi_name_info {
                name: *b"_SCP",
                argument_list: (1i32 | 0x01i32 << 3i32 | 0x8000i32) as u16,
                expected_btypes: 0u8,
            };
            __t287
        },
        {
            let mut __t288: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t288.info = acpi_name_info {
                name: *b"_SDD",
                argument_list: (1i32 | 0x03i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t288
        },
        {
            let mut __t289: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t289.info = acpi_name_info {
                name: *b"_SEG",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t289
        },
        {
            let mut __t290: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t290.info = acpi_name_info {
                name: *b"_SHL",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t290
        },
        {
            let mut __t291: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t291.info = acpi_name_info {
                name: *b"_SLI",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t291
        },
        {
            let mut __t292: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t292.info = acpi_name_info {
                name: *b"_SPD",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t292
        },
        {
            let mut __t293: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t293.info = acpi_name_info {
                name: *b"_SRS",
                argument_list: (1i32 | 0x03i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t293
        },
        {
            let mut __t294: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t294.info = acpi_name_info {
                name: *b"_SRT",
                argument_list: (1i32 | 0x03i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t294
        },
        {
            let mut __t295: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t295.info = acpi_name_info {
                name: *b"_SRV",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t295
        },
        {
            let mut __t296: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t296.info = acpi_name_info {
                name: *b"_SST",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t296
        },
        {
            let mut __t297: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t297.info = acpi_name_info {
                name: *b"_STA",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t297
        },
        {
            let mut __t298: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t298.info = acpi_name_info {
                name: *b"_STM",
                argument_list: (3i32 | 0x03i32 << 3i32 | 0x03i32 << 6i32
                    | 0x03i32 << 9i32) as u16,
                expected_btypes: 0u8,
            };
            __t298
        },
        {
            let mut __t299: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t299.info = acpi_name_info {
                name: *b"_STP",
                argument_list: (2i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t299
        },
        {
            let mut __t300: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t300.info = acpi_name_info {
                name: *b"_STR",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t300
        },
        {
            let mut __t301: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t301.info = acpi_name_info {
                name: *b"_STV",
                argument_list: (2i32 | 0x01i32 << 3i32 | 0x01i32 << 6i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t301
        },
        {
            let mut __t302: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t302.info = acpi_name_info {
                name: *b"_SUB",
                argument_list: 0u16,
                expected_btypes: 0x04u8,
            };
            __t302
        },
        {
            let mut __t303: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t303.info = acpi_name_info {
                name: *b"_SUN",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t303
        },
        {
            let mut __t304: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t304.info = acpi_name_info {
                name: *b"_SWS",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t304
        },
        {
            let mut __t305: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t305.info = acpi_name_info {
                name: *b"_TC1",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t305
        },
        {
            let mut __t306: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t306.info = acpi_name_info {
                name: *b"_TC2",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t306
        },
        {
            let mut __t307: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t307.info = acpi_name_info {
                name: *b"_TDL",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t307
        },
        {
            let mut __t308: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t308.info = acpi_name_info {
                name: *b"_TFP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t308
        },
        {
            let mut __t309: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t309.info = acpi_name_info {
                name: *b"_TIP",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t309
        },
        {
            let mut __t310: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t310.info = acpi_name_info {
                name: *b"_TIV",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0x02u8,
            };
            __t310
        },
        {
            let mut __t311: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t311.info = acpi_name_info {
                name: *b"_TMP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t311
        },
        {
            let mut __t312: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t312.info = acpi_name_info {
                name: *b"_TPC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t312
        },
        {
            let mut __t313: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t313.info = acpi_name_info {
                name: *b"_TPT",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t313
        },
        {
            let mut __t314: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t314.info = acpi_name_info {
                name: *b"_TRT",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t314
        },
        {
            let mut __t315: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t315.info = acpi_name_info {
                name: [ACPI_PTYPE2 as u8, 0x20u8, 2u8, 0x02u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 6i32) as u16,
                expected_btypes: 0u8,
            };
            __t315
        },
        {
            let mut __t316: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t316.info = acpi_name_info {
                name: *b"_TSD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t316
        },
        {
            let mut __t317: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t317.info = acpi_name_info {
                name: [ACPI_PTYPE2_COUNT as u8, 0x02u8, 5u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t317
        },
        {
            let mut __t318: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t318.info = acpi_name_info {
                name: *b"_TSN",
                argument_list: 0u16,
                expected_btypes: 0x20u8,
            };
            __t318
        },
        {
            let mut __t319: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t319.info = acpi_name_info {
                name: *b"_TSP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t319
        },
        {
            let mut __t320: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t320.info = acpi_name_info {
                name: *b"_TSS",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t320
        },
        {
            let mut __t321: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t321.info = acpi_name_info {
                name: [ACPI_PTYPE2 as u8, 0x02u8, 5u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t321
        },
        {
            let mut __t322: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t322.info = acpi_name_info {
                name: *b"_TST",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t322
        },
        {
            let mut __t323: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t323.info = acpi_name_info {
                name: *b"_TTS",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: 0u8,
            };
            __t323
        },
        {
            let mut __t324: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t324.info = acpi_name_info {
                name: *b"_TZD",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t324
        },
        {
            let mut __t325: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t325.info = acpi_name_info {
                name: [ACPI_PTYPE1_VAR as u8, 0x20u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t325
        },
        {
            let mut __t326: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t326.info = acpi_name_info {
                name: *b"_TZM",
                argument_list: 0u16,
                expected_btypes: 0x20u8,
            };
            __t326
        },
        {
            let mut __t327: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t327.info = acpi_name_info {
                name: *b"_TZP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t327
        },
        {
            let mut __t328: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t328.info = acpi_name_info {
                name: *b"_UID",
                argument_list: 0u16,
                expected_btypes: (0x02i32 | 0x04i32) as u8,
            };
            __t328
        },
        {
            let mut __t329: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t329.info = acpi_name_info {
                name: *b"_UPC",
                argument_list: 0u16,
                expected_btypes: 0x10u8,
            };
            __t329
        },
        {
            let mut __t330: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t330.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 4u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t330
        },
        {
            let mut __t331: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t331.info = acpi_name_info {
                name: *b"_UPD",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t331
        },
        {
            let mut __t332: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t332.info = acpi_name_info {
                name: *b"_UPP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t332
        },
        {
            let mut __t333: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t333.info = acpi_name_info {
                name: *b"_VPO",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t333
        },
        {
            let mut __t334: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t334.info = acpi_name_info {
                name: *b"_WAK",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: (0x01i32 | 0x02i32 | 0x10i32) as u8,
            };
            __t334
        },
        {
            let mut __t335: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t335.info = acpi_name_info {
                name: [ACPI_PTYPE1_FIXED as u8, 0x02u8, 2u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t335
        },
        {
            let mut __t336: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t336.info = acpi_name_info {
                name: *b"_WDG",
                argument_list: 0u16,
                expected_btypes: 0x08u8,
            };
            __t336
        },
        {
            let mut __t337: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t337.info = acpi_name_info {
                name: *b"_WED",
                argument_list: (1i32 | 0x01i32 << 3i32) as u16,
                expected_btypes: (0x02i32 | 0x04i32 | 0x08i32) as u8,
            };
            __t337
        },
        {
            let mut __t338: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t338.info = acpi_name_info {
                name: *b"_WPC",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t338
        },
        {
            let mut __t339: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t339.info = acpi_name_info {
                name: *b"_WPP",
                argument_list: 0u16,
                expected_btypes: 0x02u8,
            };
            __t339
        },
        {
            let mut __t340: acpi_predefined_info = unsafe { core::mem::zeroed() };
            __t340.info = acpi_name_info {
                name: [0u8, 0u8, 0u8, 0u8],
                argument_list: (((0i32 as u16) as i32) << 8i32 | 0i32) as u16,
                expected_btypes: 0u8,
            };
            __t340
        },
    ],
);

static _acpi_module_name: [u8; 9] = *b"nspredef\0";

// FUNCTION:    acpi_ns_check_return_value
//
// PARAMETERS:  node            - Namespace node for the method/object
//              info            - Method execution information block
//              user_param_count - Number of parameters actually passed
//              return_status   - Status from the object evaluation
//              return_object_ptr - Pointer to the object returned from the
//                                evaluation of a method or object
//
// RETURN:      Status
//
// DESCRIPTION: Check the value returned from a predefined name.
#[unsafe(no_mangle)]
extern "C" fn acpi_ns_check_return_value(
    node: *mut acpi_namespace_node,
    info: *mut acpi_evaluate_info,
    user_param_count: u32,
    return_status: u32,
    return_object_ptr: *mut *mut acpi_operand_object,
) -> u32 {
    let mut status: u32 = 0;
    let mut predefined: *const acpi_predefined_info = core::ptr::null();
    ACPI_FUNCTION_TRACE__203!();
    // If not a predefined name, we cannot validate the return object
    predefined = unsafe { (*info).predefined };
    if ::slate_support::opaque_is_null(predefined) {
        return_ACPI_STATUS__1095!(AE_OK);
    }
    // If the method failed or did not actually return an object, we cannot
    // validate the return object
    if return_status != AE_OK && return_status != AE_CTRL_RETURN_VALUE!() {
        return_ACPI_STATUS__56!(AE_OK);
    }
    // Return value validation and possible repair.
    //
    // 1) Don't perform return value validation/repair if this feature
    // has been disabled via a global option.
    //
    // 2) We have a return value, but if one wasn't expected, just exit,
    // this is not a problem. For example, if the "Implicit Return"
    // feature is enabled, methods will always return a value.
    //
    // 3) If the return value can be of any type, then we cannot perform
    // any validation, just exit.
    if (unsafe { acpi_gbl_disable_auto_repair }) != 0
        || (unsafe { (*predefined).info.expected_btypes }) == 0
        || (unsafe { (*predefined).info.expected_btypes as i32 }) == ACPI_RTYPE_ALL {
        return_ACPI_STATUS__730!(AE_OK);
    }
    // Check that the type of the main return object is what is expected
    // for this predefined name
    status = acpi_ns_check_object_type(
        info,
        return_object_ptr,
        unsafe { (*predefined).info.expected_btypes as u32 },
        ACPI_NOT_PACKAGE_ELEMENT,
    );
    '__slate_break_0: {
        if ACPI_FAILURE!(status) == 0 {
            // 4) If there is no return value and it is optional, just return
            // AE_OK (_WAK).
            if !::slate_support::opaque_is_null(unsafe { *return_object_ptr }) {
                // For returned Package objects, check the type of all sub-objects.
                // Note: Package may have been newly created by call above.
                if (unsafe { (*(*return_object_ptr)).common.r#type as i32 })
                    == ACPI_TYPE_PACKAGE {
                    unsafe {
                        (*info).parent_package = *return_object_ptr;
                    }
                    status = unsafe { acpi_ns_check_package(info, return_object_ptr) };
                    if ACPI_FAILURE!(status) != 0 {
                        // We might be able to fix some errors
                        if status != AE_AML_OPERAND_TYPE!()
                            && status != AE_AML_OPERAND_VALUE!() {
                            break '__slate_break_0;
                        }
                    }
                }
                // The return object was OK, or it was successfully repaired above.
                // Now make some additional checks such as verifying that package
                // objects are sorted correctly (if required) or buffer objects have
                // the correct data width (bytes vs. dwords). These repairs are
                // performed on a per-name basis, i.e., the code is specific to
                // particular predefined names.
                status = unsafe {
                    acpi_ns_complex_repairs(info, node, status, return_object_ptr)
                };
            }
        }
    }
    if ACPI_FAILURE!(status) != 0
        || (unsafe { (*info).return_flags }) & (ACPI_OBJECT_REPAIRED as u32) != 0 {
        unsafe {
            (*node).flags = (((*node).flags as i32) | ANOBJ_EVALUATED) as u16;
        }
    }
    // If the object validation failed or if we successfully repaired one
    // or more objects, mark the parent node to suppress further warning
    // messages during the next evaluation of the same method/object.
    return_ACPI_STATUS__578!(status);
}

// FUNCTION:    acpi_ns_check_object_type
//
// PARAMETERS:  info            - Method execution information block
//              return_object_ptr - Pointer to the object returned from the
//                                evaluation of a method or object
//              expected_btypes - Bitmap of expected return type(s)
//              package_index   - Index of object within parent package (if
//                                applicable - ACPI_NOT_PACKAGE_ELEMENT
//                                otherwise)
//
// RETURN:      Status
//
// DESCRIPTION: Check the type of the return object against the expected object
//              type(s). Use of Btype allows multiple expected object types.
#[unsafe(no_mangle)]
extern "C" fn acpi_ns_check_object_type(
    info: *mut acpi_evaluate_info,
    return_object_ptr: *mut *mut acpi_operand_object,
    expected_btypes: u32,
    package_index: u32,
) -> u32 {
    let return_object: *mut acpi_operand_object = unsafe { *return_object_ptr };
    let mut status: u32 = AE_OK;
    let mut type_buffer: __SlateAlign16<[u8; 96]> = __SlateAlign16(
        [0u8; 96],
    ); // Room for 10 types
    // A Namespace node should not get here, but make sure
    if !::slate_support::opaque_is_null(return_object)
        && (ACPI_GET_DESCRIPTOR_TYPE!(return_object) as i32) == ACPI_DESC_TYPE_NAMED {
        unsafe {
            ACPI_WARN_PREDEFINED!(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                203i32,
                (*info).full_pathname,
                (*info).node_flags,
                c"Invalid return type - Found a Namespace node [%4.4s] type %s".as_ptr()
                    as *mut u8,
                (*return_object).node.name.ascii.as_mut_ptr(),
                acpi_ut_get_type_name((*return_object).node.r#type as u32)
            );
        }
        return AE_AML_OPERAND_TYPE!();
    }
    // Convert the object type (ACPI_TYPE_xxx) to a bitmapped object type.
    // The bitmapped type allows multiple possible return types.
    //
    // Note, the cases below must handle all of the possible types returned
    // from all of the predefined names (including elements of returned
    // packages)
    unsafe {
        (*info).return_btype = acpi_ns_get_bitmapped_type(return_object);
    }
    if (unsafe { (*info).return_btype }) == (ACPI_RTYPE_ANY as u32) {
        // Not one of the supported objects, must be incorrect
    } else {
        // For reference objects, check that the reference type is correct
        if (unsafe { (*info).return_btype }) & expected_btypes
            == (ACPI_RTYPE_REFERENCE as u32) {
            status = acpi_ns_check_reference(info, return_object);
            return status;
        }
        // Attempt simple repair of the returned object if necessary
        status = unsafe {
            acpi_ns_simple_repair(
                info,
                expected_btypes,
                package_index,
                return_object_ptr,
            )
        };
        if ACPI_SUCCESS!(status) {
            return AE_OK; // Successful repair
        }
    }
    unsafe {
        acpi_ut_get_expected_return_types(type_buffer.0.as_mut_ptr(), expected_btypes)
    }; // Create a string with all expected types for this predefined object
    if ::slate_support::opaque_is_null(return_object) {
        unsafe {
            ACPI_WARN_PREDEFINED!(
                core::ptr::addr_of!(_acpi_module_name) as *const u8,
                249i32,
                (*info).full_pathname,
                (*info).node_flags,
                c"Expected return object of type %s".as_ptr() as *mut u8,
                type_buffer.0.as_mut_ptr()
            );
        }
    } else {
        if package_index == ACPI_NOT_PACKAGE_ELEMENT {
            unsafe {
                ACPI_WARN_PREDEFINED!(
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    254i32,
                    (*info).full_pathname,
                    (*info).node_flags,
                    c"Return type mismatch - found %s, expected %s".as_ptr() as *mut u8,
                    acpi_ut_get_object_type_name(return_object),
                    type_buffer.0.as_mut_ptr()
                );
            }
        } else {
            unsafe {
                ACPI_WARN_PREDEFINED!(
                    core::ptr::addr_of!(_acpi_module_name) as *const u8,
                    260i32,
                    (*info).full_pathname,
                    (*info).node_flags,
                    c"Return Package type mismatch at index %u - found %s, expected %s"
                        .as_ptr() as *mut u8,
                    package_index,
                    acpi_ut_get_object_type_name(return_object),
                    type_buffer.0.as_mut_ptr()
                );
            }
        }
    }
    AE_AML_OPERAND_TYPE!()
}

// FUNCTION:    acpi_ns_check_reference
//
// PARAMETERS:  info            - Method execution information block
//              return_object   - Object returned from the evaluation of a
//                                method or object
//
// RETURN:      Status
//
// DESCRIPTION: Check a returned reference object for the correct reference
//              type. The only reference type that can be returned from a
//              predefined method is a named reference. All others are invalid.
/// This module validates predefined ACPI objects that appear in the namespace,
/// at the time they are evaluated (via acpi_evaluate_object). The purpose of this
/// validation is to detect problems with BIOS-exposed predefined ACPI objects
/// before the results are returned to the ACPI-related drivers.
///
/// There are several areas that are validated:
///
///  1) The number of input arguments as defined by the method/object in the
///     ASL is validated against the ACPI specification.
///  2) The type of the return object (if any) is validated against the ACPI
///     specification.
///  3) For returned package objects, the count of package elements is
///     validated, as well as the type of each package element. Nested
///     packages are supported.
///
/// For any problems found, a warning message is issued.
///
/// Local prototypes
fn acpi_ns_check_reference(
    info: *mut acpi_evaluate_info,
    return_object: *mut acpi_operand_object,
) -> u32 {
    // Check the reference object for the correct reference type (opcode).
    // The only type of reference that can be converted to a union acpi_object is
    // a reference to a named object (reference class: NAME)
    if (unsafe { (*return_object).reference.class as i32 })
        == (ACPI_REFCLASS_NAME as i32) {
        return AE_OK;
    }
    unsafe {
        ACPI_WARN_PREDEFINED!(
            core::ptr::addr_of!(_acpi_module_name) as *const u8,
            301i32,
            (*info).full_pathname,
            (*info).node_flags,
            c"Return type mismatch - unexpected reference object type [%s] %2.2X"
                .as_ptr() as *mut u8,
            acpi_ut_get_reference_name(return_object),
            (*return_object).reference.class as i32
        );
    }
    AE_AML_OPERAND_TYPE!()
}

// FUNCTION:    acpi_ns_get_bitmapped_type
//
// PARAMETERS:  return_object   - Object returned from method/obj evaluation
//
// RETURN:      Object return type. ACPI_RTYPE_ANY indicates that the object
//              type is not supported. ACPI_RTYPE_NONE indicates that no
//              object was returned (return_object is NULL).
//
// DESCRIPTION: Convert object type into a bitmapped object return type.
fn acpi_ns_get_bitmapped_type(return_object: *mut acpi_operand_object) -> u32 {
    let mut return_btype: u32 = 0;
    if ::slate_support::opaque_is_null(return_object) {
        return ACPI_RTYPE_NONE as u32;
    }
    // Map acpi_object_type to internal bitmapped type
    match unsafe { (*return_object).common.r#type as i32 } {
        0x01 => {
            return_btype = ACPI_RTYPE_INTEGER as u32;
        }
        0x03 => {
            return_btype = ACPI_RTYPE_BUFFER as u32;
        }
        0x02 => {
            return_btype = ACPI_RTYPE_STRING as u32;
        }
        0x04 => {
            return_btype = ACPI_RTYPE_PACKAGE as u32;
        }
        0x14 => {
            return_btype = ACPI_RTYPE_REFERENCE as u32;
        }
        _ => {
            return_btype = ACPI_RTYPE_ANY
                as u32; // Not one of the supported objects, must be incorrect
        }
    }
    return_btype
}
