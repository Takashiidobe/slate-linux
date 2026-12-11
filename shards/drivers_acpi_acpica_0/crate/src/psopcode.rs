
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
//! Module Name: psopcode - Parser/Interpreter opcode information table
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
//! To differentiate various internal objs
//! Common area for all objects.
//!
//! descriptor_type is used to differentiate between internal descriptors, and
//! must be in the same place across all descriptors
//!
//! Note: The descriptor_type and Type fields must appear in the identical
//! position in both the struct acpi_namespace_node and union acpi_operand_object
//! structures.
//! All AML opcodes and the parse-time arguments for each. Used by the AML
//! parser  Each list is compressed into a 32-bit number and stored in the
//! master opcode table (in psopcode.c).
//! Opcode information flags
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
// byte_const, multiple data_term/Constant/super_name
// Name, multiple Node
// Name, byte_const, multiple Code
// Name,byte_const,word_const,multi Node
// Name,byte_const,Dword_const,byte_const,multi nm_o
// Name, multiple Node
// Arg#, Local#, Name, Debug, ref_of, Index
// 1 Name, multiple object_list Nodes
// Objects linked to parent NS node
// To differentiate various internal objs
// acpi_object_type
// For object deletion management
// Note: The String and Buffer object must be identical through the
// pointer and length elements. There is code that depends on this.
//
// Fields common to both Strings and Buffers
// Common fields for objects that support ASL notifications
// Handlers for system/device notifies
// Handler for Address space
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
// All AML opcodes and the runtime arguments for each. Used by the AML
// interpreter  Each list is compressed into a 32-bit number and stored
// in the master opcode table (in psopcode.c).
//
// (Used by prep_operands procedure and the ASL Compiler)
// Monadic1
// Monadic2
// monadic2_r
// Dyadic1
// Dyadic2
// dyadic2_r
// The opcode Type is used in a dispatch table, do not change
// or add anything new without updating the table.
// 0 Args, 0 Target, 1 ret_val
// 1 Args, 0 Target, 0 ret_val
// 1 Args, 0 Target, 1 ret_val
// 1 Args, 1 Target, 1 ret_val
// 2 Args, 0 Target, 0 ret_val
// 2 Args, 0 Target, 1 ret_val
// 2 Args, 1 Target, 1 ret_val
// 2 Args, 2 Target, 1 ret_val
// 3 Args, 0 Target, 0 ret_val
// 3 Args, 1 Target, 1 ret_val
// 6 Args, 0 Target, 1 ret_val
// Opcode classes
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
/// Optional: only supported since gcc >= 15, clang >= 19
///
///   gcc: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fcounted_005fby_005fref
/// clang: https://clang.llvm.org/docs/LanguageExtensions.html#builtin-counted-by-ref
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
#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[unsafe(no_mangle)]
static acpi_gbl_aml_op_info: __SlateAlign16<[acpi_opcode_info; 131]> = __SlateAlign16(
    [
        {
            let mut __t0: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t0.name = c"Zero".as_ptr() as *mut u8;
            __t0.parse_args = 0x0i32 as u32;
            __t0.runtime_args = 0x0i32 as u32;
            __t0.flags = (0x2000i32 as u32) as u16;
            __t0.object_type = 0x01u8;
            __t0.class = 0x02u8;
            __t0.r#type = 0x0du8;
            __t0
        },
        {
            let mut __t1: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t1.name = c"One".as_ptr() as *mut u8;
            __t1.parse_args = 0x0i32 as u32;
            __t1.runtime_args = 0x0i32 as u32;
            __t1.flags = (0x2000i32 as u32) as u16;
            __t1.object_type = 0x01u8;
            __t1.class = 0x02u8;
            __t1.r#type = 0x0du8;
            __t1
        },
        {
            let mut __t2: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t2.name = c"Alias".as_ptr() as *mut u8;
            __t2.parse_args = (0x09i32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32);
            __t2.runtime_args = 0xffffffffu32;
            __t2.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t2.object_type = 0x15u8;
            __t2.class = 0x03u8;
            __t2.r#type = 0x17u8;
            __t2
        },
        {
            let mut __t3: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t3.name = c"Name".as_ptr() as *mut u8;
            __t3.parse_args = (0x08i32 as u32)
                | (0x04i32 as u32) << 1i32.wrapping_mul(5i32);
            __t3.runtime_args = 0xffffffffu32;
            __t3.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t3.object_type = 0x00u8;
            __t3.class = 0x03u8;
            __t3.r#type = 0x18u8;
            __t3
        },
        {
            let mut __t4: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t4.name = c"ByteConst".as_ptr() as *mut u8;
            __t4.parse_args = 0x01i32 as u32;
            __t4.runtime_args = 0xffffffffu32;
            __t4.flags = (0x2000i32 as u32) as u16;
            __t4.object_type = 0x01u8;
            __t4.class = 0x02u8;
            __t4.r#type = 0x0cu8;
            __t4
        },
        {
            let mut __t5: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t5.name = c"WordConst".as_ptr() as *mut u8;
            __t5.parse_args = 0x10i32 as u32;
            __t5.runtime_args = 0xffffffffu32;
            __t5.flags = (0x2000i32 as u32) as u16;
            __t5.object_type = 0x01u8;
            __t5.class = 0x02u8;
            __t5.r#type = 0x0cu8;
            __t5
        },
        {
            let mut __t6: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t6.name = c"DwordConst".as_ptr() as *mut u8;
            __t6.parse_args = 0x06i32 as u32;
            __t6.runtime_args = 0xffffffffu32;
            __t6.flags = (0x2000i32 as u32) as u16;
            __t6.object_type = 0x01u8;
            __t6.class = 0x02u8;
            __t6.r#type = 0x0cu8;
            __t6
        },
        {
            let mut __t7: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t7.name = c"String".as_ptr() as *mut u8;
            __t7.parse_args = 0x03i32 as u32;
            __t7.runtime_args = 0xffffffffu32;
            __t7.flags = (0x2000i32 as u32) as u16;
            __t7.object_type = 0x02u8;
            __t7.class = 0x02u8;
            __t7.r#type = 0x0cu8;
            __t7
        },
        {
            let mut __t8: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t8.name = c"Scope".as_ptr() as *mut u8;
            __t8.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0fi32 as u32) << 2i32.wrapping_mul(5i32);
            __t8.runtime_args = 0xffffffffu32;
            __t8.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t8.object_type = 0x1bu8;
            __t8.class = 0x03u8;
            __t8.r#type = 0x15u8;
            __t8
        },
        {
            let mut __t9: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t9.name = c"Buffer".as_ptr() as *mut u8;
            __t9.parse_args = (0x0bi32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x02i32 as u32) << 2i32.wrapping_mul(5i32);
            __t9.runtime_args = 0x06i32 as u32;
            __t9.flags = ((0x1000i32 | 0x0020i32 | 0x2000i32) as u32) as u16;
            __t9.object_type = 0x03u8;
            __t9.class = 0x01u8;
            __t9.r#type = 0x13u8;
            __t9
        },
        {
            let mut __t10: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t10.name = c"Package".as_ptr() as *mut u8;
            __t10.parse_args = (0x0bi32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x05i32 as u32) << 2i32.wrapping_mul(5i32);
            __t10.runtime_args = 0x06i32 as u32;
            __t10.flags = ((0x1000i32 | 0x0020i32 | 0x2000i32) as u32) as u16;
            __t10.object_type = 0x04u8;
            __t10.class = 0x01u8;
            __t10.r#type = 0x13u8;
            __t10
        },
        {
            let mut __t11: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t11.name = c"Method".as_ptr() as *mut u8;
            __t11.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0fi32 as u32) << 3i32.wrapping_mul(5i32);
            __t11.runtime_args = 0xffffffffu32;
            __t11.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32
                | 0x0020i32) as u32) as u16;
            __t11.object_type = 0x08u8;
            __t11.class = 0x03u8;
            __t11.r#type = 0x18u8;
            __t11
        },
        {
            let mut __t12: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t12.name = c"Local0".as_ptr() as *mut u8;
            __t12.parse_args = 0x0i32 as u32;
            __t12.runtime_args = 0x0i32 as u32;
            __t12.flags = (0i32 as u32) as u16;
            __t12.object_type = 0x14u8;
            __t12.class = 0x02u8;
            __t12.r#type = 0x0fu8;
            __t12
        },
        {
            let mut __t13: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t13.name = c"Local1".as_ptr() as *mut u8;
            __t13.parse_args = 0x0i32 as u32;
            __t13.runtime_args = 0x0i32 as u32;
            __t13.flags = (0i32 as u32) as u16;
            __t13.object_type = 0x14u8;
            __t13.class = 0x02u8;
            __t13.r#type = 0x0fu8;
            __t13
        },
        {
            let mut __t14: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t14.name = c"Local2".as_ptr() as *mut u8;
            __t14.parse_args = 0x0i32 as u32;
            __t14.runtime_args = 0x0i32 as u32;
            __t14.flags = (0i32 as u32) as u16;
            __t14.object_type = 0x14u8;
            __t14.class = 0x02u8;
            __t14.r#type = 0x0fu8;
            __t14
        },
        {
            let mut __t15: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t15.name = c"Local3".as_ptr() as *mut u8;
            __t15.parse_args = 0x0i32 as u32;
            __t15.runtime_args = 0x0i32 as u32;
            __t15.flags = (0i32 as u32) as u16;
            __t15.object_type = 0x14u8;
            __t15.class = 0x02u8;
            __t15.r#type = 0x0fu8;
            __t15
        },
        {
            let mut __t16: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t16.name = c"Local4".as_ptr() as *mut u8;
            __t16.parse_args = 0x0i32 as u32;
            __t16.runtime_args = 0x0i32 as u32;
            __t16.flags = (0i32 as u32) as u16;
            __t16.object_type = 0x14u8;
            __t16.class = 0x02u8;
            __t16.r#type = 0x0fu8;
            __t16
        },
        {
            let mut __t17: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t17.name = c"Local5".as_ptr() as *mut u8;
            __t17.parse_args = 0x0i32 as u32;
            __t17.runtime_args = 0x0i32 as u32;
            __t17.flags = (0i32 as u32) as u16;
            __t17.object_type = 0x14u8;
            __t17.class = 0x02u8;
            __t17.r#type = 0x0fu8;
            __t17
        },
        {
            let mut __t18: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t18.name = c"Local6".as_ptr() as *mut u8;
            __t18.parse_args = 0x0i32 as u32;
            __t18.runtime_args = 0x0i32 as u32;
            __t18.flags = (0i32 as u32) as u16;
            __t18.object_type = 0x14u8;
            __t18.class = 0x02u8;
            __t18.r#type = 0x0fu8;
            __t18
        },
        {
            let mut __t19: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t19.name = c"Local7".as_ptr() as *mut u8;
            __t19.parse_args = 0x0i32 as u32;
            __t19.runtime_args = 0x0i32 as u32;
            __t19.flags = (0i32 as u32) as u16;
            __t19.object_type = 0x14u8;
            __t19.class = 0x02u8;
            __t19.r#type = 0x0fu8;
            __t19
        },
        {
            let mut __t20: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t20.name = c"Arg0".as_ptr() as *mut u8;
            __t20.parse_args = 0x0i32 as u32;
            __t20.runtime_args = 0x0i32 as u32;
            __t20.flags = (0i32 as u32) as u16;
            __t20.object_type = 0x14u8;
            __t20.class = 0x02u8;
            __t20.r#type = 0x0eu8;
            __t20
        },
        {
            let mut __t21: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t21.name = c"Arg1".as_ptr() as *mut u8;
            __t21.parse_args = 0x0i32 as u32;
            __t21.runtime_args = 0x0i32 as u32;
            __t21.flags = (0i32 as u32) as u16;
            __t21.object_type = 0x14u8;
            __t21.class = 0x02u8;
            __t21.r#type = 0x0eu8;
            __t21
        },
        {
            let mut __t22: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t22.name = c"Arg2".as_ptr() as *mut u8;
            __t22.parse_args = 0x0i32 as u32;
            __t22.runtime_args = 0x0i32 as u32;
            __t22.flags = (0i32 as u32) as u16;
            __t22.object_type = 0x14u8;
            __t22.class = 0x02u8;
            __t22.r#type = 0x0eu8;
            __t22
        },
        {
            let mut __t23: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t23.name = c"Arg3".as_ptr() as *mut u8;
            __t23.parse_args = 0x0i32 as u32;
            __t23.runtime_args = 0x0i32 as u32;
            __t23.flags = (0i32 as u32) as u16;
            __t23.object_type = 0x14u8;
            __t23.class = 0x02u8;
            __t23.r#type = 0x0eu8;
            __t23
        },
        {
            let mut __t24: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t24.name = c"Arg4".as_ptr() as *mut u8;
            __t24.parse_args = 0x0i32 as u32;
            __t24.runtime_args = 0x0i32 as u32;
            __t24.flags = (0i32 as u32) as u16;
            __t24.object_type = 0x14u8;
            __t24.class = 0x02u8;
            __t24.r#type = 0x0eu8;
            __t24
        },
        {
            let mut __t25: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t25.name = c"Arg5".as_ptr() as *mut u8;
            __t25.parse_args = 0x0i32 as u32;
            __t25.runtime_args = 0x0i32 as u32;
            __t25.flags = (0i32 as u32) as u16;
            __t25.object_type = 0x14u8;
            __t25.class = 0x02u8;
            __t25.r#type = 0x0eu8;
            __t25
        },
        {
            let mut __t26: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t26.name = c"Arg6".as_ptr() as *mut u8;
            __t26.parse_args = 0x0i32 as u32;
            __t26.runtime_args = 0x0i32 as u32;
            __t26.flags = (0i32 as u32) as u16;
            __t26.object_type = 0x14u8;
            __t26.class = 0x02u8;
            __t26.r#type = 0x0eu8;
            __t26
        },
        {
            let mut __t27: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t27.name = c"Store".as_ptr() as *mut u8;
            __t27.parse_args = (0x0ei32 as u32)
                | (0x0ci32 as u32) << 1i32.wrapping_mul(5i32);
            __t27.runtime_args = (0x12i32 as u32)
                | (0x17i32 as u32) << 1i32.wrapping_mul(5i32);
            __t27.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32) as u32) as u16;
            __t27.object_type = 0x00u8;
            __t27.class = 0x00u8;
            __t27.r#type = 0x04u8;
            __t27
        },
        {
            let mut __t28: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t28.name = c"RefOf".as_ptr() as *mut u8;
            __t28.parse_args = 0x12i32 as u32;
            __t28.runtime_args = 0x0ci32 as u32;
            __t28.flags = ((0x1000i32 | 0x0400i32) as u32) as u16;
            __t28.object_type = 0x00u8;
            __t28.class = 0x00u8;
            __t28.r#type = 0x02u8;
            __t28
        },
        {
            let mut __t29: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t29.name = c"Add".as_ptr() as *mut u8;
            __t29.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t29.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t29.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t29.object_type = 0x00u8;
            __t29.class = 0x00u8;
            __t29.r#type = 0x07u8;
            __t29
        },
        {
            let mut __t30: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t30.name = c"Concatenate".as_ptr() as *mut u8;
            __t30.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t30.runtime_args = (0x0fi32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 2i32.wrapping_mul(5i32);
            __t30.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t30.object_type = 0x00u8;
            __t30.class = 0x00u8;
            __t30.r#type = 0x07u8;
            __t30
        },
        {
            let mut __t31: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t31.name = c"Subtract".as_ptr() as *mut u8;
            __t31.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t31.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t31.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t31.object_type = 0x00u8;
            __t31.class = 0x00u8;
            __t31.r#type = 0x07u8;
            __t31
        },
        {
            let mut __t32: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t32.name = c"Increment".as_ptr() as *mut u8;
            __t32.parse_args = 0x0ci32 as u32;
            __t32.runtime_args = 0x0fi32 as u32;
            __t32.flags = ((0x1000i32 | 0x0400i32 | 0x2000i32) as u32) as u16;
            __t32.object_type = 0x00u8;
            __t32.class = 0x00u8;
            __t32.r#type = 0x02u8;
            __t32
        },
        {
            let mut __t33: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t33.name = c"Decrement".as_ptr() as *mut u8;
            __t33.parse_args = 0x0ci32 as u32;
            __t33.runtime_args = 0x0fi32 as u32;
            __t33.flags = ((0x1000i32 | 0x0400i32 | 0x2000i32) as u32) as u16;
            __t33.object_type = 0x00u8;
            __t33.class = 0x00u8;
            __t33.r#type = 0x02u8;
            __t33
        },
        {
            let mut __t34: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t34.name = c"Multiply".as_ptr() as *mut u8;
            __t34.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t34.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t34.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t34.object_type = 0x00u8;
            __t34.class = 0x00u8;
            __t34.r#type = 0x07u8;
            __t34
        },
        {
            let mut __t35: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t35.name = c"Divide".as_ptr() as *mut u8;
            __t35.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 3i32.wrapping_mul(5i32);
            __t35.runtime_args = (0x0fi32 as u32)
                | (0x0fi32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 3i32.wrapping_mul(5i32);
            __t35.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t35.object_type = 0x00u8;
            __t35.class = 0x00u8;
            __t35.r#type = 0x08u8;
            __t35
        },
        {
            let mut __t36: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t36.name = c"ShiftLeft".as_ptr() as *mut u8;
            __t36.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t36.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t36.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t36.object_type = 0x00u8;
            __t36.class = 0x00u8;
            __t36.r#type = 0x07u8;
            __t36
        },
        {
            let mut __t37: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t37.name = c"ShiftRight".as_ptr() as *mut u8;
            __t37.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t37.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t37.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t37.object_type = 0x00u8;
            __t37.class = 0x00u8;
            __t37.r#type = 0x07u8;
            __t37
        },
        {
            let mut __t38: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t38.name = c"And".as_ptr() as *mut u8;
            __t38.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t38.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t38.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t38.object_type = 0x00u8;
            __t38.class = 0x00u8;
            __t38.r#type = 0x07u8;
            __t38
        },
        {
            let mut __t39: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t39.name = c"NAnd".as_ptr() as *mut u8;
            __t39.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t39.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t39.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t39.object_type = 0x00u8;
            __t39.class = 0x00u8;
            __t39.r#type = 0x07u8;
            __t39
        },
        {
            let mut __t40: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t40.name = c"Or".as_ptr() as *mut u8;
            __t40.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t40.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t40.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t40.object_type = 0x00u8;
            __t40.class = 0x00u8;
            __t40.r#type = 0x07u8;
            __t40
        },
        {
            let mut __t41: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t41.name = c"NOr".as_ptr() as *mut u8;
            __t41.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t41.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t41.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t41.object_type = 0x00u8;
            __t41.class = 0x00u8;
            __t41.r#type = 0x07u8;
            __t41
        },
        {
            let mut __t42: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t42.name = c"XOr".as_ptr() as *mut u8;
            __t42.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t42.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t42.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x0004i32 | 0x2000i32)
                as u32) as u16;
            __t42.object_type = 0x00u8;
            __t42.class = 0x00u8;
            __t42.r#type = 0x07u8;
            __t42
        },
        {
            let mut __t43: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t43.name = c"Not".as_ptr() as *mut u8;
            __t43.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t43.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t43.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t43.object_type = 0x00u8;
            __t43.class = 0x00u8;
            __t43.r#type = 0x04u8;
            __t43
        },
        {
            let mut __t44: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t44.name = c"FindSetLeftBit".as_ptr() as *mut u8;
            __t44.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t44.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t44.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t44.object_type = 0x00u8;
            __t44.class = 0x00u8;
            __t44.r#type = 0x04u8;
            __t44
        },
        {
            let mut __t45: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t45.name = c"FindSetRightBit".as_ptr() as *mut u8;
            __t45.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t45.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t45.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t45.object_type = 0x00u8;
            __t45.class = 0x00u8;
            __t45.r#type = 0x04u8;
            __t45
        },
        {
            let mut __t46: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t46.name = c"DerefOf".as_ptr() as *mut u8;
            __t46.parse_args = 0x0ci32 as u32;
            __t46.runtime_args = 0x15i32 as u32;
            __t46.flags = ((0x1000i32 | 0x0400i32) as u32) as u16;
            __t46.object_type = 0x00u8;
            __t46.class = 0x00u8;
            __t46.r#type = 0x02u8;
            __t46
        },
        {
            let mut __t47: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t47.name = c"Notify".as_ptr() as *mut u8;
            __t47.parse_args = (0x0ci32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t47.runtime_args = (0x06i32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t47.flags = (0x1000i32 as u32) as u16;
            __t47.object_type = 0x00u8;
            __t47.class = 0x00u8;
            __t47.r#type = 0x05u8;
            __t47
        },
        {
            let mut __t48: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t48.name = c"SizeOf".as_ptr() as *mut u8;
            __t48.parse_args = 0x0ci32 as u32;
            __t48.runtime_args = 0x13i32 as u32;
            __t48.flags = ((0x1000i32 | 0x0400i32 | 0x4000i32) as u32) as u16;
            __t48.object_type = 0x00u8;
            __t48.class = 0x00u8;
            __t48.r#type = 0x02u8;
            __t48
        },
        {
            let mut __t49: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t49.name = c"Index".as_ptr() as *mut u8;
            __t49.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t49.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x14i32 as u32) << 2i32.wrapping_mul(5i32);
            __t49.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32) as u32) as u16;
            __t49.object_type = 0x00u8;
            __t49.class = 0x00u8;
            __t49.r#type = 0x07u8;
            __t49
        },
        {
            let mut __t50: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t50.name = c"Match".as_ptr() as *mut u8;
            __t50.parse_args = (0x0ei32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 4i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 5i32.wrapping_mul(5i32);
            __t50.runtime_args = (0x06i32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0ai32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 4i32.wrapping_mul(5i32)
                | (0x02i32 as u32) << 5i32.wrapping_mul(5i32);
            __t50.flags = ((0x1000i32 | 0x0400i32 | 0x2000i32) as u32) as u16;
            __t50.object_type = 0x00u8;
            __t50.class = 0x00u8;
            __t50.r#type = 0x0bu8;
            __t50
        },
        {
            let mut __t51: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t51.name = c"CreateDWordField".as_ptr() as *mut u8;
            __t51.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t51.runtime_args = (0x0ei32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t51.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32 | 0x0020i32 | 0x0008i32)
                as u32) as u16;
            __t51.object_type = 0x0eu8;
            __t51.class = 0x01u8;
            __t51.r#type = 0x12u8;
            __t51
        },
        {
            let mut __t52: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t52.name = c"CreateWordField".as_ptr() as *mut u8;
            __t52.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t52.runtime_args = (0x0ei32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t52.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32 | 0x0020i32 | 0x0008i32)
                as u32) as u16;
            __t52.object_type = 0x0eu8;
            __t52.class = 0x01u8;
            __t52.r#type = 0x12u8;
            __t52
        },
        {
            let mut __t53: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t53.name = c"CreateByteField".as_ptr() as *mut u8;
            __t53.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t53.runtime_args = (0x0ei32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t53.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32 | 0x0020i32 | 0x0008i32)
                as u32) as u16;
            __t53.object_type = 0x0eu8;
            __t53.class = 0x01u8;
            __t53.r#type = 0x12u8;
            __t53
        },
        {
            let mut __t54: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t54.name = c"CreateBitField".as_ptr() as *mut u8;
            __t54.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t54.runtime_args = (0x0ei32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t54.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32 | 0x0020i32 | 0x0008i32)
                as u32) as u16;
            __t54.object_type = 0x0eu8;
            __t54.class = 0x01u8;
            __t54.r#type = 0x12u8;
            __t54
        },
        {
            let mut __t55: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t55.name = c"ObjectType".as_ptr() as *mut u8;
            __t55.parse_args = 0x12i32 as u32;
            __t55.runtime_args = 0x01i32 as u32;
            __t55.flags = ((0x1000i32 | 0x0400i32 | 0x4000i32) as u32) as u16;
            __t55.object_type = 0x00u8;
            __t55.class = 0x00u8;
            __t55.r#type = 0x02u8;
            __t55
        },
        {
            let mut __t56: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t56.name = c"LAnd".as_ptr() as *mut u8;
            __t56.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t56.runtime_args = (0x06i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t56.flags = ((0x1000i32 | 0x0400i32 | 0x0002i32 | 0x2000i32) as u32)
                as u16;
            __t56.object_type = 0x00u8;
            __t56.class = 0x00u8;
            __t56.r#type = 0x06u8;
            __t56
        },
        {
            let mut __t57: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t57.name = c"LOr".as_ptr() as *mut u8;
            __t57.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t57.runtime_args = (0x06i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t57.flags = ((0x1000i32 | 0x0400i32 | 0x0002i32 | 0x2000i32) as u32)
                as u16;
            __t57.object_type = 0x00u8;
            __t57.class = 0x00u8;
            __t57.r#type = 0x06u8;
            __t57
        },
        {
            let mut __t58: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t58.name = c"LNot".as_ptr() as *mut u8;
            __t58.parse_args = 0x0ei32 as u32;
            __t58.runtime_args = 0x06i32 as u32;
            __t58.flags = ((0x1000i32 | 0x0400i32 | 0x2000i32) as u32) as u16;
            __t58.object_type = 0x00u8;
            __t58.class = 0x00u8;
            __t58.r#type = 0x02u8;
            __t58
        },
        {
            let mut __t59: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t59.name = c"LEqual".as_ptr() as *mut u8;
            __t59.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t59.runtime_args = (0x0ai32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t59.flags = ((0x1000i32 | 0x0400i32 | 0x0001i32 | 0x2000i32) as u32)
                as u16;
            __t59.object_type = 0x00u8;
            __t59.class = 0x00u8;
            __t59.r#type = 0x06u8;
            __t59
        },
        {
            let mut __t60: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t60.name = c"LGreater".as_ptr() as *mut u8;
            __t60.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t60.runtime_args = (0x0ai32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t60.flags = ((0x1000i32 | 0x0400i32 | 0x0001i32 | 0x2000i32) as u32)
                as u16;
            __t60.object_type = 0x00u8;
            __t60.class = 0x00u8;
            __t60.r#type = 0x06u8;
            __t60
        },
        {
            let mut __t61: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t61.name = c"LLess".as_ptr() as *mut u8;
            __t61.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t61.runtime_args = (0x0ai32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t61.flags = ((0x1000i32 | 0x0400i32 | 0x0001i32 | 0x2000i32) as u32)
                as u16;
            __t61.object_type = 0x00u8;
            __t61.class = 0x00u8;
            __t61.r#type = 0x06u8;
            __t61
        },
        {
            let mut __t62: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t62.name = c"If".as_ptr() as *mut u8;
            __t62.parse_args = (0x0bi32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0fi32 as u32) << 2i32.wrapping_mul(5i32);
            __t62.runtime_args = 0xffffffffu32;
            __t62.flags = (0x1000i32 as u32) as u16;
            __t62.object_type = 0x00u8;
            __t62.class = 0x04u8;
            __t62.r#type = 0x14u8;
            __t62
        },
        {
            let mut __t63: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t63.name = c"Else".as_ptr() as *mut u8;
            __t63.parse_args = (0x0bi32 as u32)
                | (0x0fi32 as u32) << 1i32.wrapping_mul(5i32);
            __t63.runtime_args = 0xffffffffu32;
            __t63.flags = (0x1000i32 as u32) as u16;
            __t63.object_type = 0x00u8;
            __t63.class = 0x04u8;
            __t63.r#type = 0x14u8;
            __t63
        },
        {
            let mut __t64: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t64.name = c"While".as_ptr() as *mut u8;
            __t64.parse_args = (0x0bi32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0fi32 as u32) << 2i32.wrapping_mul(5i32);
            __t64.runtime_args = 0xffffffffu32;
            __t64.flags = (0x1000i32 as u32) as u16;
            __t64.object_type = 0x00u8;
            __t64.class = 0x04u8;
            __t64.r#type = 0x14u8;
            __t64
        },
        {
            let mut __t65: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t65.name = c"Noop".as_ptr() as *mut u8;
            __t65.parse_args = 0x0i32 as u32;
            __t65.runtime_args = 0x0i32 as u32;
            __t65.flags = (0i32 as u32) as u16;
            __t65.object_type = 0x00u8;
            __t65.class = 0x04u8;
            __t65.r#type = 0x14u8;
            __t65
        },
        {
            let mut __t66: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t66.name = c"Return".as_ptr() as *mut u8;
            __t66.parse_args = 0x0ei32 as u32;
            __t66.runtime_args = 0xffffffffu32;
            __t66.flags = (0x1000i32 as u32) as u16;
            __t66.object_type = 0x00u8;
            __t66.class = 0x04u8;
            __t66.r#type = 0x14u8;
            __t66
        },
        {
            let mut __t67: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t67.name = c"Break".as_ptr() as *mut u8;
            __t67.parse_args = 0x0i32 as u32;
            __t67.runtime_args = 0x0i32 as u32;
            __t67.flags = (0i32 as u32) as u16;
            __t67.object_type = 0x00u8;
            __t67.class = 0x04u8;
            __t67.r#type = 0x14u8;
            __t67
        },
        {
            let mut __t68: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t68.name = c"BreakPoint".as_ptr() as *mut u8;
            __t68.parse_args = 0x0i32 as u32;
            __t68.runtime_args = 0x0i32 as u32;
            __t68.flags = (0i32 as u32) as u16;
            __t68.object_type = 0x00u8;
            __t68.class = 0x04u8;
            __t68.r#type = 0x14u8;
            __t68
        },
        {
            let mut __t69: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t69.name = c"Ones".as_ptr() as *mut u8;
            __t69.parse_args = 0x0i32 as u32;
            __t69.runtime_args = 0x0i32 as u32;
            __t69.flags = (0x2000i32 as u32) as u16;
            __t69.object_type = 0x01u8;
            __t69.class = 0x02u8;
            __t69.r#type = 0x0du8;
            __t69
        },
        {
            let mut __t70: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t70.name = c"Mutex".as_ptr() as *mut u8;
            __t70.parse_args = (0x08i32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32);
            __t70.runtime_args = 0xffffffffu32;
            __t70.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t70.object_type = 0x09u8;
            __t70.class = 0x03u8;
            __t70.r#type = 0x17u8;
            __t70
        },
        {
            let mut __t71: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t71.name = c"Event".as_ptr() as *mut u8;
            __t71.parse_args = 0x08i32 as u32;
            __t71.runtime_args = 0xffffffffu32;
            __t71.flags = ((0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32) as u32)
                as u16;
            __t71.object_type = 0x07u8;
            __t71.class = 0x03u8;
            __t71.r#type = 0x17u8;
            __t71
        },
        {
            let mut __t72: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t72.name = c"CondRefOf".as_ptr() as *mut u8;
            __t72.parse_args = (0x12i32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t72.runtime_args = (0x0fi32 as u32)
                | (0x0ci32 as u32) << 1i32.wrapping_mul(5i32);
            __t72.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32) as u32) as u16;
            __t72.object_type = 0x00u8;
            __t72.class = 0x00u8;
            __t72.r#type = 0x04u8;
            __t72
        },
        {
            let mut __t73: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t73.name = c"CreateField".as_ptr() as *mut u8;
            __t73.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 3i32.wrapping_mul(5i32);
            __t73.runtime_args = (0x0ei32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 3i32.wrapping_mul(5i32);
            __t73.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32 | 0x0020i32 | 0x0010i32
                | 0x0008i32) as u32) as u16;
            __t73.object_type = 0x0eu8;
            __t73.class = 0x01u8;
            __t73.r#type = 0x12u8;
            __t73
        },
        {
            let mut __t74: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t74.name = c"Load".as_ptr() as *mut u8;
            __t74.parse_args = (0x09i32 as u32)
                | (0x0ci32 as u32) << 1i32.wrapping_mul(5i32);
            __t74.runtime_args = (0x0fi32 as u32)
                | (0x16i32 as u32) << 1i32.wrapping_mul(5i32);
            __t74.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32) as u32) as u16;
            __t74.object_type = 0x00u8;
            __t74.class = 0x00u8;
            __t74.r#type = 0x04u8;
            __t74
        },
        {
            let mut __t75: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t75.name = c"Stall".as_ptr() as *mut u8;
            __t75.parse_args = 0x0ei32 as u32;
            __t75.runtime_args = 0x06i32 as u32;
            __t75.flags = (0x1000i32 as u32) as u16;
            __t75.object_type = 0x00u8;
            __t75.class = 0x00u8;
            __t75.r#type = 0x01u8;
            __t75
        },
        {
            let mut __t76: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t76.name = c"Sleep".as_ptr() as *mut u8;
            __t76.parse_args = 0x0ei32 as u32;
            __t76.runtime_args = 0x06i32 as u32;
            __t76.flags = (0x1000i32 as u32) as u16;
            __t76.object_type = 0x00u8;
            __t76.class = 0x00u8;
            __t76.r#type = 0x01u8;
            __t76
        },
        {
            let mut __t77: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t77.name = c"Acquire".as_ptr() as *mut u8;
            __t77.parse_args = (0x0ci32 as u32)
                | (0x10i32 as u32) << 1i32.wrapping_mul(5i32);
            __t77.runtime_args = (0x06i32 as u32)
                | (0x04i32 as u32) << 1i32.wrapping_mul(5i32);
            __t77.flags = ((0x1000i32 | 0x0400i32) as u32) as u16;
            __t77.object_type = 0x00u8;
            __t77.class = 0x00u8;
            __t77.r#type = 0x06u8;
            __t77
        },
        {
            let mut __t78: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t78.name = c"Signal".as_ptr() as *mut u8;
            __t78.parse_args = 0x0ci32 as u32;
            __t78.runtime_args = 0x03i32 as u32;
            __t78.flags = (0x1000i32 as u32) as u16;
            __t78.object_type = 0x00u8;
            __t78.class = 0x00u8;
            __t78.r#type = 0x01u8;
            __t78
        },
        {
            let mut __t79: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t79.name = c"Wait".as_ptr() as *mut u8;
            __t79.parse_args = (0x0ci32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t79.runtime_args = (0x06i32 as u32)
                | (0x03i32 as u32) << 1i32.wrapping_mul(5i32);
            __t79.flags = ((0x1000i32 | 0x0400i32) as u32) as u16;
            __t79.object_type = 0x00u8;
            __t79.class = 0x00u8;
            __t79.r#type = 0x06u8;
            __t79
        },
        {
            let mut __t80: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t80.name = c"Reset".as_ptr() as *mut u8;
            __t80.parse_args = 0x0ci32 as u32;
            __t80.runtime_args = 0x03i32 as u32;
            __t80.flags = (0x1000i32 as u32) as u16;
            __t80.object_type = 0x00u8;
            __t80.class = 0x00u8;
            __t80.r#type = 0x01u8;
            __t80
        },
        {
            let mut __t81: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t81.name = c"Release".as_ptr() as *mut u8;
            __t81.parse_args = 0x0ci32 as u32;
            __t81.runtime_args = 0x04i32 as u32;
            __t81.flags = (0x1000i32 as u32) as u16;
            __t81.object_type = 0x00u8;
            __t81.class = 0x00u8;
            __t81.r#type = 0x01u8;
            __t81
        },
        {
            let mut __t82: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t82.name = c"FromBCD".as_ptr() as *mut u8;
            __t82.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t82.runtime_args = (0x10i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t82.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t82.object_type = 0x00u8;
            __t82.class = 0x00u8;
            __t82.r#type = 0x04u8;
            __t82
        },
        {
            let mut __t83: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t83.name = c"ToBCD".as_ptr() as *mut u8;
            __t83.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t83.runtime_args = (0x10i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t83.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t83.object_type = 0x00u8;
            __t83.class = 0x00u8;
            __t83.r#type = 0x04u8;
            __t83
        },
        {
            let mut __t84: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t84.name = c"Unload".as_ptr() as *mut u8;
            __t84.parse_args = 0x0ci32 as u32;
            __t84.runtime_args = 0x05i32 as u32;
            __t84.flags = (0x1000i32 as u32) as u16;
            __t84.object_type = 0x00u8;
            __t84.class = 0x00u8;
            __t84.r#type = 0x01u8;
            __t84
        },
        {
            let mut __t85: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t85.name = c"Revision".as_ptr() as *mut u8;
            __t85.parse_args = 0x0i32 as u32;
            __t85.runtime_args = 0x0i32 as u32;
            __t85.flags = (0i32 as u32) as u16;
            __t85.object_type = 0x01u8;
            __t85.class = 0x02u8;
            __t85.r#type = 0x0du8;
            __t85
        },
        {
            let mut __t86: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t86.name = c"Debug".as_ptr() as *mut u8;
            __t86.parse_args = 0x0i32 as u32;
            __t86.runtime_args = 0x0i32 as u32;
            __t86.flags = (0i32 as u32) as u16;
            __t86.object_type = 0x14u8;
            __t86.class = 0x02u8;
            __t86.r#type = 0x0du8;
            __t86
        },
        {
            let mut __t87: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t87.name = c"Fatal".as_ptr() as *mut u8;
            __t87.parse_args = (0x01i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32);
            __t87.runtime_args = (0x06i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t87.flags = (0x1000i32 as u32) as u16;
            __t87.object_type = 0x00u8;
            __t87.class = 0x00u8;
            __t87.r#type = 0x09u8;
            __t87
        },
        {
            let mut __t88: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t88.name = c"OperationRegion".as_ptr() as *mut u8;
            __t88.parse_args = (0x08i32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 3i32.wrapping_mul(5i32);
            __t88.runtime_args = (0x06i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32);
            __t88.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32
                | 0x0020i32) as u32) as u16;
            __t88.object_type = 0x0au8;
            __t88.class = 0x03u8;
            __t88.r#type = 0x18u8;
            __t88
        },
        {
            let mut __t89: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t89.name = c"Field".as_ptr() as *mut u8;
            __t89.parse_args = (0x0bi32 as u32)
                | (0x09i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 3i32.wrapping_mul(5i32);
            __t89.runtime_args = 0xffffffffu32;
            __t89.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0010i32) as u32)
                as u16;
            __t89.object_type = 0x00u8;
            __t89.class = 0x03u8;
            __t89.r#type = 0x16u8;
            __t89
        },
        {
            let mut __t90: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t90.name = c"Device".as_ptr() as *mut u8;
            __t90.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ai32 as u32) << 2i32.wrapping_mul(5i32);
            __t90.runtime_args = 0xffffffffu32;
            __t90.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t90.object_type = 0x06u8;
            __t90.class = 0x03u8;
            __t90.r#type = 0x15u8;
            __t90
        },
        {
            let mut __t91: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t91.name = c"Processor".as_ptr() as *mut u8;
            __t91.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 4i32.wrapping_mul(5i32)
                | (0x0ai32 as u32) << 5i32.wrapping_mul(5i32);
            __t91.runtime_args = 0xffffffffu32;
            __t91.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t91.object_type = 0x0cu8;
            __t91.class = 0x03u8;
            __t91.r#type = 0x17u8;
            __t91
        },
        {
            let mut __t92: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t92.name = c"PowerResource".as_ptr() as *mut u8;
            __t92.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x10i32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x0ai32 as u32) << 4i32.wrapping_mul(5i32);
            __t92.runtime_args = 0xffffffffu32;
            __t92.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t92.object_type = 0x0bu8;
            __t92.class = 0x03u8;
            __t92.r#type = 0x17u8;
            __t92
        },
        {
            let mut __t93: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t93.name = c"ThermalZone".as_ptr() as *mut u8;
            __t93.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ai32 as u32) << 2i32.wrapping_mul(5i32);
            __t93.runtime_args = 0xffffffffu32;
            __t93.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t93.object_type = 0x0du8;
            __t93.class = 0x03u8;
            __t93.r#type = 0x15u8;
            __t93
        },
        {
            let mut __t94: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t94.name = c"IndexField".as_ptr() as *mut u8;
            __t94.parse_args = (0x0bi32 as u32)
                | (0x09i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x09i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 4i32.wrapping_mul(5i32);
            __t94.runtime_args = 0xffffffffu32;
            __t94.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0010i32) as u32)
                as u16;
            __t94.object_type = 0x00u8;
            __t94.class = 0x03u8;
            __t94.r#type = 0x16u8;
            __t94
        },
        {
            let mut __t95: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t95.name = c"BankField".as_ptr() as *mut u8;
            __t95.parse_args = (0x0bi32 as u32)
                | (0x09i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x09i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 4i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 5i32.wrapping_mul(5i32);
            __t95.runtime_args = 0x06i32 as u32;
            __t95.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0010i32 | 0x0020i32)
                as u32) as u16;
            __t95.object_type = 0x12u8;
            __t95.class = 0x03u8;
            __t95.r#type = 0x16u8;
            __t95
        },
        {
            let mut __t96: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t96.name = c"LNotEqual".as_ptr() as *mut u8;
            __t96.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t96.runtime_args = 0xffffffffu32;
            __t96.flags = ((0x1000i32 | 0x2000i32) as u32) as u16;
            __t96.object_type = 0x00u8;
            __t96.class = 0x07u8;
            __t96.r#type = 0x1bu8;
            __t96
        },
        {
            let mut __t97: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t97.name = c"LLessEqual".as_ptr() as *mut u8;
            __t97.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t97.runtime_args = 0xffffffffu32;
            __t97.flags = ((0x1000i32 | 0x2000i32) as u32) as u16;
            __t97.object_type = 0x00u8;
            __t97.class = 0x07u8;
            __t97.r#type = 0x1bu8;
            __t97
        },
        {
            let mut __t98: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t98.name = c"LGreaterEqual".as_ptr() as *mut u8;
            __t98.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32);
            __t98.runtime_args = 0xffffffffu32;
            __t98.flags = ((0x1000i32 | 0x2000i32) as u32) as u16;
            __t98.object_type = 0x00u8;
            __t98.class = 0x07u8;
            __t98.r#type = 0x1bu8;
            __t98
        },
        {
            let mut __t99: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t99.name = c"-NamePath-".as_ptr() as *mut u8;
            __t99.parse_args = 0x09i32 as u32;
            __t99.runtime_args = 0xffffffffu32;
            __t99.flags = ((0x0200i32 | 0x0080i32) as u32) as u16;
            __t99.object_type = 0x14u8;
            __t99.class = 0x02u8;
            __t99.r#type = 0x0cu8;
            __t99
        },
        {
            let mut __t100: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t100.name = c"-MethodCall-".as_ptr() as *mut u8;
            __t100.parse_args = 0x09i32 as u32;
            __t100.runtime_args = 0xffffffffu32;
            __t100.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32) as u32) as u16;
            __t100.object_type = 0x08u8;
            __t100.class = 0x09u8;
            __t100.r#type = 0x11u8;
            __t100
        },
        {
            let mut __t101: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t101.name = c"-ByteList-".as_ptr() as *mut u8;
            __t101.parse_args = 0x09i32 as u32;
            __t101.runtime_args = 0xffffffffu32;
            __t101.flags = (0i32 as u32) as u16;
            __t101.object_type = 0x00u8;
            __t101.class = 0x02u8;
            __t101.r#type = 0x0cu8;
            __t101
        },
        {
            let mut __t102: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t102.name = c"-ReservedField-".as_ptr() as *mut u8;
            __t102.parse_args = 0x09i32 as u32;
            __t102.runtime_args = 0xffffffffu32;
            __t102.flags = (0i32 as u32) as u16;
            __t102.object_type = 0x00u8;
            __t102.class = 0x07u8;
            __t102.r#type = 0x1bu8;
            __t102
        },
        {
            let mut __t103: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t103.name = c"-NamedField-".as_ptr() as *mut u8;
            __t103.parse_args = 0x09i32 as u32;
            __t103.runtime_args = 0xffffffffu32;
            __t103.flags = ((0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32) as u32)
                as u16;
            __t103.object_type = 0x00u8;
            __t103.class = 0x07u8;
            __t103.r#type = 0x1bu8;
            __t103
        },
        {
            let mut __t104: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t104.name = c"-AccessField-".as_ptr() as *mut u8;
            __t104.parse_args = 0x09i32 as u32;
            __t104.runtime_args = 0xffffffffu32;
            __t104.flags = (0i32 as u32) as u16;
            __t104.object_type = 0x00u8;
            __t104.class = 0x07u8;
            __t104.r#type = 0x1bu8;
            __t104
        },
        {
            let mut __t105: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t105.name = c"-StaticString".as_ptr() as *mut u8;
            __t105.parse_args = 0x09i32 as u32;
            __t105.runtime_args = 0xffffffffu32;
            __t105.flags = (0i32 as u32) as u16;
            __t105.object_type = 0x00u8;
            __t105.class = 0x07u8;
            __t105.r#type = 0x1bu8;
            __t105
        },
        {
            let mut __t106: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t106.name = c"-Return Value-".as_ptr() as *mut u8;
            __t106.parse_args = 0x0i32 as u32;
            __t106.runtime_args = 0x0i32 as u32;
            __t106.flags = ((0x1000i32 | 0x0400i32) as u32) as u16;
            __t106.object_type = 0x00u8;
            __t106.class = 0x08u8;
            __t106.r#type = 0x19u8;
            __t106
        },
        {
            let mut __t107: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t107.name = c"-UNKNOWN_OP-".as_ptr() as *mut u8;
            __t107.parse_args = 0x0i32 as u32;
            __t107.runtime_args = 0x0i32 as u32;
            __t107.flags = (0x1000i32 as u32) as u16;
            __t107.object_type = 0x1eu8;
            __t107.class = 0x0au8;
            __t107.r#type = 0x1bu8;
            __t107
        },
        {
            let mut __t108: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t108.name = c"-ASCII_ONLY-".as_ptr() as *mut u8;
            __t108.parse_args = 0x0i32 as u32;
            __t108.runtime_args = 0x0i32 as u32;
            __t108.flags = (0x1000i32 as u32) as u16;
            __t108.object_type = 0x00u8;
            __t108.class = 0x05u8;
            __t108.r#type = 0x1bu8;
            __t108
        },
        {
            let mut __t109: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t109.name = c"-PREFIX_ONLY-".as_ptr() as *mut u8;
            __t109.parse_args = 0x0i32 as u32;
            __t109.runtime_args = 0x0i32 as u32;
            __t109.flags = (0x1000i32 as u32) as u16;
            __t109.object_type = 0x00u8;
            __t109.class = 0x06u8;
            __t109.r#type = 0x1bu8;
            __t109
        },
        {
            let mut __t110: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t110.name = c"QwordConst".as_ptr() as *mut u8;
            __t110.parse_args = 0x11i32 as u32;
            __t110.runtime_args = 0xffffffffu32;
            __t110.flags = (0x2000i32 as u32) as u16;
            __t110.object_type = 0x01u8;
            __t110.class = 0x02u8;
            __t110.r#type = 0x0cu8;
            __t110
        },
        {
            let mut __t111: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t111.name = c"Package".as_ptr() as *mut u8;
            __t111.parse_args = (0x0bi32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x05i32 as u32) << 2i32.wrapping_mul(5i32);
            __t111.runtime_args = 0x06i32 as u32;
            __t111.flags = ((0x1000i32 | 0x0020i32) as u32) as u16;
            __t111.object_type = 0x04u8;
            __t111.class = 0x01u8;
            __t111.r#type = 0x13u8;
            __t111
        },
        {
            let mut __t112: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t112.name = c"ConcatenateResTemplate".as_ptr() as *mut u8;
            __t112.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t112.runtime_args = (0x0fi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t112.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t112.object_type = 0x00u8;
            __t112.class = 0x00u8;
            __t112.r#type = 0x07u8;
            __t112
        },
        {
            let mut __t113: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t113.name = c"Mod".as_ptr() as *mut u8;
            __t113.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t113.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32);
            __t113.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t113.object_type = 0x00u8;
            __t113.class = 0x00u8;
            __t113.r#type = 0x07u8;
            __t113
        },
        {
            let mut __t114: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t114.name = c"CreateQWordField".as_ptr() as *mut u8;
            __t114.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t114.runtime_args = (0x0ei32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t114.flags = ((0x1000i32 | 0x0200i32 | 0x0080i32 | 0x0020i32 | 0x0008i32)
                as u32) as u16;
            __t114.object_type = 0x0eu8;
            __t114.class = 0x01u8;
            __t114.r#type = 0x12u8;
            __t114
        },
        {
            let mut __t115: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t115.name = c"ToBuffer".as_ptr() as *mut u8;
            __t115.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t115.runtime_args = (0x10i32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t115.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t115.object_type = 0x00u8;
            __t115.class = 0x00u8;
            __t115.r#type = 0x04u8;
            __t115
        },
        {
            let mut __t116: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t116.name = c"ToDecimalString".as_ptr() as *mut u8;
            __t116.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t116.runtime_args = (0x10i32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t116.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t116.object_type = 0x00u8;
            __t116.class = 0x00u8;
            __t116.r#type = 0x04u8;
            __t116
        },
        {
            let mut __t117: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t117.name = c"ToHexString".as_ptr() as *mut u8;
            __t117.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t117.runtime_args = (0x10i32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t117.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t117.object_type = 0x00u8;
            __t117.class = 0x00u8;
            __t117.r#type = 0x04u8;
            __t117
        },
        {
            let mut __t118: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t118.name = c"ToInteger".as_ptr() as *mut u8;
            __t118.parse_args = (0x0ei32 as u32)
                | (0x0di32 as u32) << 1i32.wrapping_mul(5i32);
            __t118.runtime_args = (0x10i32 as u32)
                | (0x0ai32 as u32) << 1i32.wrapping_mul(5i32);
            __t118.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t118.object_type = 0x00u8;
            __t118.class = 0x00u8;
            __t118.r#type = 0x04u8;
            __t118
        },
        {
            let mut __t119: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t119.name = c"ToString".as_ptr() as *mut u8;
            __t119.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 2i32.wrapping_mul(5i32);
            __t119.runtime_args = (0x10i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x08i32 as u32) << 2i32.wrapping_mul(5i32);
            __t119.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t119.object_type = 0x00u8;
            __t119.class = 0x00u8;
            __t119.r#type = 0x07u8;
            __t119
        },
        {
            let mut __t120: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t120.name = c"CopyObject".as_ptr() as *mut u8;
            __t120.parse_args = (0x0ei32 as u32)
                | (0x12i32 as u32) << 1i32.wrapping_mul(5i32);
            __t120.runtime_args = (0x11i32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32);
            __t120.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32) as u32) as u16;
            __t120.object_type = 0x00u8;
            __t120.class = 0x00u8;
            __t120.r#type = 0x04u8;
            __t120
        },
        {
            let mut __t121: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t121.name = c"Mid".as_ptr() as *mut u8;
            __t121.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0di32 as u32) << 3i32.wrapping_mul(5i32);
            __t121.runtime_args = (0x0fi32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x06i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x09i32 as u32) << 3i32.wrapping_mul(5i32);
            __t121.flags = ((0x1000i32 | 0x0800i32 | 0x0400i32 | 0x2000i32) as u32)
                as u16;
            __t121.object_type = 0x00u8;
            __t121.class = 0x00u8;
            __t121.r#type = 0x0au8;
            __t121
        },
        {
            let mut __t122: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t122.name = c"Continue".as_ptr() as *mut u8;
            __t122.parse_args = 0x0i32 as u32;
            __t122.runtime_args = 0xffffffffu32;
            __t122.flags = (0i32 as u32) as u16;
            __t122.object_type = 0x00u8;
            __t122.class = 0x04u8;
            __t122.r#type = 0x14u8;
            __t122
        },
        {
            let mut __t123: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t123.name = c"LoadTable".as_ptr() as *mut u8;
            __t123.parse_args = (0x0ei32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 4i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 5i32.wrapping_mul(5i32);
            __t123.runtime_args = (0x01i32 as u32)
                | (0x07i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 3i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 4i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 5i32.wrapping_mul(5i32);
            __t123.flags = ((0x1000i32 | 0x0400i32) as u32) as u16;
            __t123.object_type = 0x00u8;
            __t123.class = 0x00u8;
            __t123.r#type = 0x0bu8;
            __t123
        },
        {
            let mut __t124: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t124.name = c"DataTableRegion".as_ptr() as *mut u8;
            __t124.parse_args = (0x08i32 as u32)
                | (0x0ei32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 2i32.wrapping_mul(5i32)
                | (0x0ei32 as u32) << 3i32.wrapping_mul(5i32);
            __t124.runtime_args = (0x07i32 as u32)
                | (0x07i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 2i32.wrapping_mul(5i32);
            __t124.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32
                | 0x0020i32) as u32) as u16;
            __t124.object_type = 0x0au8;
            __t124.class = 0x03u8;
            __t124.r#type = 0x18u8;
            __t124
        },
        {
            let mut __t125: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t125.name = c"[EvalSubTree]".as_ptr() as *mut u8;
            __t125.parse_args = (0x0bi32 as u32)
                | (0x08i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x0fi32 as u32) << 2i32.wrapping_mul(5i32);
            __t125.runtime_args = 0xffffffffu32;
            __t125.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32) as u32)
                as u16;
            __t125.object_type = 0x00u8;
            __t125.class = 0x03u8;
            __t125.r#type = 0x15u8;
            __t125
        },
        {
            let mut __t126: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t126.name = c"Timer".as_ptr() as *mut u8;
            __t126.parse_args = 0x0i32 as u32;
            __t126.runtime_args = 0x0i32 as u32;
            __t126.flags = ((0x0400i32 | 0x4000i32) as u32) as u16;
            __t126.object_type = 0x00u8;
            __t126.class = 0x00u8;
            __t126.r#type = 0x00u8;
            __t126
        },
        {
            let mut __t127: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t127.name = c"-ConnectField-".as_ptr() as *mut u8;
            __t127.parse_args = 0x09i32 as u32;
            __t127.runtime_args = 0xffffffffu32;
            __t127.flags = (0x1000i32 as u32) as u16;
            __t127.object_type = 0x00u8;
            __t127.class = 0x07u8;
            __t127.r#type = 0x1bu8;
            __t127
        },
        {
            let mut __t128: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t128.name = c"-ExtAccessField-".as_ptr() as *mut u8;
            __t128.parse_args = 0x09i32 as u32;
            __t128.runtime_args = 0xffffffffu32;
            __t128.flags = (0i32 as u32) as u16;
            __t128.object_type = 0x00u8;
            __t128.class = 0x07u8;
            __t128.r#type = 0x1bu8;
            __t128
        },
        {
            let mut __t129: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t129.name = c"External".as_ptr() as *mut u8;
            __t129.parse_args = (0x08i32 as u32)
                | (0x01i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x01i32 as u32) << 2i32.wrapping_mul(5i32);
            __t129.runtime_args = (0x06i32 as u32)
                | (0x06i32 as u32) << 1i32.wrapping_mul(5i32)
                | (0x07i32 as u32) << 2i32.wrapping_mul(5i32);
            __t129.flags = ((0x1000i32 | 0x0200i32 | 0x0100i32 | 0x0080i32 | 0x0040i32)
                as u32) as u16;
            __t129.object_type = 0x00u8;
            __t129.class = 0x03u8;
            __t129.r#type = 0x17u8;
            __t129
        },
        {
            let mut __t130: acpi_opcode_info = unsafe { core::mem::zeroed() };
            __t130.name = c"Comment".as_ptr() as *mut u8;
            __t130.parse_args = (0x01i32 as u32)
                | (0x14i32 as u32) << 1i32.wrapping_mul(5i32);
            __t130.runtime_args = 0xffffffffu32;
            __t130.flags = (0x2000i32 as u32) as u16;
            __t130.object_type = 0x02u8;
            __t130.class = 0x02u8;
            __t130.r#type = 0x0cu8;
            __t130
        },
    ],
);

static _acpi_module_name: [u8; 9] = *b"psopcode\0";

// NAME:        acpi_gbl_aml_op_info
//
// DESCRIPTION: Opcode table. Each entry contains <opcode, type, name, operands>
//              The name is a simple ascii string, the operand specifier is an
//              ascii string with one letter per operand. The letter specifies
//              the operand type.
//
// * Summary of opcode types/flags
// *
//
// Opcodes that have associated namespace objects (AML_NSOBJECT flag)
//
// AML_SCOPE_OP
// AML_DEVICE_OP
// AML_THERMAL_ZONE_OP
// AML_METHOD_OP
// AML_POWER_RESOURCE_OP
// AML_PROCESSOR_OP
// AML_FIELD_OP
// AML_INDEX_FIELD_OP
// AML_BANK_FIELD_OP
// AML_NAME_OP
// AML_ALIAS_OP
// AML_MUTEX_OP
// AML_EVENT_OP
// AML_REGION_OP
// AML_CREATE_FIELD_OP
// AML_CREATE_BIT_FIELD_OP
// AML_CREATE_BYTE_FIELD_OP
// AML_CREATE_WORD_FIELD_OP
// AML_CREATE_DWORD_FIELD_OP
// AML_CREATE_QWORD_FIELD_OP
// AML_INT_NAMEDFIELD_OP
// AML_INT_METHODCALL_OP
// AML_INT_NAMEPATH_OP
//
//  Opcodes that are "namespace" opcodes (AML_NSOPCODE flag)
//
// AML_SCOPE_OP
// AML_DEVICE_OP
// AML_THERMAL_ZONE_OP
// AML_METHOD_OP
// AML_POWER_RESOURCE_OP
// AML_PROCESSOR_OP
// AML_FIELD_OP
// AML_INDEX_FIELD_OP
// AML_BANK_FIELD_OP
// AML_NAME_OP
// AML_ALIAS_OP
// AML_MUTEX_OP
// AML_EVENT_OP
// AML_REGION_OP
// AML_INT_NAMEDFIELD_OP
//
//  Opcodes that have an associated namespace node (AML_NSNODE flag)
//
// AML_SCOPE_OP
// AML_DEVICE_OP
// AML_THERMAL_ZONE_OP
// AML_METHOD_OP
// AML_POWER_RESOURCE_OP
// AML_PROCESSOR_OP
// AML_NAME_OP
// AML_ALIAS_OP
// AML_MUTEX_OP
// AML_EVENT_OP
// AML_REGION_OP
// AML_CREATE_FIELD_OP
// AML_CREATE_BIT_FIELD_OP
// AML_CREATE_BYTE_FIELD_OP
// AML_CREATE_WORD_FIELD_OP
// AML_CREATE_DWORD_FIELD_OP
// AML_CREATE_QWORD_FIELD_OP
// AML_INT_NAMEDFIELD_OP
// AML_INT_METHODCALL_OP
// AML_INT_NAMEPATH_OP
//
//  Opcodes that define named ACPI objects (AML_NAMED flag)
//
// AML_SCOPE_OP
// AML_DEVICE_OP
// AML_THERMAL_ZONE_OP
// AML_METHOD_OP
// AML_POWER_RESOURCE_OP
// AML_PROCESSOR_OP
// AML_NAME_OP
// AML_ALIAS_OP
// AML_MUTEX_OP
// AML_EVENT_OP
// AML_REGION_OP
// AML_INT_NAMEDFIELD_OP
//
//  Opcodes that contain executable AML as part of the definition that
//  must be deferred until needed
//
// AML_METHOD_OP
// AML_VARIABLE_PACKAGE_OP
// AML_CREATE_FIELD_OP
// AML_CREATE_BIT_FIELD_OP
// AML_CREATE_BYTE_FIELD_OP
// AML_CREATE_WORD_FIELD_OP
// AML_CREATE_DWORD_FIELD_OP
// AML_CREATE_QWORD_FIELD_OP
// AML_REGION_OP
// AML_BUFFER_OP
//
//  Field opcodes
//
// AML_CREATE_FIELD_OP
// AML_FIELD_OP
// AML_INDEX_FIELD_OP
// AML_BANK_FIELD_OP
//
//  Field "Create" opcodes
//
// AML_CREATE_FIELD_OP
// AML_CREATE_BIT_FIELD_OP
// AML_CREATE_BYTE_FIELD_OP
// AML_CREATE_WORD_FIELD_OP
// AML_CREATE_DWORD_FIELD_OP
// AML_CREATE_QWORD_FIELD_OP
//
// Master Opcode information table. A summary of everything we know about each
// opcode, all in one place.
// [Begin] no source code translation
//
// Index           Name                 Parser Args               Interpreter Args                ObjectType                    Class                      Type                  Flags
// 00
// 01
// 02
// 03
// 04
// 05
// 06
// 07
// 08
// 09
// 0A
// 0B
// 0C
// 0D
// 0E
// 0F
// 10
// 11
// 12
// 13
// 14
// 15
// 16
// 17
// 18
// 19
// 1A
// 1B
// 1C
// 1D
// 1E
// 1F
// 20
// 21
// 22
// 23
// 24
// 25
// 26
// 27
// 28
// 29
// 2A
// 2B
// 2C
// 2D
// 2E
// 2F
// 30
// 31
// 32
// 33
// 34
// 35
// 36
// 37
// 38
// 39
// 3A
// 3B
// 3C
// 3D
// 3E
// 3F
// 40
// 41
// 42
// 43
// 44
// 45
// Prefixed opcodes (Two-byte opcodes with a prefix op)
// 46
// 47
// 48
// 49
// 4A
// 4B
// 4C
// 4D
// 4E
// 4F
// 50
// 51
// 52
// 53
// 54
// 55
// 56
// 57
// 58
// 59
// 5A
// 5B
// 5C
// 5D
// 5E
// 5F
// Internal opcodes that map to invalid AML opcodes
// 60
// 61
// 62
// 63
// 64
// 65
// 66
// 67
// 68
// 69
// 6A
// 6B
// 6C
// 6D
// ACPI 2.0 opcodes
// 6E
// 6F
// Var
// 70
// 71
// 72
// 73
// 74
// 75
// 76
// 77
// 78
// 79
// 7A
// 7B
// 7C
// 7D
// ACPI 3.0 opcodes
// 7E
// ACPI 5.0 opcodes
// 7F
// 80
// ACPI 6.0 opcodes
// 81
// 82
// [End] no source code translation !
