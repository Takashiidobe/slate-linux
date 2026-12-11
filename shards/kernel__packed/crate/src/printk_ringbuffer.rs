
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
//! SPDX-License-Identifier: GPL-2.0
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
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
//! __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
//! the symbol table so that objtool can reference it when it generates the
//! .static_call_sites section.
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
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
//! restart by calling sys_restart_syscall
//! cpumask_bits - get the bits in a cpumask
//! @maskp: the struct cpumask *
//!
//! You should only assume nr_cpu_ids bits of this mask are valid.  This is
//! a macro so it's const-correct.
//! ZONE_MOVABLE allowed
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
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! These constants are defined in the MSan LLVM instrumentation pass.
//! ignore signal
//! bit-flags
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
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
//! Dependency order vs. p above.
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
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
//! wait_queue_entry::flags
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
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
//! Suits me
//! __MAX_NR_ZONES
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
//! group exit in progress
//! the maximum size of a formatted record (i.e. with prefix added
//! per line and dropped messages or in extended message format)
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
// "apic" Onboard APIC
// "sse"
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "popcnt" POPCNT instruction
// "3dnowprefetch" 3DNow prefetch instructions
// "pti" Kernel Page Table Isolation enabled
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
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
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
// Argument list too long
// Try again
// Out of memory
// Bad address
// Device or resource busy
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
// Operations for contexts that are safe from preemption/interrupts.  These
// operations verify that preemption is disabled.
// Operations with implied preemption/interrupt protection.  These
// operations can be used without worrying about preemption or interrupt.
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
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
// Extracts the PFN from a (pte|pmd|pud|pgd)val_t of a 4KB page
// Extracts the flags from a (pte|pmd|pud|pgd)val_t
// This includes the protection key value.
// No need to mask any bits for !PAE
// An exchange-type operation, which takes a value and a pointer, and
// returns the old value.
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
// signal notifications exist
// rescheduling necessary
// re-arm the timer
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
// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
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
// Same as rb_first(), but O(1)
// 256 bytes including ->parent
// 256 bytes
// 240 bytes
// Add a ktime_t variable and a scalar nanosecond value.
// res = kt + nsval:
// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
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
// the maximum size allowed to be reserved for a record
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
/// @a is a power of 2 value
macro_rules! ALIGN__2 {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x, $a)
    };
}

/// @a is a power of 2 value
macro_rules! ALIGN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL__2!($x, $a)
    };
}

/// Initiating Logical Value Overflows
///
/// Both logical position (lpos) and ID values can be mapped to array indexes
/// but may experience overflows during the lifetime of the system. To ensure
/// that printk_ringbuffer can handle the overflows for these types, initial
/// values are chosen that map to the correct initial array indexes, but will
/// result in overflows soon.
///
///   BLK0_LPOS
///     The initial @head_lpos and @tail_lpos for data rings. It is at index
///     0 and the lpos value is such that it will overflow on the first wrap.
///
///   DESC0_ID
///     The initial @head_id and @tail_id for the desc ring. It is at the last
///     index of the descriptor array (see Req3 above) and the ID value is such
///     that it will overflow on the second wrap.
macro_rules! BLK0_LPOS {
    ($sz_bits:expr) => {
        _DATA_SIZE!($sz_bits).wrapping_neg()
    };
}

macro_rules! BLK_DATALESS {
    ($blk:expr) => {
        (unsafe { LPOS_DATALESS!((*$blk).begin) }) != 0
            && (unsafe { LPOS_DATALESS!((*$blk).next) }) != 0
    };
}

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

/// Determine the data array index from a logical position.
macro_rules! DATA_INDEX {
    ($data_ring:expr, $lpos:expr) => {
        ($lpos) & DATA_SIZE_MASK!($data_ring)
    };
}

macro_rules! DATA_SIZE_MASK {
    ($data_ring:expr) => {
        DATA_SIZE!($data_ring).wrapping_sub(1)
    };
}

macro_rules! DATA_SIZE {
    ($data_ring:expr) => {
        unsafe { _DATA_SIZE!((*$data_ring).size_bits) }
    };
}

/// Get the logical position at index 0 of the current wrap.
macro_rules! DATA_THIS_WRAP_START_LPOS {
    ($data_ring:expr, $lpos:expr) => {
        ($lpos) & !DATA_SIZE_MASK!($data_ring)
    };
}

/// Determine how many times the data array has wrapped.
macro_rules! DATA_WRAPS {
    ($data_ring:expr, $lpos:expr) => {
        ($lpos) >> unsafe { (*$data_ring).size_bits }
    };
}

macro_rules! DESC0_ID {
    ($ct_bits:expr) => {
        DESC_ID!(_DESCS_COUNT!($ct_bits).wrapping_add(1).wrapping_neg())
    };
}

macro_rules! DESC0_SV {
    ($ct_bits:expr) => {
        DESC_SV!(DESC0_ID!($ct_bits), desc_reusable)
    };
}

macro_rules! DESCS_COUNT_MASK {
    ($desc_ring:expr) => {
        DESCS_COUNT!($desc_ring).wrapping_sub(1)
    };
}

macro_rules! DESCS_COUNT {
    ($desc_ring:expr) => {
        unsafe { _DESCS_COUNT!((*$desc_ring).count_bits) }
    };
}

/// Get the ID for the same index of the previous wrap as the given ID.
macro_rules! DESC_ID_PREV_WRAP {
    ($desc_ring:expr, $id:expr) => {
        DESC_ID!($id.wrapping_sub(DESCS_COUNT!($desc_ring)))
    };
}

macro_rules! DESC_ID {
    ($sv:expr) => {
        ($sv) & !(3u64 << 64i32.wrapping_sub(2i32))
    };
}

macro_rules! DESC_ID__2 {
    ($sv:expr) => {
        (($sv) as u64) & !(3u64 << 64i32.wrapping_sub(2i32))
    };
}

/// Determine the desc array index from an ID or sequence number.
macro_rules! DESC_INDEX {
    ($desc_ring:expr, $n:expr) => {
        ($n) & DESCS_COUNT_MASK!($desc_ring)
    };
}

macro_rules! DESC_STATE {
    ($sv:expr) => {
        3 & ($sv) >> 64i32.wrapping_sub(2i32)
    };
}

macro_rules! DESC_SV {
    ($id:expr, $state:expr) => {
        (($state) as u64) << 64i32.wrapping_sub(2i32) | $id
    };
}

const EINVAL: i32 = 22i32;

const EMPTY_LINE_LPOS: i32 = 0x3i32;

const ENOENT: i32 = 2i32;

const FAILED_LPOS: i32 = 0x1i32;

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

/// Determine if a logical position refers to a data-less block.
macro_rules! LPOS_DATALESS {
    ($lpos:expr) => {
        ($lpos) & 1
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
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

macro_rules! _DATA_SIZE {
    ($sz_bits:expr) => {
        1u64 << $sz_bits
    };
}

macro_rules! _DESCS_COUNT {
    ($ct_bits:expr) => {
        1u64 << $ct_bits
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

macro_rules! __ALIGN_KERNEL_MASK {
    ($x:expr, $mask:expr) => {
        $x.wrapping_add($mask) & !$mask
    };
}

macro_rules! __ALIGN_KERNEL {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u32).wrapping_sub(1))
    };
}

macro_rules! __ALIGN_KERNEL__2 {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u64).wrapping_sub(1))
    };
}

macro_rules! __READ_ONCE__2 {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i64) }
    };
}

macro_rules! __WRITE_ONCE__11 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i64, $val)
        };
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

macro_rules! __cmp_once__2 {
    ($type:ty, $x:expr, $y:expr) => {
        {
            let mut __v: $type;
            let __UNIQUE_ID_x__1: $type = $x;
            let __UNIQUE_ID_y__1: $type = ($y) as $type;
            __v = if __UNIQUE_ID_x__1 < __UNIQUE_ID_y__1 {
                __UNIQUE_ID_x__1
            } else {
                __UNIQUE_ID_y__1
            };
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
macro_rules! __native_word__65 {
    () => {
        ((const { core::mem::size_of::<__SlateRecord_types_h_195>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<__SlateRecord_types_h_195>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<__SlateRecord_types_h_195>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<__SlateRecord_types_h_195>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__14 {
    () => {
        ((const { core::mem::size_of::<i64>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

macro_rules! __printk_index_emit {
    () => {};
}

macro_rules! __smp_mb__after_atomic {
    () => {};
}

macro_rules! __u64seq_to_ulseq {
    ($u64seq:expr) => {
        $u64seq
    };
}

macro_rules! __ulseq_to_u64seq {
    ($ulseq:expr) => {
        $ulseq
    };
}

macro_rules! absolute_pointer {
    ($val:expr) => {
        RELOC_HIDE!(($val) as *mut (), 0i32)
    };
}

macro_rules! kcsan_check_atomic_read {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 2i32);
    };
}

macro_rules! kcsan_check_atomic_read_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 2i32 | 1i32 << 0i32 | 1i32 << 1i32);
    };
}

macro_rules! kcsan_check_atomic_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(
            absolute_pointer!($ptr) as *const (),
            $size,
            1i32 << 2i32 | 1i32 << 0i32,
        );
    };
}

/// kcsan_check_read_write - check regular read-write access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_read_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 1i32 | 1i32 << 0i32);
    };
}

macro_rules! kcsan_mb {
    () => {};
}

macro_rules! kcsan_release {
    () => {};
}

macro_rules! kcsan_rmb {
    () => {};
}

macro_rules! local_irq_restore {
    ($flags:expr) => {
        raw_local_irq_restore!($flags);
    };
}

macro_rules! local_irq_save {
    ($flags:expr) => {
        raw_local_irq_save!($flags);
    };
}

/// min_t - return minimum of two values, using the specified type
/// @type: data type to use
/// @x: first value
/// @y: second value
macro_rules! min_t__2 {
    ($type:ty, $x:expr, $y:expr) => {
        __cmp_once__2!($type, $x, $y)
    };
}

macro_rules! printk_index_wrap {
    ($_fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, $($__VA_ARGS__,)*) };
    };
}

macro_rules! raw_check_bogus_irq_restore {
    () => {};
}

macro_rules! raw_local_irq_restore {
    ($flags:expr) => {
        typecheck!(u64);
        raw_check_bogus_irq_restore!();
        arch_local_irq_restore($flags);
    };
}

macro_rules! raw_local_irq_save {
    ($flags:expr) => {
        typecheck!(u64);
        $flags = arch_local_irq_save();
    };
}

/// Check at compile time that something is of a particular type.
/// Always evaluates to 1 so you may use it easily in comparisons.
macro_rules! typecheck {
    ($type:ty) => {
        let mut __v: i32;
        let mut __dummy: $type = 0;
        let mut __dummy2: $type = 0;
        core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
        __v = 1;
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
    static mut debug_non_panic_cpus: bool;
    static mut legacy_allow_panic_sync: bool;
    fn panic_on_this_cpu() -> bool;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __cmpxchg_wrong_size();
    fn __compiletime_assert_9();
    fn __compiletime_assert_10();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memchr(arg0: *const (), arg1: i32, arg2: u64) -> *mut ();
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_195 {
    counter: i64,
}

impl __SlateRecord_types_h_195 {
    const ZERO: Self = Self {
        counter: 0i64,
    };
}

fn kasan_check_read(p: *const (), size: u32) -> bool {
    true
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

fn kasan_check_write(p: *const (), size: u32) -> bool {
    true
}

fn kcsan_check_access(ptr: *const (), size: u64, r#type: i32) {}

// kcsan_check_read - check regular read access for races
//
// @ptr: address of access
// @size: size of access
// kcsan_check_write - check regular write access for races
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
#[inline(always)]
fn instrument_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_read_write!(v, size);
}

#[inline(always)]
fn instrument_atomic_check_alignment(v: *const (), size: u64) {
    if IS_ENABLED!() != 0 {
        let mut mask: u32 = size.wrapping_sub(1) as u32;
        if IS_ENABLED!() != 0 {
            mask = ((mask as u64)
                & (core::mem::size_of::<__SlateRecord_instrumented_h_66>() as u64)
                    .wrapping_sub(1)) as u32;
        }
        let __ret_warn_on: i32 = ((v as u64) & (mask as u64) != 0) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "2: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 2b - ., 3; .popsection\n# {0}",
                    const 2i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_instrument_atomic_check_alignment_0,
                    sym __slate_asm_string_instrument_atomic_check_alignment_1,
                    const 67i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "3: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 3b - ., 4; .popsection\n# {0}",
                    const 3i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
}

#[inline(always)]
fn instrument_atomic_read(v: *const (), size: u64) {
    kasan_check_read(v, size as u32);
    kcsan_check_atomic_read!(v, size);
    instrument_atomic_check_alignment(v, size);
}

#[inline(always)]
fn instrument_atomic_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_write!(v, size);
    instrument_atomic_check_alignment(v, size);
}

#[inline(always)]
fn instrument_atomic_read_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_atomic_read_write!(v, size);
    instrument_atomic_check_alignment(v, size);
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

#[inline(always)]
fn native_irq_disable() {
    unsafe {
        core::arch::asm!("cli", options(nostack, att_syntax));
    }
}

const desc_miss: i32 = -1;

const desc_reserved: i32 = 0;

const desc_committed: i32 = 1;

const desc_finalized: i32 = 2;

const desc_reusable: i32 = 3;

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits26U0 {
        #[bits(5)]
        pub flags: u8,
        #[bits(3)]
        pub level: u8,
    }
}

#[inline(always)]
fn native_irq_enable() {
    unsafe {
        core::arch::asm!("sti", options(nostack, att_syntax));
    }
}

#[inline(always)]
fn arch_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    unsafe { __READ_ONCE__2!((*v).counter) }
}

#[inline(always)]
fn arch_atomic64_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    unsafe {
        __WRITE_ONCE__11!((*v).counter, i);
    }
}

#[inline(always)]
fn arch_atomic64_inc(v: *mut __SlateRecord_types_h_195) {
    unsafe {
        core::arch::asm!(
            "lock incq ({0:r})\n# {1}",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            in(reg) core::ptr::addr_of!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn arch_atomic64_cmpxchg(v: *mut __SlateRecord_types_h_195, old: i64, new: i64) -> i64 {
    let mut __v0: i64;
    let mut __ret: i64 = 0;
    let __old: i64 = old;
    let __new: i64 = new;
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u8
            };
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            let __ptr: *mut u16 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u16
            };
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgw {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            let __ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u32
            };
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgl {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            let __ptr: *mut u64 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u64
            };
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgq {1:r}, ({0:r})",
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __ret,
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    __v0 = __ret;
    __v0
}

#[inline(always)]
fn arch_atomic64_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    let mut __v0: i64;
    let mut success: bool = false;
    let _old: *mut i64 = old;
    let mut __old: i64 = unsafe { *_old };
    let __new: i64 = new;
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u8
            };
            let __t0: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t0,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t0 != 0;
        }
        2 => {
            let __ptr: *mut u16 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u16
            };
            let __t1: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgw {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t1,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t1 != 0;
        }
        4 => {
            let __ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u32
            };
            let __t2: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgl {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t2,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t2 != 0;
        }
        8 => {
            let __ptr: *mut u64 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u64
            };
            let __t3: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgq {2:r}, ({1:r})\nsetz {0}",
                    lateout(reg_byte) __t3,
                    in(reg) __ptr,
                    in(reg) __new,
                    inlateout("ax") __old => __old,
                    options(nostack, att_syntax),
                );
            }
            success = __t3 != 0;
        }
        _ => {
            unsafe { __cmpxchg_wrong_size() };
        }
    }
    if unlikely__2!(!success) != 0 {
        unsafe {
            *_old = __old;
        }
    }
    __v0 = success as i64;
    __v0 != 0
}

#[inline(always)]
fn raw_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    arch_atomic64_read(v)
}

#[inline(always)]
fn raw_atomic64_read_acquire(v: *const __SlateRecord_types_h_195) -> i64 {
    let mut ret: i64 = 0;
    if __native_word__65!() {
        let mut __v0: i64;
        let mut __v1: i64;
        if !(__native_word__14!()
            || ((const { core::mem::size_of::<i64>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_9() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(core::ptr::addr_of!((*v).counter) as *const i64)
        };
        let ___p1: i64 = __v1;
        if !__native_word__14!() {
            unsafe { __compiletime_assert_10() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v0 = ___p1;
        ret = __v0;
    } else {
        ret = raw_atomic64_read(v);
        kcsan_mb!();
        __smp_mb__after_atomic!();
    }
    ret
}

#[inline(always)]
fn raw_atomic64_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    arch_atomic64_set(v, i);
}

#[inline(always)]
fn raw_atomic64_inc(v: *mut __SlateRecord_types_h_195) {
    arch_atomic64_inc(v);
}

#[inline(always)]
fn raw_atomic64_cmpxchg(v: *mut __SlateRecord_types_h_195, old: i64, new: i64) -> i64 {
    arch_atomic64_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic64_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: i64,
    new: i64,
) -> i64 {
    arch_atomic64_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic64_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    arch_atomic64_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic64_try_cmpxchg_release(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    arch_atomic64_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic64_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    arch_atomic64_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic_long_read(v: *const __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_read(v)
}

#[inline(always)]
fn raw_atomic_long_read_acquire(v: *const __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_read_acquire(v)
}

#[inline(always)]
fn raw_atomic_long_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    raw_atomic64_set(v, i);
}

#[inline(always)]
fn raw_atomic_long_inc(v: *mut __SlateRecord_types_h_195) {
    raw_atomic64_inc(v);
}

#[inline(always)]
fn raw_atomic_long_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: i64,
    new: i64,
) -> i64 {
    raw_atomic64_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic_long_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: i64,
    new: i64,
) -> i64 {
    raw_atomic64_cmpxchg_relaxed(v, old, new)
}

#[inline(always)]
fn raw_atomic_long_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    raw_atomic64_try_cmpxchg(v, old as *mut i64, new)
}

#[inline(always)]
fn raw_atomic_long_try_cmpxchg_release(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    raw_atomic64_try_cmpxchg_release(v, old as *mut i64, new)
}

#[inline(always)]
fn raw_atomic_long_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    raw_atomic64_try_cmpxchg_relaxed(v, old as *mut i64, new)
}

#[inline(always)]
fn atomic_long_read(v: *const __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_read(v)
}

#[inline(always)]
fn atomic_long_read_acquire(v: *const __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_read_acquire(v)
}

#[inline(always)]
fn atomic_long_set(v: *mut __SlateRecord_types_h_195, i: i64) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_set(v, i);
}

#[inline(always)]
fn atomic_long_inc(v: *mut __SlateRecord_types_h_195) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_inc(v);
}

#[inline(always)]
fn atomic_long_cmpxchg(v: *mut __SlateRecord_types_h_195, old: i64, new: i64) -> i64 {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_cmpxchg(v, old, new)
}

#[inline(always)]
fn atomic_long_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: i64,
    new: i64,
) -> i64 {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_cmpxchg_relaxed(v, old, new)
}

#[inline(always)]
fn atomic_long_try_cmpxchg(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    instrument_read_write(old as *const (), core::mem::size_of::<i64>() as u64);
    raw_atomic_long_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn atomic_long_try_cmpxchg_release(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    kcsan_release!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    instrument_read_write(old as *const (), core::mem::size_of::<i64>() as u64);
    raw_atomic_long_try_cmpxchg_release(v, old, new)
}

#[inline(always)]
fn atomic_long_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_195,
    old: *mut i64,
    new: i64,
) -> bool {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    instrument_read_write(old as *const (), core::mem::size_of::<i64>() as u64);
    raw_atomic_long_try_cmpxchg_relaxed(v, old, new)
}

#[inline(always)]
fn arch_local_save_flags() -> u64 {
    native_save_fl()
}

#[inline(always)]
fn arch_local_irq_disable() {
    native_irq_disable();
}

#[inline(always)]
fn arch_local_irq_enable() {
    native_irq_enable();
}

#[inline(always)]
fn arch_local_irq_save() -> u64 {
    let flags: u64 = arch_local_save_flags();
    arch_local_irq_disable();
    flags
}

#[inline(always)]
fn arch_irqs_disabled_flags(flags: u64) -> i32 {
    (flags & X86_EFLAGS_IF!() == 0) as i32
}

#[inline(always)]
fn arch_local_irq_restore(flags: u64) {
    if arch_irqs_disabled_flags(flags) == 0 {
        arch_local_irq_enable();
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_printk_info {
    subsystem: [u8; 16],
    device: [u8; 48],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct printk_info {
    seq: u64,
    ts_nsec: u64,
    text_len: u16,
    facility: u8,
    __slate_bits_0: __slate_bits::__SlateBits26U0,
    caller_id: u32,
    dev_info: dev_printk_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct printk_record {
    info: *mut printk_info,
    text_buf: *mut u8,
    text_buf_size: u32,
}

impl printk_record {
    const ZERO: Self = Self {
        info: core::ptr::null_mut(),
        text_buf: core::ptr::null_mut(),
        text_buf_size: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct prb_data_blk_lpos {
    begin: u64,
    next: u64,
}

impl prb_data_blk_lpos {
    const ZERO: Self = Self {
        begin: 0u64,
        next: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct prb_desc {
    state_var: __SlateRecord_types_h_195,
    text_blk_lpos: prb_data_blk_lpos,
}

impl prb_desc {
    const ZERO: Self = Self {
        state_var: __SlateRecord_types_h_195::ZERO,
        text_blk_lpos: prb_data_blk_lpos::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct prb_data_ring {
    size_bits: u32,
    data: *mut u8,
    head_lpos: __SlateRecord_types_h_195,
    tail_lpos: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct prb_desc_ring {
    count_bits: u32,
    descs: *mut prb_desc,
    infos: *mut printk_info,
    head_id: __SlateRecord_types_h_195,
    tail_id: __SlateRecord_types_h_195,
    last_finalized_seq: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct printk_ringbuffer {
    desc_ring: prb_desc_ring,
    text_data_ring: prb_data_ring,
    fail: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct prb_reserved_entry {
    rb: *mut printk_ringbuffer,
    irqflags: u64,
    id: u64,
    text_space: u32,
}

fn prb_rec_init_rd(
    r: &mut printk_record,
    info: *mut printk_info,
    text_buf: *mut u8,
    text_buf_size: u32,
) {
    (*r).info = info;
    (*r).text_buf = text_buf;
    (*r).text_buf_size = text_buf_size;
}

// DOC: printk_ringbuffer overview
//
// Data Structure
// The printk_ringbuffer is made up of 2 internal ringbuffers:
//
//   desc_ring
//     A ring of descriptors and their meta data (such as sequence number,
//     timestamp, loglevel, etc.) as well as internal state information about
//     the record and logical positions specifying where in the other
//     ringbuffer the text strings are located.
//
//   text_data_ring
//     A ring of data blocks. A data block consists of an unsigned long
//     integer (ID) that maps to a desc_ring index followed by the text
//     string of the record.
//
// The internal state information of a descriptor is the key element to allow
// readers and writers to locklessly synchronize access to the data.
//
// Implementation
//
// Descriptor Ring
// The descriptor ring is an array of descriptors. A descriptor contains
// essential meta data to track the data of a printk record using
// blk_lpos structs pointing to associated text data blocks (see
// "Data Rings" below). Each descriptor is assigned an ID that maps
// directly to index values of the descriptor array and has a state. The ID
// and the state are bitwise combined into a single descriptor field named
// @state_var, allowing ID and state to be synchronously and atomically
// updated.
//
// Descriptors have four states:
//
//   reserved
//     A writer is modifying the record.
//
//   committed
//     The record and all its data are written. A writer can reopen the
//     descriptor (transitioning it back to reserved), but in the committed
//     state the data is consistent.
//
//   finalized
//     The record and all its data are complete and available for reading. A
//     writer cannot reopen the descriptor.
//
//   reusable
//     The record exists, but its text and/or meta data may no longer be
//     available.
//
// Querying the @state_var of a record requires providing the ID of the
// descriptor to query. This can yield a possible fifth (pseudo) state:
//
//   miss
//     The descriptor being queried has an unexpected ID.
//
// The descriptor ring has a @tail_id that contains the ID of the oldest
// descriptor and @head_id that contains the ID of the newest descriptor.
//
// When a new descriptor should be created (and the ring is full), the tail
// descriptor is invalidated by first transitioning to the reusable state and
// then invalidating all tail data blocks up to and including the data blocks
// associated with the tail descriptor (for the text ring). Then
// @tail_id is advanced, followed by advancing @head_id. And finally the
// @state_var of the new descriptor is initialized to the new ID and reserved
// state.
//
// The @tail_id can only be advanced if the new @tail_id would be in the
// committed or reusable queried state. This makes it possible that a valid
// sequence number of the tail is always available.
//
// Descriptor Finalization
// When a writer calls the commit function prb_commit(), record data is
// fully stored and is consistent within the ringbuffer. However, a writer can
// reopen that record, claiming exclusive access (as with prb_reserve()), and
// modify that record. When finished, the writer must again commit the record.
//
// In order for a record to be made available to readers (and also become
// recyclable for writers), it must be finalized. A finalized record cannot be
// reopened and can never become "unfinalized". Record finalization can occur
// in three different scenarios:
//
//   1) A writer can simultaneously commit and finalize its record by calling
//      prb_final_commit() instead of prb_commit().
//
//   2) When a new record is reserved and the previous record has been
//      committed via prb_commit(), that previous record is automatically
//      finalized.
//
//   3) When a record is committed via prb_commit() and a newer record
//      already exists, the record being committed is automatically finalized.
//
// Data Ring
// The text data ring is a byte array composed of data blocks. Data blocks are
// referenced by blk_lpos structs that point to the logical position of the
// beginning of a data block and the beginning of the next adjacent data
// block. Logical positions are mapped directly to index values of the byte
// array ringbuffer.
//
// Each data block consists of an ID followed by the writer data. The ID is
// the identifier of a descriptor that is associated with the data block. A
// given data block is considered valid if all of the following conditions
// are met:
//
//   1) The descriptor associated with the data block is in the committed
//      or finalized queried state.
//
//   2) The blk_lpos struct within the descriptor associated with the data
//      block references back to the same data block.
//
//   3) The data block is within the head/tail logical position range.
//
// If the writer data of a data block would extend beyond the end of the
// byte array, only the ID of the data block is stored at the logical
// position and the full data block (ID and writer data) is stored at the
// beginning of the byte array. The referencing blk_lpos will point to the
// ID before the wrap and the next data block will be at the logical
// position adjacent the full data block after the wrap.
//
// Data rings have a @tail_lpos that points to the beginning of the oldest
// data block and a @head_lpos that points to the logical position of the
// next (not yet existing) data block.
//
// When a new data block should be created (and the ring is full), tail data
// blocks will first be invalidated by putting their associated descriptors
// into the reusable state and then pushing the @tail_lpos forward beyond
// them. Then the @head_lpos is pushed forward and is associated with a new
// descriptor. If a data block is not valid, the @tail_lpos cannot be
// advanced beyond it.
//
// Info Array
// The general meta data of printk records are stored in printk_info structs,
// stored in an array with the same number of elements as the descriptor ring.
// Each info corresponds to the descriptor of the same index in the
// descriptor ring. Info validity is confirmed by evaluating the corresponding
// descriptor before and after loading the info.
//
// Usage
// Here are some simple examples demonstrating writers and readers. For the
// examples a global ringbuffer (test_rb) is available (which is not the
// actual ringbuffer used by printk)::
//
// 	DEFINE_PRINTKRB(test_rb, 15, 5);
//
// This ringbuffer allows up to 32768 records (2 ^ 15) and has a size of
// 1 MiB (2 ^ (15 + 5)) for text data.
//
// Sample writer code::
//
// 	const char *textstr = "message text";
// 	struct prb_reserved_entry e;
// 	struct printk_record r;
//
// 	// specify how much to allocate
// 	prb_rec_init_wr(&r, strlen(textstr) + 1);
//
// 	if (prb_reserve(&e, &test_rb, &r)) {
// 		snprintf(r.text_buf, r.text_buf_size, "%s", textstr);
//
// 		r.info->text_len = strlen(textstr);
// 		r.info->ts_nsec = local_clock();
// 		r.info->caller_id = printk_caller_id();
//
// 		// commit and finalize the record
// 		prb_final_commit(&e);
// 	}
//
// Note that additional writer functions are available to extend a record
// after it has been committed but not yet finalized. This can be done as
// long as no new records have been reserved and the caller is the same.
//
// Sample writer code (record extending)::
//
// 		// alternate rest of previous example
//
// 		r.info->text_len = strlen(textstr);
// 		r.info->ts_nsec = local_clock();
// 		r.info->caller_id = printk_caller_id();
//
// 		// commit the record (but do not finalize yet)
// 		prb_commit(&e);
// 	}
//
// 	...
//
// 	// specify additional 5 bytes text space to extend
// 	prb_rec_init_wr(&r, 5);
//
// 	// try to extend, but only if it does not exceed 32 bytes
// 	if (prb_reserve_in_last(&e, &test_rb, &r, printk_caller_id(), 32)) {
// 		snprintf(&r.text_buf[r.info->text_len],
// 			 r.text_buf_size - r.info->text_len, "hello");
//
// 		r.info->text_len += 5;
//
// 		// commit and finalize the record
// 		prb_final_commit(&e);
// 	}
//
// Sample reader code::
//
// 	struct printk_info info;
// 	struct printk_record r;
// 	char text_buf[32];
// 	u64 seq;
//
// 	prb_rec_init_rd(&r, &info, &text_buf[0], sizeof(text_buf));
//
// 	prb_for_each_record(0, &test_rb, seq, &r) {
// 		if (info.seq != seq)
// 			pr_warn("lost %llu records\n", info.seq - seq);
//
// 		if (info.text_len > r.text_buf_size) {
// 			pr_warn("record %llu text truncated\n", info.seq);
// 			text_buf[r.text_buf_size - 1] = 0;
// 		}
//
// 		pr_info("%llu: %llu: %s\n", info.seq, info.ts_nsec,
// 			&text_buf[0]);
// 	}
//
// Note that additional less convenient reader functions are available to
// allow complex record access.
//
// ABA Issues
// To help avoid ABA issues, descriptors are referenced by IDs (array index
// values combined with tagged bits counting array wraps) and data blocks are
// referenced by logical positions (array index values combined with tagged
// bits counting array wraps). However, on 32-bit systems the number of
// tagged bits is relatively small such that an ABA incident is (at least
// theoretically) possible. For example, if 4 million maximally sized (1KiB)
// printk messages were to occur in NMI context on a 32-bit system, the
// interrupted context would not be able to recognize that the 32-bit integer
// completely wrapped and thus represents a different data block than the one
// the interrupted context expects.
//
// To help combat this possibility, additional state checking is performed
// (such as using cmpxchg() even though set() would suffice). These extra
// checks are commented as such and will hopefully catch any ABA issue that
// a 32-bit system might experience.
//
// Memory Barriers
// Multiple memory barriers are used. To simplify proving correctness and
// generating litmus tests, lines of code related to memory barriers
// (loads, stores, and the associated memory barriers) are labeled::
//
// 	LMM(function:letter)
//
// Comments reference the labels using only the "function:letter" part.
//
// The memory barrier pairs and their ordering are:
//
//   desc_reserve:D / desc_reserve:B
//     push descriptor tail (id), then push descriptor head (id)
//
//   desc_reserve:D / data_push_tail:B
//     push data tail (lpos), then set new descriptor reserved (state)
//
//   desc_reserve:D / desc_push_tail:C
//     push descriptor tail (id), then set new descriptor reserved (state)
//
//   desc_reserve:D / prb_first_seq:C
//     push descriptor tail (id), then set new descriptor reserved (state)
//
//   desc_reserve:F / desc_read:D
//     set new descriptor id and reserved (state), then allow writer changes
//
//   data_alloc:A (or data_realloc:A) / desc_read:D
//     set old descriptor reusable (state), then modify new data block area
//
//   data_alloc:A (or data_realloc:A) / data_push_tail:B
//     push data tail (lpos), then modify new data block area
//
//   _prb_commit:B / desc_read:B
//     store writer changes, then set new descriptor committed (state)
//
//   desc_reopen_last:A / _prb_commit:B
//     set descriptor reserved (state), then read descriptor data
//
//   _prb_commit:B / desc_reserve:D
//     set new descriptor committed (state), then check descriptor head (id)
//
//   data_push_tail:D / data_push_tail:A
//     set descriptor reusable (state), then push data tail (lpos)
//
//   desc_push_tail:B / desc_reserve:D
//     set descriptor reusable (state), then push descriptor tail (id)
//
//   desc_update_last_finalized:A / desc_last_finalized_seq:A
//     store finalized record, then set new highest finalized sequence number
/// A data block: mapped directly to the beginning of the data block area
/// specified as a logical position within the data ring.
///
/// @id:   the ID of the associated descriptor
/// @data: the writer data
///
/// Note that the size of a data block is only known by its associated
/// descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
struct prb_data_block {
    id: u64,
    data: [u8; 0],
}

/// Return the descriptor associated with @n. @n can be either a
/// descriptor ID or a sequence number.
fn to_desc(desc_ring: *mut prb_desc_ring, n: u64) -> *mut prb_desc {
    unsafe { (*desc_ring).descs.wrapping_offset(DESC_INDEX!(desc_ring, n) as isize) }
}

/// Return the printk_info associated with @n. @n can be either a
/// descriptor ID or a sequence number.
fn to_info(desc_ring: *mut prb_desc_ring, n: u64) -> *mut printk_info {
    unsafe { (*desc_ring).infos.wrapping_offset(DESC_INDEX!(desc_ring, n) as isize) }
}

fn to_block(data_ring: *mut prb_data_ring, begin_lpos: u64) -> *mut prb_data_block {
    unsafe {
        ((*data_ring).data.wrapping_offset(DATA_INDEX!(data_ring, begin_lpos) as isize)
            as *mut ()) as *mut prb_data_block
    }
}

/// Increase the data size to account for data block meta data plus any
/// padding so that the adjacent data block is aligned on the ID size.
fn to_blk_size(mut size: u32) -> u32 {
    let db: Option<&prb_data_block> = None;
    size = (size as u64).wrapping_add(8) as u32;
    size = ALIGN__2!(size, core::mem::size_of::<u64>() as u64);
    size
}

/// Sanity checker for reserve size. The ringbuffer code assumes that a data
/// block does not exceed the maximum possible size that could fit within the
/// ringbuffer. This function provides that basic size check so that the
/// assumption is safe. In particular, it guarantees that data_push_tail() will
/// never attempt to push the tail beyond the head.
fn data_check_size(data_ring: *mut prb_data_ring, size: u32) -> bool {
    // Data-less blocks take no space.
    if size == 0 {
        return true;
    }
    // If data blocks were allowed to be larger than half the data ring
    // size, a wrapping data block could require more space than the full
    // ringbuffer.
    (to_blk_size(size) as u64) <= DATA_SIZE!(data_ring) / 2
}

/// Compare the current and requested logical position and decide
/// whether more space is needed.
///
/// Return false when @lpos_current is already at or beyond @lpos_target.
///
/// Also return false when the difference between the positions is bigger
/// than the size of the data buffer. It might happen only when the caller
/// raced with another CPU(s) which already made and used the space.
fn need_more_space(
    data_ring: *mut prb_data_ring,
    lpos_current: u64,
    lpos_target: u64,
) -> bool {
    lpos_target.wrapping_sub(lpos_current).wrapping_sub(1) < DATA_SIZE!(data_ring)
}

/// Query the state of a descriptor.
fn get_desc_state(id: u64, state_val: u64) -> i32 {
    if id != DESC_ID!(state_val) {
        return desc_miss;
    }
    DESC_STATE!(state_val) as i32
}

/// Get a copy of a specified descriptor and return its queried state. If the
/// descriptor is in an inconsistent state (miss or reserved), the caller can
/// only expect the descriptor's @state_var field to be valid.
///
/// The sequence number and caller_id can be optionally retrieved. Like all
/// non-state_var data, they are only valid if the descriptor is in a
/// consistent state.
fn desc_read(
    desc_ring: *mut prb_desc_ring,
    id: u64,
    desc_out: *mut prb_desc,
    seq_out: Option<&mut u64>,
    caller_id_out: Option<&mut u32>,
) -> i32 {
    let mut seq_out = seq_out;
    let mut caller_id_out = caller_id_out;
    let info: *mut printk_info = to_info(desc_ring, id);
    let desc: *mut prb_desc = to_desc(desc_ring, id);
    let state_var: *mut __SlateRecord_types_h_195 = unsafe {
        core::ptr::addr_of_mut!((*desc).state_var)
    };
    let mut d_state: i32 = 0;
    let mut state_val: u64 = 0;
    // Check the descriptor state.
    state_val = atomic_long_read(state_var as *const __SlateRecord_types_h_195)
        as u64; // LMM(desc_read:A)
    d_state = get_desc_state(id, state_val);
    if d_state == desc_miss || d_state == desc_reserved {
        // The descriptor is in an inconsistent state. Set at least
        // @state_var so that the caller can see the details of
        // the inconsistent state.
    } else {
        // Guarantee the state is loaded before copying the descriptor
        // content. This avoids copying obsolete descriptor content that might
        // not apply to the descriptor state. This pairs with _prb_commit:B.
        //
        // Memory barrier involvement:
        //
        // If desc_read:A reads from _prb_commit:B, then desc_read:C reads
        // from _prb_commit:A.
        //
        // Relies on:
        //
        // WMB from _prb_commit:A to _prb_commit:B
        //    matching
        // RMB from desc_read:A to desc_read:C
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        } // LMM(desc_read:B)
        // Copy the descriptor data. The data is not valid until the
        // state has been re-checked. A memcpy() for all of @desc
        // cannot be used because of the atomic_t @state_var field.
        if !::slate_support::opaque_is_null(desc_out) {
            unsafe {
                memcpy(
                    core::ptr::addr_of_mut!((*desc_out).text_blk_lpos) as *mut (),
                    core::ptr::addr_of_mut!((*desc).text_blk_lpos) as *const (),
                    core::mem::size_of::<prb_data_blk_lpos>() as u64,
                )
            }; // LMM(desc_read:C)
        }
        if let Some(seq_out) = seq_out.as_deref_mut() {
            *seq_out = unsafe { (*info).seq };
        } // also part of desc_read:C
        if let Some(caller_id_out) = caller_id_out.as_deref_mut() {
            *caller_id_out = unsafe { (*info).caller_id };
        } // also part of desc_read:C
        // 1. Guarantee the descriptor content is loaded before re-checking
        //    the state. This avoids reading an obsolete descriptor state
        //    that may not apply to the copied content. This pairs with
        //    desc_reserve:F.
        //
        //    Memory barrier involvement:
        //
        //    If desc_read:C reads from desc_reserve:G, then desc_read:E
        //    reads from desc_reserve:F.
        //
        //    Relies on:
        //
        //    WMB from desc_reserve:F to desc_reserve:G
        //       matching
        //    RMB from desc_read:C to desc_read:E
        //
        // 2. Guarantee the record data is loaded before re-checking the
        //    state. This avoids reading an obsolete descriptor state that may
        //    not apply to the copied data. This pairs with data_alloc:A and
        //    data_realloc:A.
        //
        //    Memory barrier involvement:
        //
        //    If copy_data:A reads from data_alloc:B, then desc_read:E
        //    reads from desc_make_reusable:A.
        //
        //    Relies on:
        //
        //    MB from desc_make_reusable:A to data_alloc:B
        //       matching
        //    RMB from desc_read:C to desc_read:E
        //
        //    Note: desc_make_reusable:A and data_alloc:B can be different
        //          CPUs. However, the data_alloc:B CPU (which performs the
        //          full memory barrier) must have previously seen
        //          desc_make_reusable:A.
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        } // LMM(desc_read:D)
        // The data has been copied. Return the current descriptor state,
        // which may have changed since the load above.
        state_val = atomic_long_read(state_var as *const __SlateRecord_types_h_195)
            as u64; // LMM(desc_read:E)
        d_state = get_desc_state(id, state_val);
    }
    if !::slate_support::opaque_is_null(desc_out) {
        atomic_long_set(
            unsafe { core::ptr::addr_of_mut!((*desc_out).state_var) },
            state_val as i64,
        );
    }
    d_state
}

/// Take a specified descriptor out of the finalized state by attempting
/// the transition from finalized to reusable. Either this context or some
/// other context will have been successful.
fn desc_make_reusable(desc_ring: *mut prb_desc_ring, id: u64) {
    let val_finalized: u64 = DESC_SV!(id, desc_finalized);
    let val_reusable: u64 = DESC_SV!(id, desc_reusable);
    let desc: *mut prb_desc = to_desc(desc_ring, id);
    let state_var: *mut __SlateRecord_types_h_195 = unsafe {
        core::ptr::addr_of_mut!((*desc).state_var)
    };
    atomic_long_cmpxchg_relaxed(
        state_var,
        val_finalized as i64,
        val_reusable as i64,
    ); // LMM(desc_make_reusable:A)
}

/// Given the text data ring, put the associated descriptor of each
/// data block from @lpos_begin until @lpos_end into the reusable state.
///
/// If there is any problem making the associated descriptor reusable, either
/// the descriptor has not yet been finalized or another writer context has
/// already pushed the tail lpos past the problematic data block. Regardless,
/// on error the caller can re-load the tail lpos to determine the situation.
fn data_make_reusable(
    rb: *mut printk_ringbuffer,
    mut lpos_begin: u64,
    lpos_end: u64,
    lpos_out: &mut u64,
) -> bool {
    let data_ring: *mut prb_data_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).text_data_ring)
    };
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut blk: *mut prb_data_block = core::ptr::null_mut();
    let mut d_state: i32 = 0;
    let mut desc: prb_desc = prb_desc::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(desc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let blk_lpos: *mut prb_data_blk_lpos = core::ptr::addr_of_mut!(desc.text_blk_lpos);
    let mut id: u64 = 0;
    // Loop until @lpos_begin has advanced to or beyond @lpos_end.
    while need_more_space(data_ring, lpos_begin, lpos_end) {
        blk = to_block(data_ring, lpos_begin);
        // Load the block ID from the data block. This is a data race
        // against a writer that may have newly reserved this data
        // area. If the loaded value matches a valid descriptor ID,
        // the blk_lpos of that descriptor will be checked to make
        // sure it points back to this data block. If the check fails,
        // the data area has been recycled by another writer.
        id = unsafe { (*blk).id }; // LMM(data_make_reusable:A)
        d_state = desc_read(
            desc_ring,
            id,
            core::ptr::addr_of_mut!(desc),
            None,
            None,
        ); // LMM(data_make_reusable:B)
        match d_state {
            desc_miss | desc_reserved | desc_committed => {
                return false;
            }
            desc_finalized => {
                if (unsafe { (*blk_lpos).begin }) != lpos_begin {
                    return false;
                }
                // This data block is invalid if the descriptor
                // does not point back to it.
                desc_make_reusable(desc_ring, id);
            }
            desc_reusable => {
                if (unsafe { (*blk_lpos).begin }) != lpos_begin {
                    return false;
                }
                // This data block is invalid if the descriptor
                // does not point back to it.
            }
            _ => {}
        }
        // Advance @lpos_begin to the next data block.
        lpos_begin = unsafe { (*blk_lpos).next };
    }
    *lpos_out = lpos_begin;
    true
}

/// Advance the data ring tail to at least @lpos. This function puts
/// descriptors into the reusable state if the tail is pushed beyond
/// their associated data block.
fn data_push_tail(rb: *mut printk_ringbuffer, lpos: u64) -> bool {
    let data_ring: *mut prb_data_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).text_data_ring)
    };
    let mut tail_lpos_new: u64 = 0;
    let mut tail_lpos: u64 = 0;
    let mut next_lpos: u64 = 0;
    // If @lpos is from a data-less block, there is nothing to do.
    if LPOS_DATALESS!(lpos) != 0 {
        return true;
    }
    // Any descriptor states that have transitioned to reusable due to the
    // data tail being pushed to this loaded value will be visible to this
    // CPU. This pairs with data_push_tail:D.
    //
    // Memory barrier involvement:
    //
    // If data_push_tail:A reads from data_push_tail:D, then this CPU can
    // see desc_make_reusable:A.
    //
    // Relies on:
    //
    // MB from desc_make_reusable:A to data_push_tail:D
    //    matches
    // READFROM from data_push_tail:D to data_push_tail:A
    //    thus
    // READFROM from desc_make_reusable:A to this CPU
    tail_lpos = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*data_ring).tail_lpos)
                as *const __SlateRecord_types_h_195
        },
    ) as u64; // LMM(data_push_tail:A)
    // Loop until the tail lpos is at or beyond @lpos. This condition
    // may already be satisfied, resulting in no full memory barrier
    // from data_push_tail:D being performed. However, since this CPU
    // sees the new tail lpos, any descriptor states that transitioned to
    // the reusable state must already be visible.
    while need_more_space(data_ring, tail_lpos, lpos) {
        // Make all descriptors reusable that are associated with
        // data blocks before @lpos.
        if !data_make_reusable(rb, tail_lpos, lpos, &mut next_lpos) {
            // 1. Guarantee the block ID loaded in
            //    data_make_reusable() is performed before
            //    reloading the tail lpos. The failed
            //    data_make_reusable() may be due to a newly
            //    recycled data area causing the tail lpos to
            //    have been previously pushed. This pairs with
            //    data_alloc:A and data_realloc:A.
            //
            //    Memory barrier involvement:
            //
            //    If data_make_reusable:A reads from data_alloc:B,
            //    then data_push_tail:C reads from
            //    data_push_tail:D.
            //
            //    Relies on:
            //
            //    MB from data_push_tail:D to data_alloc:B
            //       matching
            //    RMB from data_make_reusable:A to
            //    data_push_tail:C
            //
            //    Note: data_push_tail:D and data_alloc:B can be
            //          different CPUs. However, the data_alloc:B
            //          CPU (which performs the full memory
            //          barrier) must have previously seen
            //          data_push_tail:D.
            //
            // 2. Guarantee the descriptor state loaded in
            //    data_make_reusable() is performed before
            //    reloading the tail lpos. The failed
            //    data_make_reusable() may be due to a newly
            //    recycled descriptor causing the tail lpos to
            //    have been previously pushed. This pairs with
            //    desc_reserve:D.
            //
            //    Memory barrier involvement:
            //
            //    If data_make_reusable:B reads from
            //    desc_reserve:F, then data_push_tail:C reads
            //    from data_push_tail:D.
            //
            //    Relies on:
            //
            //    MB from data_push_tail:D to desc_reserve:F
            //       matching
            //    RMB from data_make_reusable:B to
            //    data_push_tail:C
            //
            //    Note: data_push_tail:D and desc_reserve:F can
            //          be different CPUs. However, the
            //          desc_reserve:F CPU (which performs the
            //          full memory barrier) must have previously
            //          seen data_push_tail:D.
            kcsan_rmb!();
            kcsan_rmb!();
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            } // LMM(data_push_tail:B)
            tail_lpos_new = atomic_long_read(
                unsafe {
                    core::ptr::addr_of_mut!((*data_ring).tail_lpos)
                        as *const __SlateRecord_types_h_195
                },
            ) as u64; // LMM(data_push_tail:C)
            if tail_lpos_new == tail_lpos {
                return false;
            }
            // Another CPU pushed the tail. Try again.
            tail_lpos = tail_lpos_new;
            continue;
        }
        // Guarantee any descriptor states that have transitioned to
        // reusable are stored before pushing the tail lpos. A full
        // memory barrier is needed since other CPUs may have made
        // the descriptor states reusable. This pairs with
        // data_push_tail:A.
        if atomic_long_try_cmpxchg(
            unsafe { core::ptr::addr_of_mut!((*data_ring).tail_lpos) },
            core::ptr::addr_of_mut!(tail_lpos) as *mut i64,
            next_lpos as i64,
        ) {
            // LMM(data_push_tail:D)
            break;
        }
    }
    true
}

/// Advance the desc ring tail. This function advances the tail by one
/// descriptor, thus invalidating the oldest descriptor. Before advancing
/// the tail, the tail descriptor is made reusable and all data blocks up to
/// and including the descriptor's data block are invalidated (i.e. the data
/// ring tail is pushed past the data block of the descriptor being made
/// reusable).
fn desc_push_tail(rb: *mut printk_ringbuffer, tail_id: u64) -> bool {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut d_state: i32 = 0;
    let mut desc: prb_desc = prb_desc::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(desc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    d_state = desc_read(desc_ring, tail_id, core::ptr::addr_of_mut!(desc), None, None);
    match d_state {
        desc_miss => {
            if DESC_ID__2!(
                atomic_long_read(
                    core::ptr::addr_of_mut!(desc.state_var)
                        as *const __SlateRecord_types_h_195,
                )
            ) == DESC_ID_PREV_WRAP!(desc_ring, tail_id) {
                return false;
            }
            // If the ID is exactly 1 wrap behind the expected, it is
            // in the process of being reserved by another writer and
            // must be considered reserved.
            // The ID has changed. Another writer must have pushed the
            // tail and recycled the descriptor already. Success is
            // returned because the caller is only interested in the
            // specified tail being pushed, which it was.
            return true;
        }
        desc_reserved | desc_committed => {
            return false;
        }
        desc_finalized => {
            desc_make_reusable(desc_ring, tail_id);
        }
        desc_reusable => {}
        _ => {}
    }
    // Data blocks must be invalidated before their associated
    // descriptor can be made available for recycling. Invalidating
    // them later is not possible because there is no way to trust
    // data blocks once their associated descriptor is gone.
    if !data_push_tail(rb, desc.text_blk_lpos.next) {
        return false;
    }
    // Check the next descriptor after @tail_id before pushing the tail
    // to it because the tail must always be in a finalized or reusable
    // state. The implementation of prb_first_seq() relies on this.
    //
    // A successful read implies that the next descriptor is less than or
    // equal to @head_id so there is no risk of pushing the tail past the
    // head.
    d_state = desc_read(
        desc_ring,
        DESC_ID!(tail_id.wrapping_add(1)),
        core::ptr::addr_of_mut!(desc),
        None,
        None,
    ); // LMM(desc_push_tail:A)
    if d_state == desc_finalized || d_state == desc_reusable {
        // Guarantee any descriptor states that have transitioned to
        // reusable are stored before pushing the tail ID. This allows
        // verifying the recycled descriptor state. A full memory
        // barrier is needed since other CPUs may have made the
        // descriptor states reusable. This pairs with desc_reserve:D.
        atomic_long_cmpxchg(
            unsafe { core::ptr::addr_of_mut!((*desc_ring).tail_id) },
            tail_id as i64,
            DESC_ID!(tail_id.wrapping_add(1)) as i64,
        ); // LMM(desc_push_tail:B)
    } else {
        // Guarantee the last state load from desc_read() is before
        // reloading @tail_id in order to see a new tail ID in the
        // case that the descriptor has been recycled. This pairs
        // with desc_reserve:D.
        //
        // Memory barrier involvement:
        //
        // If desc_push_tail:A reads from desc_reserve:F, then
        // desc_push_tail:D reads from desc_push_tail:B.
        //
        // Relies on:
        //
        // MB from desc_push_tail:B to desc_reserve:F
        //    matching
        // RMB from desc_push_tail:A to desc_push_tail:D
        //
        // Note: desc_push_tail:B and desc_reserve:F can be different
        //       CPUs. However, the desc_reserve:F CPU (which performs
        //       the full memory barrier) must have previously seen
        //       desc_push_tail:B.
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        } // LMM(desc_push_tail:C)
        // Re-check the tail ID. The descriptor following @tail_id is
        // not in an allowed tail state. But if the tail has since
        // been moved by another CPU, then it does not matter.
        if (atomic_long_read(
            unsafe {
                core::ptr::addr_of_mut!((*desc_ring).tail_id)
                    as *const __SlateRecord_types_h_195
            },
        ) as u64) == tail_id {
            return false;
        } // LMM(desc_push_tail:D)
    }
    true
}

/// Reserve a new descriptor, invalidating the oldest if necessary.
fn desc_reserve(rb: *mut printk_ringbuffer, id_out: &mut u64) -> bool {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut prev_state_val: u64 = 0;
    let mut id_prev_wrap: u64 = 0;
    let mut desc: *mut prb_desc = core::ptr::null_mut();
    let mut head_id: u64 = 0;
    let mut id: u64 = 0;
    head_id = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*desc_ring).head_id)
                as *const __SlateRecord_types_h_195
        },
    ) as u64; // LMM(desc_reserve:A)
    loop {
        id = DESC_ID!(head_id.wrapping_add(1));
        id_prev_wrap = DESC_ID_PREV_WRAP!(desc_ring, id);
        // Guarantee the head ID is read before reading the tail ID.
        // Since the tail ID is updated before the head ID, this
        // guarantees that @id_prev_wrap is never ahead of the tail
        // ID. This pairs with desc_reserve:D.
        //
        // Memory barrier involvement:
        //
        // If desc_reserve:A reads from desc_reserve:D, then
        // desc_reserve:C reads from desc_push_tail:B.
        //
        // Relies on:
        //
        // MB from desc_push_tail:B to desc_reserve:D
        //    matching
        // RMB from desc_reserve:A to desc_reserve:C
        //
        // Note: desc_push_tail:B and desc_reserve:D can be different
        //       CPUs. However, the desc_reserve:D CPU (which performs
        //       the full memory barrier) must have previously seen
        //       desc_push_tail:B.
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        } // LMM(desc_reserve:B)
        if id_prev_wrap
            == (atomic_long_read(
                unsafe {
                    core::ptr::addr_of_mut!((*desc_ring).tail_id)
                        as *const __SlateRecord_types_h_195
                },
            ) as u64) {
            // LMM(desc_reserve:C)
            // Make space for the new descriptor by
            // advancing the tail.
            if !desc_push_tail(rb, id_prev_wrap) {
                return false;
            }
        }
        // 1. Guarantee the tail ID is read before validating the
        //    recycled descriptor state. A read memory barrier is
        //    sufficient for this. This pairs with desc_push_tail:B.
        //
        //    Memory barrier involvement:
        //
        //    If desc_reserve:C reads from desc_push_tail:B, then
        //    desc_reserve:E reads from desc_make_reusable:A.
        //
        //    Relies on:
        //
        //    MB from desc_make_reusable:A to desc_push_tail:B
        //       matching
        //    RMB from desc_reserve:C to desc_reserve:E
        //
        //    Note: desc_make_reusable:A and desc_push_tail:B can be
        //          different CPUs. However, the desc_push_tail:B CPU
        //          (which performs the full memory barrier) must have
        //          previously seen desc_make_reusable:A.
        //
        // 2. Guarantee the tail ID is stored before storing the head
        //    ID. This pairs with desc_reserve:B.
        //
        // 3. Guarantee any data ring tail changes are stored before
        //    recycling the descriptor. Data ring tail changes can
        //    happen via desc_push_tail()->data_push_tail(). A full
        //    memory barrier is needed since another CPU may have
        //    pushed the data ring tails. This pairs with
        //    data_push_tail:B.
        //
        // 4. Guarantee a new tail ID is stored before recycling the
        //    descriptor. A full memory barrier is needed since
        //    another CPU may have pushed the tail ID. This pairs
        //    with desc_push_tail:C and this also pairs with
        //    prb_first_seq:C.
        //
        // 5. Guarantee the head ID is stored before trying to
        //    finalize the previous descriptor. This pairs with
        //    _prb_commit:B.
        if atomic_long_try_cmpxchg(
            unsafe { core::ptr::addr_of_mut!((*desc_ring).head_id) },
            core::ptr::addr_of_mut!(head_id) as *mut i64,
            id as i64,
        ) {
            break;
        }
    } // LMM(desc_reserve:D)
    desc = to_desc(desc_ring, id);
    // If the descriptor has been recycled, verify the old state val.
    // See "ABA Issues" about why this verification is performed.
    prev_state_val = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*desc).state_var)
                as *const __SlateRecord_types_h_195
        },
    ) as u64; // LMM(desc_reserve:E)
    if prev_state_val != 0
        && get_desc_state(id_prev_wrap, prev_state_val) != desc_reusable {
        let __ret_warn_on: i32 = true as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "357: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 357b - ., 3; .popsection\n# {0}",
                    const 357i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_desc_reserve_1,
                    sym __slate_asm_string_desc_reserve_2,
                    const 995i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "358: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 358b - ., 4; .popsection\n# {0}",
                    const 358i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        return false;
    }
    // Assign the descriptor a new ID and set its state to reserved.
    // See "ABA Issues" about why cmpxchg() instead of set() is used.
    //
    // Guarantee the new descriptor ID and state is stored before making
    // any other changes. A write memory barrier is sufficient for this.
    // This pairs with desc_read:D.
    if !atomic_long_try_cmpxchg(
        unsafe { core::ptr::addr_of_mut!((*desc).state_var) },
        core::ptr::addr_of_mut!(prev_state_val) as *mut i64,
        DESC_SV!(id, desc_reserved) as i64,
    ) {
        // LMM(desc_reserve:F)
        let __ret_warn_on: i32 = true as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "359: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 359b - ., 3; .popsection\n# {0}",
                    const 359i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_desc_reserve_3,
                    sym __slate_asm_string_desc_reserve_4,
                    const 1009i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "360: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 360b - ., 4; .popsection\n# {0}",
                    const 360i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
        return false;
    }
    // Now data in @desc can be modified: LMM(desc_reserve:G)
    *id_out = id;
    true
}

fn is_blk_wrapped(
    data_ring: *mut prb_data_ring,
    begin_lpos: u64,
    next_lpos: u64,
) -> bool {
    // Subtract one from next_lpos since it's not actually part of this data
    // block. This allows perfectly fitting records to not wrap.
    DATA_WRAPS!(data_ring, begin_lpos)
        != DATA_WRAPS!(data_ring, next_lpos.wrapping_sub(1))
}

/// Determine the end of a data block.
fn get_next_lpos(data_ring: *mut prb_data_ring, lpos: u64, size: u32) -> u64 {
    let mut begin_lpos: u64 = 0;
    let mut next_lpos: u64 = 0;
    begin_lpos = lpos;
    next_lpos = lpos.wrapping_add(size as u64);
    // First check if the data block does not wrap.
    if !is_blk_wrapped(data_ring, begin_lpos, next_lpos) {
        return next_lpos;
    }
    // Wrapping data blocks store their data at the beginning.
    DATA_THIS_WRAP_START_LPOS!(data_ring, next_lpos).wrapping_add(size as u64)
}

/// Allocate a new data block, invalidating the oldest data block(s)
/// if necessary. This function also associates the data block with
/// a specified descriptor.
fn data_alloc(
    rb: *mut printk_ringbuffer,
    mut size: u32,
    blk_lpos: *mut prb_data_blk_lpos,
    id: u64,
) -> *mut u8 {
    let data_ring: *mut prb_data_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).text_data_ring)
    };
    let mut blk: *mut prb_data_block = core::ptr::null_mut();
    let mut begin_lpos: u64 = 0;
    let mut next_lpos: u64 = 0;
    if size == 0 {
        // Data blocks are not created for empty lines. Instead, the
        // reader will recognize these special lpos values and handle
        // it appropriately.
        unsafe {
            (*blk_lpos).begin = EMPTY_LINE_LPOS as u64;
            (*blk_lpos).next = EMPTY_LINE_LPOS as u64;
        }
        return core::ptr::null_mut::<u8>();
    }
    size = to_blk_size(size);
    begin_lpos = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*data_ring).head_lpos)
                as *const __SlateRecord_types_h_195
        },
    ) as u64;
    loop {
        next_lpos = get_next_lpos(data_ring, begin_lpos, size);
        // data_check_size() prevents data block allocation that could
        // cause illegal ringbuffer states. But double check that the
        // used space will not be bigger than the ring buffer. Wrapped
        // messages need to reserve more space, see get_next_lpos().
        //
        // Specify a data-less block when the check or the allocation
        // fails.
        let mut __v0: i64;
        let __ret_warn_on: i32 = (next_lpos.wrapping_sub(begin_lpos)
            > DATA_SIZE!(data_ring)) as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "361: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 361b - ., 3; .popsection\n# {0}",
                    const 361i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_data_alloc_1,
                    sym __slate_asm_string_data_alloc_2,
                    const 1088i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "362: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 362b - ., 4; .popsection\n# {0}",
                    const 362i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v0 = (__ret_warn_on != 0) as i64;
        if __v0 != 0
            || !data_push_tail(rb, next_lpos.wrapping_sub(DATA_SIZE!(data_ring))) {
            unsafe {
                (*blk_lpos).begin = FAILED_LPOS as u64;
                (*blk_lpos).next = FAILED_LPOS as u64;
            }
            return core::ptr::null_mut::<u8>();
        }
        // 1. Guarantee any descriptor states that have transitioned
        //    to reusable are stored before modifying the newly
        //    allocated data area. A full memory barrier is needed
        //    since other CPUs may have made the descriptor states
        //    reusable. See data_push_tail:A about why the reusable
        //    states are visible. This pairs with desc_read:D.
        //
        // 2. Guarantee any updated tail lpos is stored before
        //    modifying the newly allocated data area. Another CPU may
        //    be in data_make_reusable() and is reading a block ID
        //    from this area. data_make_reusable() can handle reading
        //    a garbage block ID value, but then it must be able to
        //    load a new tail lpos. A full memory barrier is needed
        //    since other CPUs may have updated the tail lpos. This
        //    pairs with data_push_tail:B.
        if atomic_long_try_cmpxchg(
            unsafe { core::ptr::addr_of_mut!((*data_ring).head_lpos) },
            core::ptr::addr_of_mut!(begin_lpos) as *mut i64,
            next_lpos as i64,
        ) {
            break;
        }
    } // LMM(data_alloc:A)
    blk = to_block(data_ring, begin_lpos);
    unsafe {
        (*blk).id = id;
    } // LMM(data_alloc:B)
    if is_blk_wrapped(data_ring, begin_lpos, next_lpos) {
        // Wrapping data blocks store their data at the beginning.
        blk = to_block(data_ring, 0u64);
        // Store the ID on the wrapped block for consistency.
        // The printk_ringbuffer does not actually use it.
        unsafe {
            (*blk).id = id;
        }
    }
    unsafe {
        (*blk_lpos).begin = begin_lpos;
        (*blk_lpos).next = next_lpos;
    }
    unsafe {
        (core::ptr::addr_of_mut!((*blk).data) as *mut u8).wrapping_offset(0 as isize)
    }
}

/// Try to resize an existing data block associated with the descriptor
/// specified by @id. If the resized data block should become wrapped, it
/// copies the old data to the new data block. If @size yields a data block
/// with the same or less size, the data block is left as is.
///
/// Fail if this is not the last allocated data block or if there is not
/// enough space or it is not possible make enough space.
///
/// Return a pointer to the beginning of the entire data buffer or NULL on
/// failure.
fn data_realloc(
    rb: *mut printk_ringbuffer,
    mut size: u32,
    blk_lpos: *mut prb_data_blk_lpos,
    id: u64,
) -> *mut u8 {
    let data_ring: *mut prb_data_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).text_data_ring)
    };
    let mut blk: *mut prb_data_block = core::ptr::null_mut();
    let mut head_lpos: u64 = 0;
    let mut next_lpos: u64 = 0;
    let mut wrapped: bool = false;
    // Reallocation only works if @blk_lpos is the newest data block.
    head_lpos = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*data_ring).head_lpos)
                as *const __SlateRecord_types_h_195
        },
    ) as u64;
    if head_lpos != unsafe { (*blk_lpos).next } {
        return core::ptr::null_mut::<u8>();
    }
    // Keep track if @blk_lpos was a wrapping data block.
    wrapped = unsafe { is_blk_wrapped(data_ring, (*blk_lpos).begin, (*blk_lpos).next) };
    size = to_blk_size(size);
    next_lpos = get_next_lpos(data_ring, unsafe { (*blk_lpos).begin }, size);
    // Use the current data block when the size does not increase, i.e.
    // when @head_lpos is already able to accommodate the new @next_lpos.
    //
    // Note that need_more_space() could never return false here because
    // the difference between the positions was bigger than the data
    // buffer size. The data block is reopened and can't get reused.
    if !need_more_space(data_ring, head_lpos, next_lpos) {
        if wrapped {
            blk = to_block(data_ring, 0u64);
        } else {
            blk = to_block(data_ring, unsafe { (*blk_lpos).begin });
        }
        return unsafe {
            (core::ptr::addr_of_mut!((*blk).data) as *mut u8).wrapping_offset(0 as isize)
        };
    }
    // data_check_size() prevents data block reallocation that could
    // cause illegal ringbuffer states. But double check that the
    // new used space will not be bigger than the ring buffer. Wrapped
    // messages need to reserve more space, see get_next_lpos().
    //
    // Specify failure when the check or the allocation fails.
    let mut __v0: i64;
    let __ret_warn_on: i32 = (next_lpos.wrapping_sub(unsafe { (*blk_lpos).begin })
        > DATA_SIZE!(data_ring)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "363: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 363b - ., 3; .popsection\n# {0}",
                const 363i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_data_realloc_1,
                sym __slate_asm_string_data_realloc_2,
                const 1192i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "364: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 364b - ., 4; .popsection\n# {0}",
                const 364i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 || !data_push_tail(rb, next_lpos.wrapping_sub(DATA_SIZE!(data_ring))) {
        return core::ptr::null_mut::<u8>();
    }
    // The memory barrier involvement is the same as data_alloc:A.
    if !atomic_long_try_cmpxchg(
        unsafe { core::ptr::addr_of_mut!((*data_ring).head_lpos) },
        core::ptr::addr_of_mut!(head_lpos) as *mut i64,
        next_lpos as i64,
    ) {
        // LMM(data_realloc:A)
        return core::ptr::null_mut::<u8>();
    }
    blk = to_block(data_ring, unsafe { (*blk_lpos).begin });
    if is_blk_wrapped(data_ring, unsafe { (*blk_lpos).begin }, next_lpos) {
        let old_blk: *mut prb_data_block = blk;
        // Wrapping data blocks store their data at the beginning.
        blk = to_block(data_ring, 0u64);
        // Store the ID on the wrapped block for consistency.
        // The printk_ringbuffer does not actually use it.
        unsafe {
            (*blk).id = id;
        }
        if !wrapped {
            // Since the allocated space is now in the newly
            // created wrapping data block, copy the content
            // from the old data block.
            unsafe {
                memcpy(
                    (core::ptr::addr_of_mut!((*blk).data) as *mut u8)
                        .wrapping_offset(0 as isize) as *mut (),
                    (core::ptr::addr_of_mut!((*old_blk).data) as *mut u8)
                        .wrapping_offset(0 as isize) as *const (),
                    (*blk_lpos).next
                        .wrapping_sub((*blk_lpos).begin)
                        .wrapping_sub(core::mem::size_of::<u64>() as u64),
                )
            };
        }
    }
    unsafe {
        (*blk_lpos).next = next_lpos;
    }
    unsafe {
        (core::ptr::addr_of_mut!((*blk).data) as *mut u8).wrapping_offset(0 as isize)
    }
}

/// Return the number of bytes used by a data block.
fn space_used(data_ring: *mut prb_data_ring, blk_lpos: *mut prb_data_blk_lpos) -> u32 {
    // Data-less blocks take no space.
    if BLK_DATALESS!(blk_lpos) {
        return 0;
    }
    if !unsafe { is_blk_wrapped(data_ring, (*blk_lpos).begin, (*blk_lpos).next) } {
        // Data block does not wrap.
        return unsafe {
            DATA_INDEX!(data_ring, (*blk_lpos).next)
                .wrapping_sub(DATA_INDEX!(data_ring, (*blk_lpos).begin)) as u32
        };
    }
    // For wrapping data blocks, the trailing (wasted) space is
    // also counted.
    unsafe {
        DATA_INDEX!(data_ring, (*blk_lpos).next)
            .wrapping_add(DATA_SIZE!(data_ring))
            .wrapping_sub(DATA_INDEX!(data_ring, (*blk_lpos).begin)) as u32
    }
}

/// Given @blk_lpos, return a pointer to the writer data from the data block
/// and calculate the size of the data part. A NULL pointer is returned if
/// @blk_lpos specifies values that could never be legal.
///
/// This function (used by readers) performs strict validation on the lpos
/// values to possibly detect bugs in the writer code. A WARN_ON_ONCE() is
/// triggered if an internal error is detected.
fn get_data(
    data_ring: *mut prb_data_ring,
    blk_lpos: *mut prb_data_blk_lpos,
    data_size: &mut u32,
) -> *const u8 {
    let mut db: *mut prb_data_block = core::ptr::null_mut();
    // Data-less data block description.
    if BLK_DATALESS!(blk_lpos) {
        // Records that are just empty lines are also valid, even
        // though they do not have a data block. For such records
        // explicitly return empty string data to signify success.
        if (unsafe { (*blk_lpos).begin }) == (EMPTY_LINE_LPOS as u64)
            && (unsafe { (*blk_lpos).next }) == (EMPTY_LINE_LPOS as u64) {
            *data_size = 0;
            return c"".as_ptr() as *const u8;
        }
        // Data lost, invalid, or otherwise unavailable.
        return core::ptr::null::<u8>();
    }
    // Regular data block: @begin and @next in the same wrap.
    if !unsafe { is_blk_wrapped(data_ring, (*blk_lpos).begin, (*blk_lpos).next) } {
        db = to_block(data_ring, unsafe { (*blk_lpos).begin });
        *data_size = unsafe { (*blk_lpos).next.wrapping_sub((*blk_lpos).begin) as u32 };
        // Wrapping data block: @begin is one wrap behind @next.
    } else {
        if !unsafe {
            is_blk_wrapped(
                data_ring,
                (*blk_lpos).begin.wrapping_add(DATA_SIZE!(data_ring)),
                (*blk_lpos).next,
            )
        } {
            db = to_block(data_ring, 0u64);
            *data_size = unsafe { DATA_INDEX!(data_ring, (*blk_lpos).next) as u32 };
            // Illegal block description.
        } else {
            let __ret_warn_on: i32 = true as i32;
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "365: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 365b - ., 3; .popsection\n# {0}",
                        const 365i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_get_data_0,
                        sym __slate_asm_string_get_data_1,
                        const 1301i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "366: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 366b - ., 4; .popsection\n# {0}",
                        const 366i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
            return core::ptr::null::<u8>();
        }
    }
    // A valid data block will always be aligned to the ID size.
    let mut __v2: i64;
    let __ret_warn_on: i32 = unsafe {
        ((*blk_lpos).begin
            != ALIGN!((*blk_lpos).begin, core::mem::size_of::<u64>() as u64)) as i32
    };
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "367: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 367b - ., 3; .popsection\n# {0}",
                const 367i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_data_3,
                sym __slate_asm_string_get_data_4,
                const 1306i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "368: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 368b - ., 4; .popsection\n# {0}",
                const 368i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v2 = (__ret_warn_on != 0) as i64;
    let __v5: bool = if __v2 != 0 {
        true
    } else {
        let mut __v6: i64;
        let __ret_warn_on: i32 = unsafe {
            ((*blk_lpos).next
                != ALIGN!((*blk_lpos).next, core::mem::size_of::<u64>() as u64)) as i32
        };
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "369: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 369b - ., 3; .popsection\n# {0}",
                    const 369i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_get_data_7,
                    sym __slate_asm_string_get_data_8,
                    const 1307i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "370: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 370b - ., 4; .popsection\n# {0}",
                    const 370i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v6 = (__ret_warn_on != 0) as i64;
        __v6 != 0
    };
    if __v5 {
        return core::ptr::null::<u8>();
    }
    // A regular data block will always have an ID and at least
    // 1 byte of data. Data-less blocks were handled earlier.
    let mut __v9: i64;
    let __ret_warn_on: i32 = ((*data_size as u64)
        <= (core::mem::size_of::<u64>() as u64)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "371: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 371b - ., 3; .popsection\n# {0}",
                const 371i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_data_10,
                sym __slate_asm_string_get_data_11,
                const 1315i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "372: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 372b - ., 4; .popsection\n# {0}",
                const 372i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v9 = (__ret_warn_on != 0) as i64;
    if __v9 != 0 {
        return core::ptr::null::<u8>();
    }
    // Subtract block ID space from size to reflect data size.
    *data_size = (*data_size as u64).wrapping_sub(core::mem::size_of::<u64>() as u64)
        as u32;
    // Sanity check the max size of the regular data block.
    let mut __v12: i64;
    let __ret_warn_on: i32 = !data_check_size(data_ring, *data_size) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "373: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 373b - ., 3; .popsection\n# {0}",
                const 373i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_data_13,
                sym __slate_asm_string_get_data_14,
                const 1322i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "374: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 374b - ., 4; .popsection\n# {0}",
                const 374i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v12 = (__ret_warn_on != 0) as i64;
    if __v12 != 0 {
        return core::ptr::null::<u8>();
    }
    unsafe {
        (core::ptr::addr_of_mut!((*db).data) as *mut u8).wrapping_offset(0 as isize)
            as *const u8
    }
}

/// Attempt to transition the newest descriptor from committed back to reserved
/// so that the record can be modified by a writer again. This is only possible
/// if the descriptor is not yet finalized and the provided @caller_id matches.
fn desc_reopen_last(
    desc_ring: *mut prb_desc_ring,
    caller_id: u32,
    id_out: &mut u64,
) -> *mut prb_desc {
    let mut prev_state_val: u64 = 0;
    let mut d_state: i32 = 0;
    let mut desc: prb_desc = prb_desc::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(desc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut d: *mut prb_desc = core::ptr::null_mut();
    let mut id: u64 = 0;
    let mut cid: u32 = 0;
    id = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*desc_ring).head_id)
                as *const __SlateRecord_types_h_195
        },
    ) as u64;
    // To reduce unnecessarily reopening, first check if the descriptor
    // state and caller ID are correct.
    d_state = desc_read(
        desc_ring,
        id,
        core::ptr::addr_of_mut!(desc),
        None,
        Some(&mut cid),
    );
    if d_state != desc_committed || cid != caller_id {
        return core::ptr::null_mut::<prb_desc>();
    }
    d = to_desc(desc_ring, id);
    prev_state_val = DESC_SV!(id, desc_committed);
    // Guarantee the reserved state is stored before reading any
    // record data. A full memory barrier is needed because @state_var
    // modification is followed by reading. This pairs with _prb_commit:B.
    //
    // Memory barrier involvement:
    //
    // If desc_reopen_last:A reads from _prb_commit:B, then
    // prb_reserve_in_last:A reads from _prb_commit:A.
    //
    // Relies on:
    //
    // WMB from _prb_commit:A to _prb_commit:B
    //    matching
    // MB from desc_reopen_last:A to prb_reserve_in_last:A
    if !atomic_long_try_cmpxchg(
        unsafe { core::ptr::addr_of_mut!((*d).state_var) },
        core::ptr::addr_of_mut!(prev_state_val) as *mut i64,
        DESC_SV!(id, desc_reserved) as i64,
    ) {
        // LMM(desc_reopen_last:A)
        return core::ptr::null_mut::<prb_desc>();
    }
    *id_out = id;
    d
}

/// prb_reserve_in_last() - Re-reserve and extend the space in the ringbuffer
///                         used by the newest record.
///
/// @e:         The entry structure to setup.
/// @rb:        The ringbuffer to re-reserve and extend data in.
/// @r:         The record structure to allocate buffers for.
/// @caller_id: The caller ID of the caller (reserving writer).
/// @max_size:  Fail if the extended size would be greater than this.
///
/// This is the public function available to writers to re-reserve and extend
/// data.
///
/// The writer specifies the text size to extend (not the new total size) by
/// setting the @text_buf_size field of @r. To ensure proper initialization
/// of @r, prb_rec_init_wr() should be used.
///
/// This function will fail if @caller_id does not match the caller ID of the
/// newest record. In that case the caller must reserve new data using
/// prb_reserve().
///
/// Context: Any context. Disables local interrupts on success.
/// Return: true if text data could be extended, otherwise false.
///
/// On success:
///
///   - @r->text_buf points to the beginning of the entire text buffer.
///
///   - @r->text_buf_size is set to the new total size of the buffer.
///
///   - @r->info is not touched so that @r->info->text_len could be used
///     to append the text.
///
///   - prb_record_text_space() can be used on @e to query the new
///     actually used space.
///
/// Important: All @r->info fields will already be set with the current values
///            for the record. I.e. @r->info->text_len will be less than
///            @text_buf_size. Writers can use @r->info->text_len to know
///            where concatenation begins and writers should update
///            @r->info->text_len after concatenating.
#[unsafe(no_mangle)]
extern "C" fn prb_reserve_in_last(
    e: *mut prb_reserved_entry,
    rb: *mut printk_ringbuffer,
    r: *mut printk_record,
    caller_id: u32,
    max_size: u32,
) -> bool {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut info: *mut printk_info = core::ptr::null_mut();
    let mut data_size: u32 = 0;
    let mut d: *mut prb_desc = core::ptr::null_mut();
    let mut id: u64 = 0;
    unsafe {
        local_irq_save!((*e).irqflags);
    }
    // Transition the newest descriptor back to the reserved state.
    d = desc_reopen_last(desc_ring, caller_id, &mut id);
    if ::slate_support::opaque_is_null(d) {
        unsafe {
            local_irq_restore!((*e).irqflags);
        }
    } else {
        // Now the writer has exclusive access: LMM(prb_reserve_in_last:A)
        info = to_info(desc_ring, id);
        // Set the @e fields here so that prb_commit() can be used if
        // anything fails from now on.
        unsafe {
            (*e).rb = rb;
            (*e).id = id;
        }
        // desc_reopen_last() checked the caller_id, but there was no
        // exclusive access at that point. The descriptor may have
        // changed since then.
        '__slate_break_2: {
            if caller_id == unsafe { (*info).caller_id } {
                if unsafe {
                    BLK_DATALESS!(core::ptr::addr_of_mut!((*d).text_blk_lpos))
                } {
                    let mut __v3: i64;
                    let __ret_warn_on: i32 = ((unsafe { (*info).text_len as i32 }) != 0)
                        as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "375: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 375b - ., 3; .popsection\n# {0}",
                                const 375i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_prb_reserve_in_last_4,
                                sym __slate_asm_string_prb_reserve_in_last_5,
                                const 1462i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "376: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 376b - ., 4; .popsection\n# {0}",
                                const 376i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v3 = (__ret_warn_on != 0) as i64;
                    if __v3 != 0 {
                        let __ret_do_once: bool = true;
                        let mut __v6: i64;
                        let __ret_cond: bool = __ret_do_once;
                        let mut __ret_once: bool = false;
                        if unlikely__2!(__ret_cond) != 0
                            && unlikely__2!(!unsafe { __already_done__1463 }) != 0 {
                            unsafe {
                                __already_done__1463 = true;
                            }
                            __ret_once = true;
                        }
                        __v6 = __ret_once as i64;
                        if __v6 != 0 {
                            unsafe {
                                printk_index_wrap!(
                                    c"\x014wrong text_len value (%hu, expecting 0)\n".as_ptr()
                                        as *mut u8,
                                    (*info).text_len as i32
                                );
                            }
                        }
                        __ret_do_once as i64;
                        unsafe {
                            (*info).text_len = 0;
                        }
                    }
                    if !unsafe {
                        data_check_size(
                            core::ptr::addr_of_mut!((*rb).text_data_ring),
                            (*r).text_buf_size,
                        )
                    } {
                        break '__slate_break_2;
                    }
                    if (unsafe { (*r).text_buf_size }) > max_size {
                        break '__slate_break_2;
                    }
                    unsafe {
                        (*r).text_buf = data_alloc(
                            rb,
                            (*r).text_buf_size,
                            core::ptr::addr_of_mut!((*d).text_blk_lpos),
                            id,
                        );
                    }
                } else {
                    if ::slate_support::opaque_is_null(
                        unsafe {
                            get_data(
                                core::ptr::addr_of_mut!((*rb).text_data_ring),
                                core::ptr::addr_of_mut!((*d).text_blk_lpos),
                                &mut data_size,
                            )
                        },
                    ) {
                        break '__slate_break_2;
                    }
                    // Increase the buffer size to include the original size. If
                    // the meta data (@text_len) is not sane, use the full data
                    // block size.
                    let mut __v8: i64;
                    let __ret_warn_on: i32 = ((unsafe { (*info).text_len as u32 })
                        > data_size) as i32;
                    if unlikely!(__ret_warn_on) != 0 {
                        let __flags: i32 = 1i32 << 0i32
                            | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                        unsafe {
                            core::arch::asm!(
                                "377: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 377b - ., 3; .popsection\n# {0}",
                                const 377i32,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                                sym __slate_asm_string_prb_reserve_in_last_9,
                                sym __slate_asm_string_prb_reserve_in_last_10,
                                const 1485i32,
                                const 2307i32,
                                const 16u64,
                                options(nostack, att_syntax),
                            );
                            core::arch::asm!(
                                "378: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 378b - ., 4; .popsection\n# {0}",
                                const 378i32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                    __v8 = (__ret_warn_on != 0) as i64;
                    if __v8 != 0 {
                        let __ret_do_once: bool = true;
                        let mut __v11: i64;
                        let __ret_cond: bool = __ret_do_once;
                        let mut __ret_once: bool = false;
                        if unlikely__2!(__ret_cond) != 0
                            && unlikely__2!(!unsafe { __already_done__1486 }) != 0 {
                            unsafe {
                                __already_done__1486 = true;
                            }
                            __ret_once = true;
                        }
                        __v11 = __ret_once as i64;
                        if __v11 != 0 {
                            unsafe {
                                printk_index_wrap!(
                                    c"\x014wrong text_len value (%hu, expecting <=%u)\n"
                                        .as_ptr() as *mut u8,
                                    (*info).text_len as i32,
                                    data_size
                                );
                            }
                        }
                        __ret_do_once as i64;
                        unsafe {
                            (*info).text_len = data_size as u16;
                        }
                    }
                    unsafe {
                        (*r).text_buf_size = (*r).text_buf_size
                            .wrapping_add((*info).text_len as u32);
                    }
                    if !unsafe {
                        data_check_size(
                            core::ptr::addr_of_mut!((*rb).text_data_ring),
                            (*r).text_buf_size,
                        )
                    } {
                        break '__slate_break_2;
                    }
                    if (unsafe { (*r).text_buf_size }) > max_size {
                        break '__slate_break_2;
                    }
                    unsafe {
                        (*r).text_buf = data_realloc(
                            rb,
                            (*r).text_buf_size,
                            core::ptr::addr_of_mut!((*d).text_blk_lpos),
                            id,
                        );
                    }
                }
                if !((unsafe { (*r).text_buf_size }) != 0
                    && ::slate_support::opaque_is_null(unsafe { (*r).text_buf })) {
                    unsafe {
                        (*r).info = info;
                        (*e).text_space = space_used(
                            core::ptr::addr_of_mut!((*rb).text_data_ring),
                            core::ptr::addr_of_mut!((*d).text_blk_lpos),
                        );
                    }
                    return true;
                }
            }
        }
        prb_commit(e);
        // prb_commit() re-enabled interrupts.
    }
    unsafe {
        memset(r as *mut (), 0i32, core::mem::size_of::<printk_record>() as u64)
    }; // Make it clear to the caller that the re-reserve failed.
    false
}

#[unsafe(link_section = ".data..once")]
static mut __already_done__1463: bool = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".data..once")]
static mut __already_done__1486: bool = unsafe { core::mem::zeroed() };

/// @last_finalized_seq value guarantees that all records up to and including
/// this sequence number are finalized and can be read. The only exception are
/// too old records which have already been overwritten.
///
/// It is also guaranteed that @last_finalized_seq only increases.
///
/// Be aware that finalized records following non-finalized records are not
/// reported because they are not yet available to the reader. For example,
/// a new record stored via printk() will not be available to a printer if
/// it follows a record that has not been finalized yet. However, once that
/// non-finalized record becomes finalized, @last_finalized_seq will be
/// appropriately updated and the full set of finalized records will be
/// available to the printer. And since each printk() caller will either
/// directly print or trigger deferred printing of all available unprinted
/// records, all printk() messages will get printed.
fn desc_last_finalized_seq(rb: *mut printk_ringbuffer) -> u64 {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut ulseq: u64 = 0;
    // Guarantee the sequence number is loaded before loading the
    // associated record in order to guarantee that the record can be
    // seen by this CPU. This pairs with desc_update_last_finalized:A.
    ulseq = atomic_long_read_acquire(
        unsafe {
            core::ptr::addr_of_mut!((*desc_ring).last_finalized_seq)
                as *const __SlateRecord_types_h_195
        },
    ) as u64; // LMM(desc_last_finalized_seq:A)
    __ulseq_to_u64seq!(ulseq)
}

/// Check if there are records directly following @last_finalized_seq that are
/// finalized. If so, update @last_finalized_seq to the latest of these
/// records. It is not allowed to skip over records that are not yet finalized.
fn desc_update_last_finalized(rb: *mut printk_ringbuffer) {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut old_seq: u64 = desc_last_finalized_seq(rb);
    let mut oldval: u64 = 0;
    let mut newval: u64 = 0;
    let mut finalized_seq: u64 = 0;
    let mut try_seq: u64 = 0;
    loop {
        finalized_seq = old_seq;
        try_seq = finalized_seq.wrapping_add(1);
        // Try to find later finalized records.
        while {
            let __t0 = core::ptr::null_mut::<printk_record>();
            let __t1 = core::ptr::null_mut::<u32>();
            _prb_read_valid(rb, &mut try_seq, __t0, __t1)
        } {
            finalized_seq = try_seq;
            try_seq = try_seq.wrapping_add(1);
        }
        // No update needed if no later finalized record was found.
        if finalized_seq == old_seq {
            return;
        }
        oldval = __u64seq_to_ulseq!(old_seq);
        newval = __u64seq_to_ulseq!(finalized_seq);
        // Set the sequence number of a later finalized record that has been
        // seen.
        //
        // Guarantee the record data is visible to other CPUs before storing
        // its sequence number. This pairs with desc_last_finalized_seq:A.
        //
        // Memory barrier involvement:
        //
        // If desc_last_finalized_seq:A reads from
        // desc_update_last_finalized:A, then desc_read:A reads from
        // _prb_commit:B.
        //
        // Relies on:
        //
        // RELEASE from _prb_commit:B to desc_update_last_finalized:A
        //    matching
        // ACQUIRE from desc_last_finalized_seq:A to desc_read:A
        //
        // Note: _prb_commit:B and desc_update_last_finalized:A can be
        //       different CPUs. However, the desc_update_last_finalized:A
        //       CPU (which performs the release) must have previously seen
        //       _prb_commit:B.
        if !atomic_long_try_cmpxchg_release(
            unsafe { core::ptr::addr_of_mut!((*desc_ring).last_finalized_seq) },
            core::ptr::addr_of_mut!(oldval) as *mut i64,
            newval as i64,
        ) {
            // LMM(desc_update_last_finalized:A)
            old_seq = __ulseq_to_u64seq!(oldval);
            continue;
        }
        break;
    }
}

/// Attempt to finalize a specified descriptor. If this fails, the descriptor
/// is either already final or it will finalize itself when the writer commits.
fn desc_make_final(rb: *mut printk_ringbuffer, id: u64) {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut prev_state_val: u64 = DESC_SV!(id, desc_committed);
    let d: *mut prb_desc = to_desc(desc_ring, id);
    if atomic_long_try_cmpxchg_relaxed(
        unsafe { core::ptr::addr_of_mut!((*d).state_var) },
        core::ptr::addr_of_mut!(prev_state_val) as *mut i64,
        DESC_SV!(id, desc_finalized) as i64,
    ) {
        // LMM(desc_make_final:A)
        desc_update_last_finalized(rb);
    }
}

/// prb_reserve() - Reserve space in the ringbuffer.
///
/// @e:  The entry structure to setup.
/// @rb: The ringbuffer to reserve data in.
/// @r:  The record structure to allocate buffers for.
///
/// This is the public function available to writers to reserve data.
///
/// The writer specifies the text size to reserve by setting the
/// @text_buf_size field of @r. To ensure proper initialization of @r,
/// prb_rec_init_wr() should be used.
///
/// Context: Any context. Disables local interrupts on success.
/// Return: true if at least text data could be allocated, otherwise false.
///
/// On success, the fields @info and @text_buf of @r will be set by this
/// function and should be filled in by the writer before committing. Also
/// on success, prb_record_text_space() can be used on @e to query the actual
/// space used for the text data block.
///
/// Important: @info->text_len needs to be set correctly by the writer in
///            order for data to be readable and/or extended. Its value
///            is initialized to 0.
#[unsafe(no_mangle)]
extern "C" fn prb_reserve(
    e: *mut prb_reserved_entry,
    rb: *mut printk_ringbuffer,
    r: *mut printk_record,
) -> bool {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut info: *mut printk_info = core::ptr::null_mut();
    let mut d: *mut prb_desc = core::ptr::null_mut();
    let mut id: u64 = 0;
    let mut seq: u64 = 0;
    if unsafe {
        data_check_size(
            core::ptr::addr_of_mut!((*rb).text_data_ring),
            (*r).text_buf_size,
        )
    } {
        // Descriptors in the reserved state act as blockers to all further
        // reservations once the desc_ring has fully wrapped. Disable
        // interrupts during the reserve/commit window in order to minimize
        // the likelihood of this happening.
        unsafe {
            local_irq_save!((*e).irqflags);
        }
        if !desc_reserve(rb, &mut id) {
            // Descriptor reservation failures are tracked.
            atomic_long_inc(unsafe { core::ptr::addr_of_mut!((*rb).fail) });
            unsafe {
                local_irq_restore!((*e).irqflags);
            }
        } else {
            d = to_desc(desc_ring, id);
            info = to_info(desc_ring, id);
            // All @info fields (except @seq) are cleared and must be filled in
            // by the writer. Save @seq before clearing because it is used to
            // determine the new sequence number.
            seq = unsafe { (*info).seq };
            unsafe {
                memset(info as *mut (), 0i32, core::mem::size_of::<printk_info>() as u64)
            };
            // Set the @e fields here so that prb_commit() can be used if
            // text data allocation fails.
            unsafe {
                (*e).rb = rb;
                (*e).id = id;
            }
            // Initialize the sequence number if it has "never been set".
            // Otherwise just increment it by a full wrap.
            //
            // @seq is considered "never been set" if it has a value of 0,
            // _except_ for @infos[0], which was specially setup by the ringbuffer
            // initializer and therefore is always considered as set.
            //
            // See the "Bootstrap" comment block in printk_ringbuffer.h for
            // details about how the initializer bootstraps the descriptors.
            if seq == 0 && DESC_INDEX!(desc_ring, id) != 0 {
                unsafe {
                    (*info).seq = DESC_INDEX!(desc_ring, id);
                }
            } else {
                unsafe {
                    (*info).seq = seq.wrapping_add(DESCS_COUNT!(desc_ring));
                }
            }
            // New data is about to be reserved. Once that happens, previous
            // descriptors are no longer able to be extended. Finalize the
            // previous descriptor now so that it can be made available to
            // readers. (For seq==0 there is no previous descriptor.)
            if (unsafe { (*info).seq }) > 0 {
                desc_make_final(rb, DESC_ID!(id.wrapping_sub(1)));
            }
            unsafe {
                (*r).text_buf = data_alloc(
                    rb,
                    (*r).text_buf_size,
                    core::ptr::addr_of_mut!((*d).text_blk_lpos),
                    id,
                );
            }
            // If text data allocation fails, a data-less record is committed.
            if (unsafe { (*r).text_buf_size }) != 0
                && ::slate_support::opaque_is_null(unsafe { (*r).text_buf }) {
                prb_commit(e);
                // prb_commit() re-enabled interrupts.
            } else {
                unsafe {
                    (*r).info = info;
                }
                // Record full text space used by record.
                unsafe {
                    (*e).text_space = space_used(
                        core::ptr::addr_of_mut!((*rb).text_data_ring),
                        core::ptr::addr_of_mut!((*d).text_blk_lpos),
                    );
                }
                return true;
            }
        }
    }
    unsafe {
        memset(r as *mut (), 0i32, core::mem::size_of::<printk_record>() as u64)
    }; // Make it clear to the caller that the reserve failed.
    false
}

/// Commit the data (possibly finalizing it) and restore interrupts.
fn _prb_commit(e: *mut prb_reserved_entry, state_val: u64) {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*(*e).rb).desc_ring)
    };
    let d: *mut prb_desc = to_desc(desc_ring, unsafe { (*e).id });
    let mut prev_state_val: u64 = unsafe { DESC_SV!((*e).id, desc_reserved) };
    // Now the writer has finished all writing: LMM(_prb_commit:A)
    // Set the descriptor as committed. See "ABA Issues" about why
    // cmpxchg() instead of set() is used.
    //
    // 1  Guarantee all record data is stored before the descriptor state
    //    is stored as committed. A write memory barrier is sufficient
    //    for this. This pairs with desc_read:B and desc_reopen_last:A.
    //
    // 2. Guarantee the descriptor state is stored as committed before
    //    re-checking the head ID in order to possibly finalize this
    //    descriptor. This pairs with desc_reserve:D.
    //
    //    Memory barrier involvement:
    //
    //    If prb_commit:A reads from desc_reserve:D, then
    //    desc_make_final:A reads from _prb_commit:B.
    //
    //    Relies on:
    //
    //    MB from _prb_commit:B to prb_commit:A
    //       matching
    //    MB from desc_reserve:D to desc_make_final:A
    if !unsafe {
        atomic_long_try_cmpxchg(
            core::ptr::addr_of_mut!((*d).state_var),
            core::ptr::addr_of_mut!(prev_state_val) as *mut i64,
            DESC_SV!((*e).id, state_val) as i64,
        )
    } {
        // LMM(_prb_commit:B)
        let __ret_warn_on: i32 = true as i32;
        if unlikely!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "379: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 379b - ., 3; .popsection\n# {0}",
                    const 379i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string__prb_commit_0,
                    sym __slate_asm_string__prb_commit_1,
                    const 1782i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "380: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 380b - ., 4; .popsection\n# {0}",
                    const 380i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    // Restore interrupts, the reserve/commit window is finished.
    unsafe {
        local_irq_restore!((*e).irqflags);
    }
}

/// prb_commit() - Commit (previously reserved) data to the ringbuffer.
///
/// @e: The entry containing the reserved data information.
///
/// This is the public function available to writers to commit data.
///
/// Note that the data is not yet available to readers until it is finalized.
/// Finalizing happens automatically when space for the next record is
/// reserved.
///
/// See prb_final_commit() for a version of this function that finalizes
/// immediately.
///
/// Context: Any context. Enables local interrupts.
#[unsafe(no_mangle)]
extern "C" fn prb_commit(e: *mut prb_reserved_entry) {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*(*e).rb).desc_ring)
    };
    let mut head_id: u64 = 0;
    _prb_commit(e, desc_committed as u64);
    // If this descriptor is no longer the head (i.e. a new record has
    // been allocated), extending the data for this record is no longer
    // allowed and therefore it must be finalized.
    head_id = atomic_long_read(
        unsafe {
            core::ptr::addr_of_mut!((*desc_ring).head_id)
                as *const __SlateRecord_types_h_195
        },
    ) as u64; // LMM(prb_commit:A)
    if head_id != unsafe { (*e).id } {
        unsafe { desc_make_final((*e).rb, (*e).id) };
    }
}

/// prb_final_commit() - Commit and finalize (previously reserved) data to
///                      the ringbuffer.
///
/// @e: The entry containing the reserved data information.
///
/// This is the public function available to writers to commit+finalize data.
///
/// By finalizing, the data is made immediately available to readers.
///
/// This function should only be used if there are no intentions of extending
/// this data using prb_reserve_in_last().
///
/// Context: Any context. Enables local interrupts.
#[unsafe(no_mangle)]
extern "C" fn prb_final_commit(e: *mut prb_reserved_entry) {
    _prb_commit(e, desc_finalized as u64);
    desc_update_last_finalized(unsafe { (*e).rb });
}

/// Count the number of lines in provided text. All text has at least 1 line
/// (even if @text_size is 0). Each '\n' processed is counted as an additional
/// line.
fn count_lines(text: *const u8, text_size: u32) -> u32 {
    let mut next_size: u32 = text_size;
    let mut line_count: u32 = 1;
    let mut next: *const u8 = text;
    while next_size != 0 {
        next = unsafe {
            memchr(next as *const (), b'\n' as i32, next_size as u64) as *const u8
        };
        if ::slate_support::opaque_is_null(next) {
            break;
        }
        line_count = line_count.wrapping_add(1);
        next = next.wrapping_offset(1 as isize);
        next_size = (text_size as i64)
            .wrapping_sub(unsafe { next.offset_from(text as *const u8) as i64 }) as u32;
    }
    line_count
}

/// Given @blk_lpos, copy an expected @len of data into the provided buffer.
/// If @line_count is provided, count the number of lines in the data.
///
/// This function (used by readers) performs strict validation on the data
/// size to possibly detect bugs in the writer code. A WARN_ON_ONCE() is
/// triggered if an internal error is detected.
fn copy_data(
    data_ring: *mut prb_data_ring,
    blk_lpos: *mut prb_data_blk_lpos,
    len: u16,
    buf: *mut u8,
    buf_size: u32,
    line_count: *mut u32,
) -> bool {
    let mut data_size: u32 = 0;
    let mut data: *const u8 = core::ptr::null();
    // Caller might not want any data.
    if (::slate_support::opaque_is_null(buf) || buf_size == 0)
        && ::slate_support::opaque_is_null(line_count) {
        return true;
    }
    data = get_data(data_ring, blk_lpos, &mut data_size);
    if ::slate_support::opaque_is_null(data) {
        return false;
    }
    // Actual cannot be less than expected. It can be more than expected
    // because of the trailing alignment padding.
    //
    // Note that invalid @len values can occur because the caller loads
    // the value during an allowed data race.
    if data_size < (len as u32) {
        return false;
    }
    // Caller interested in the line count?
    if !::slate_support::opaque_is_null(line_count) {
        unsafe {
            *line_count = count_lines(data, len as u32);
        }
    }
    // Caller interested in the data content?
    if ::slate_support::opaque_is_null(buf) || buf_size == 0 {
        return true;
    }
    data_size = min_t__2!(u32, buf_size, len);
    unsafe {
        memcpy(
            buf.wrapping_offset(0 as isize) as *mut (),
            data as *const (),
            data_size as u64,
        )
    }; // LMM(copy_data:A)
    true
}

/// This is an extended version of desc_read(). It gets a copy of a specified
/// descriptor. However, it also verifies that the record is finalized and has
/// the sequence number @seq. On success, 0 is returned.
///
/// Error return values:
/// -EINVAL: A finalized record with sequence number @seq does not exist.
/// -ENOENT: A finalized record with sequence number @seq exists, but its data
///          is not available. This is a valid record, so readers should
///          continue with the next record.
fn desc_read_finalized_seq(
    desc_ring: *mut prb_desc_ring,
    id: u64,
    seq: u64,
    desc_out: *mut prb_desc,
) -> i32 {
    let blk_lpos: *mut prb_data_blk_lpos = unsafe {
        core::ptr::addr_of_mut!((*desc_out).text_blk_lpos)
    };
    let mut d_state: i32 = 0;
    let mut s: u64 = 0;
    d_state = desc_read(desc_ring, id, desc_out, Some(&mut s), None);
    // An unexpected @id (desc_miss) or @seq mismatch means the record
    // does not exist. A descriptor in the reserved or committed state
    // means the record does not yet exist for the reader.
    if d_state == desc_miss || d_state == desc_reserved || d_state == desc_committed
        || s != seq {
        return EINVAL.wrapping_neg();
    }
    // A descriptor in the reusable state may no longer have its data
    // available; report it as existing but with lost data. Or the record
    // may actually be a record with lost data.
    if d_state == desc_reusable
        || (unsafe { (*blk_lpos).begin }) == (FAILED_LPOS as u64)
            && (unsafe { (*blk_lpos).next }) == (FAILED_LPOS as u64) {
        return ENOENT.wrapping_neg();
    }
    0
}

/// Copy the ringbuffer data from the record with @seq to the provided
/// @r buffer. On success, 0 is returned.
///
/// See desc_read_finalized_seq() for error return values.
fn prb_read(
    rb: *mut printk_ringbuffer,
    seq: u64,
    r: *mut printk_record,
    line_count: *mut u32,
) -> i32 {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let info: *mut printk_info = to_info(desc_ring, seq);
    let rdesc: *mut prb_desc = to_desc(desc_ring, seq);
    let state_var: *mut __SlateRecord_types_h_195 = unsafe {
        core::ptr::addr_of_mut!((*rdesc).state_var)
    };
    let mut desc: prb_desc = prb_desc::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(desc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut id: u64 = 0;
    let mut err: i32 = 0;
    // Extract the ID, used to specify the descriptor to read.
    id = DESC_ID__2!(atomic_long_read(state_var as *const __SlateRecord_types_h_195));
    // Get a local copy of the correct descriptor (if available).
    err = desc_read_finalized_seq(desc_ring, id, seq, core::ptr::addr_of_mut!(desc));
    // If @r is NULL, the caller is only interested in the availability
    // of the record.
    if err != 0 || ::slate_support::opaque_is_null(r) {
        return err;
    }
    // If requested, copy meta data.
    if !::slate_support::opaque_is_null(unsafe { (*r).info }) {
        unsafe {
            memcpy(
                (*r).info as *mut (),
                info as *const (),
                core::mem::size_of::<printk_info>() as u64,
            )
        };
    }
    // Copy text data. If it fails, this is a data-less record.
    if !unsafe {
        copy_data(
            core::ptr::addr_of_mut!((*rb).text_data_ring),
            core::ptr::addr_of_mut!(desc.text_blk_lpos),
            (*info).text_len,
            (*r).text_buf,
            (*r).text_buf_size,
            line_count,
        )
    } {
        return ENOENT.wrapping_neg();
    }
    // Ensure the record is still finalized and has the same @seq.
    desc_read_finalized_seq(desc_ring, id, seq, core::ptr::addr_of_mut!(desc))
}

/// Get the sequence number of the tail descriptor.
#[unsafe(no_mangle)]
extern "C" fn prb_first_seq(rb: *mut printk_ringbuffer) -> u64 {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut d_state: i32 = 0;
    let mut desc: prb_desc = prb_desc::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(desc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut id: u64 = 0;
    let mut seq: u64 = 0;
    loop {
        id = atomic_long_read(
            unsafe {
                core::ptr::addr_of_mut!((*rb).desc_ring.tail_id)
                    as *const __SlateRecord_types_h_195
            },
        ) as u64; // LMM(prb_first_seq:A)
        d_state = desc_read(
            desc_ring,
            id,
            core::ptr::addr_of_mut!(desc),
            Some(&mut seq),
            None,
        ); // LMM(prb_first_seq:B)
        // This loop will not be infinite because the tail is
        // _always_ in the finalized or reusable state.
        if d_state == desc_finalized || d_state == desc_reusable {
            break;
        }
        // Guarantee the last state load from desc_read() is before
        // reloading @tail_id in order to see a new tail in the case
        // that the descriptor has been recycled. This pairs with
        // desc_reserve:D.
        //
        // Memory barrier involvement:
        //
        // If prb_first_seq:B reads from desc_reserve:F, then
        // prb_first_seq:A reads from desc_push_tail:B.
        //
        // Relies on:
        //
        // MB from desc_push_tail:B to desc_reserve:F
        //    matching
        // RMB from prb_first_seq:B to prb_first_seq:A
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        } // LMM(prb_first_seq:C)
    }
    seq
}

/// prb_next_reserve_seq() - Get the sequence number after the most recently
///                  reserved record.
///
/// @rb:  The ringbuffer to get the sequence number from.
///
/// This is the public function available to readers to see what sequence
/// number will be assigned to the next reserved record.
///
/// Note that depending on the situation, this value can be equal to or
/// higher than the sequence number returned by prb_next_seq().
///
/// Context: Any context.
/// Return: The sequence number that will be assigned to the next record
///         reserved.
#[unsafe(no_mangle)]
extern "C" fn prb_next_reserve_seq(rb: *mut printk_ringbuffer) -> u64 {
    let desc_ring: *mut prb_desc_ring = unsafe {
        core::ptr::addr_of_mut!((*rb).desc_ring)
    };
    let mut last_finalized_id: u64 = 0;
    let mut state_var: *mut __SlateRecord_types_h_195 = core::ptr::null_mut();
    let mut last_finalized_seq: u64 = 0;
    let mut head_id: u64 = 0;
    let mut desc: prb_desc = prb_desc::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(desc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut diff: u64 = 0;
    let mut d: *mut prb_desc = core::ptr::null_mut();
    let mut err: i32 = 0;
    // It may not be possible to read a sequence number for @head_id.
    // So the ID of @last_finailzed_seq is used to calculate what the
    // sequence number of @head_id will be.
    loop {
        last_finalized_seq = desc_last_finalized_seq(rb);
        // @head_id is loaded after @last_finalized_seq to ensure that
        // it points to the record with @last_finalized_seq or newer.
        //
        // Memory barrier involvement:
        //
        // If desc_last_finalized_seq:A reads from
        // desc_update_last_finalized:A, then
        // prb_next_reserve_seq:A reads from desc_reserve:D.
        //
        // Relies on:
        //
        // RELEASE from desc_reserve:D to desc_update_last_finalized:A
        //    matching
        // ACQUIRE from desc_last_finalized_seq:A to prb_next_reserve_seq:A
        //
        // Note: desc_reserve:D and desc_update_last_finalized:A can be
        //       different CPUs. However, the desc_update_last_finalized:A CPU
        //       (which performs the release) must have previously seen
        //       desc_read:C, which implies desc_reserve:D can be seen.
        head_id = atomic_long_read(
            unsafe {
                core::ptr::addr_of_mut!((*desc_ring).head_id)
                    as *const __SlateRecord_types_h_195
            },
        ) as u64; // LMM(prb_next_reserve_seq:A)
        d = to_desc(desc_ring, last_finalized_seq);
        state_var = unsafe { core::ptr::addr_of_mut!((*d).state_var) };
        // Extract the ID, used to specify the descriptor to read.
        last_finalized_id = DESC_ID__2!(
            atomic_long_read(state_var as *const __SlateRecord_types_h_195)
        );
        // Ensure @last_finalized_id is correct.
        err = desc_read_finalized_seq(
            desc_ring,
            last_finalized_id,
            last_finalized_seq,
            core::ptr::addr_of_mut!(desc),
        );
        if err == EINVAL.wrapping_neg() {
            if last_finalized_seq == 0 {
                // No record has been finalized or even reserved yet.
                //
                // The @head_id is initialized such that the first
                // increment will yield the first record (seq=0).
                // Handle it separately to avoid a negative @diff
                // below.
                if head_id == unsafe { DESC0_ID!((*desc_ring).count_bits) } {
                    return 0;
                }
                // One or more descriptors are already reserved. Use
                // the descriptor ID of the first one (@seq=0) for
                // the @diff below.
                last_finalized_id = unsafe {
                    DESC0_ID!((*desc_ring).count_bits).wrapping_add(1)
                };
            } else {
                // Record must have been overwritten. Try again.
                continue;
            }
        }
        break;
    }
    // Diff of known descriptor IDs to compute related sequence numbers.
    diff = head_id.wrapping_sub(last_finalized_id);
    // @head_id points to the most recently reserved record, but this
    // function returns the sequence number that will be assigned to the
    // next (not yet reserved) record. Thus +1 is needed.
    last_finalized_seq.wrapping_add(diff).wrapping_add(1)
}

/// Non-blocking read of a record.
///
/// On success @seq is updated to the record that was read and (if provided)
/// @r and @line_count will contain the read/calculated data.
///
/// On failure @seq is updated to a record that is not yet available to the
/// reader, but it will be the next record available to the reader.
///
/// Note: When the current CPU is in panic, this function will skip over any
///       non-existent/non-finalized records in order to allow the panic CPU
///       to print any and all records that have been finalized.
fn _prb_read_valid(
    rb: *mut printk_ringbuffer,
    seq: &mut u64,
    r: *mut printk_record,
    line_count: *mut u32,
) -> bool {
    let mut tail_seq: u64 = 0;
    let mut err: i32 = 0;
    loop {
        let __v0: i32 = prb_read(rb, *seq, r, line_count);
        err = __v0;
        if __v0 == 0 {
            break;
        }
        tail_seq = prb_first_seq(rb);
        if *seq < tail_seq {
            // Behind the tail. Catch up and try again. This
            // can happen for -ENOENT and -EINVAL cases.
            *seq = tail_seq;
        } else {
            if err == ENOENT.wrapping_neg() {
                // Record exists, but the data was lost. Skip.
                *seq = (*seq).wrapping_add(1);
            } else {
                // Non-existent/non-finalized record. Must stop.
                //
                // For panic situations it cannot be expected that
                // non-finalized records will become finalized. But
                // there may be other finalized records beyond that
                // need to be printed for a panic situation. If this
                // is the panic CPU, skip this
                // non-existent/non-finalized record unless non-panic
                // CPUs are still running and their debugging is
                // explicitly enabled.
                //
                // Note that new messages printed on panic CPU are
                // finalized when we are here. The only exception
                // might be the last message without trailing newline.
                // But it would have the sequence number returned
                // by "prb_next_reserve_seq() - 1".
                if (unsafe { panic_on_this_cpu() })
                    && (!unsafe { debug_non_panic_cpus }
                        || unsafe { legacy_allow_panic_sync })
                    && (*seq).wrapping_add(1) < prb_next_reserve_seq(rb) {
                    *seq = (*seq).wrapping_add(1);
                } else {
                    return false;
                }
            }
        }
    }
    true
}

/// prb_read_valid() - Non-blocking read of a requested record or (if gone)
///                    the next available record.
///
/// @rb:  The ringbuffer to read from.
/// @seq: The sequence number of the record to read.
/// @r:   A record data buffer to store the read record to.
///
/// This is the public function available to readers to read a record.
///
/// The reader provides the @info and @text_buf buffers of @r to be
/// filled in. Any of the buffer pointers can be set to NULL if the reader
/// is not interested in that data. To ensure proper initialization of @r,
/// prb_rec_init_rd() should be used.
///
/// Context: Any context.
/// Return: true if a record was read, otherwise false.
///
/// On success, the reader must check r->info.seq to see which record was
/// actually read. This allows the reader to detect dropped records.
///
/// Failure means @seq refers to a record not yet available to the reader.
#[unsafe(no_mangle)]
extern "C" fn prb_read_valid(
    rb: *mut printk_ringbuffer,
    mut seq: u64,
    r: *mut printk_record,
) -> bool {
    {
        let __t0 = core::ptr::null_mut::<u32>();
        _prb_read_valid(rb, &mut seq, r, __t0)
    }
}

/// prb_read_valid_info() - Non-blocking read of meta data for a requested
///                         record or (if gone) the next available record.
///
/// @rb:         The ringbuffer to read from.
/// @seq:        The sequence number of the record to read.
/// @info:       A buffer to store the read record meta data to.
/// @line_count: A buffer to store the number of lines in the record text.
///
/// This is the public function available to readers to read only the
/// meta data of a record.
///
/// The reader provides the @info, @line_count buffers to be filled in.
/// Either of the buffer pointers can be set to NULL if the reader is not
/// interested in that data.
///
/// Context: Any context.
/// Return: true if a record's meta data was read, otherwise false.
///
/// On success, the reader must check info->seq to see which record meta data
/// was actually read. This allows the reader to detect dropped records.
///
/// Failure means @seq refers to a record not yet available to the reader.
#[unsafe(no_mangle)]
extern "C" fn prb_read_valid_info(
    rb: *mut printk_ringbuffer,
    mut seq: u64,
    info: *mut printk_info,
    line_count: *mut u32,
) -> bool {
    let mut r: printk_record = printk_record::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(r) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    {
        let __t0 = core::ptr::null_mut::<u8>();
        prb_rec_init_rd(&mut r, info, __t0, 0u32)
    };
    {
        let __t1 = core::ptr::addr_of_mut!(r);
        _prb_read_valid(rb, &mut seq, __t1, line_count)
    }
}

/// prb_first_valid_seq() - Get the sequence number of the oldest available
///                         record.
///
/// @rb: The ringbuffer to get the sequence number from.
///
/// This is the public function available to readers to see what the
/// first/oldest valid sequence number is.
///
/// This provides readers a starting point to begin iterating the ringbuffer.
///
/// Context: Any context.
/// Return: The sequence number of the first/oldest record or, if the
///         ringbuffer is empty, 0 is returned.
#[unsafe(no_mangle)]
extern "C" fn prb_first_valid_seq(rb: *mut printk_ringbuffer) -> u64 {
    let mut seq: u64 = 0;
    if !{
        let __t0 = core::ptr::null_mut::<printk_record>();
        let __t1 = core::ptr::null_mut::<u32>();
        _prb_read_valid(rb, &mut seq, __t0, __t1)
    } {
        return 0;
    }
    seq
}

/// prb_next_seq() - Get the sequence number after the last available record.
///
/// @rb:  The ringbuffer to get the sequence number from.
///
/// This is the public function available to readers to see what the next
/// newest sequence number available to readers will be.
///
/// This provides readers a sequence number to jump to if all currently
/// available records should be skipped. It is guaranteed that all records
/// previous to the returned value have been finalized and are (or were)
/// available to the reader.
///
/// Context: Any context.
/// Return: The sequence number of the next newest (not yet available) record
///         for readers.
#[unsafe(no_mangle)]
extern "C" fn prb_next_seq(rb: *mut printk_ringbuffer) -> u64 {
    let mut seq: u64 = 0;
    seq = desc_last_finalized_seq(rb);
    // Begin searching after the last finalized record.
    //
    // On 0, the search must begin at 0 because of hack#2
    // of the bootstrapping phase it is not known if a
    // record at index 0 exists.
    if seq != 0 {
        seq = seq.wrapping_add(1);
    }
    // The information about the last finalized @seq might be inaccurate.
    // Search forward to find the current one.
    while {
        let __t0 = core::ptr::null_mut::<printk_record>();
        let __t1 = core::ptr::null_mut::<u32>();
        _prb_read_valid(rb, &mut seq, __t0, __t1)
    } {
        seq = seq.wrapping_add(1);
    }
    seq
}

/// prb_init() - Initialize a ringbuffer to use provided external buffers.
///
/// @rb:       The ringbuffer to initialize.
/// @text_buf: The data buffer for text data.
/// @textbits: The size of @text_buf as a power-of-2 value.
/// @descs:    The descriptor buffer for ringbuffer records.
/// @descbits: The count of @descs items as a power-of-2 value.
/// @infos:    The printk_info buffer for ringbuffer records.
///
/// This is the public function available to writers to setup a ringbuffer
/// during runtime using provided buffers.
///
/// This must match the initialization of DEFINE_PRINTKRB().
///
/// Context: Any context.
#[unsafe(no_mangle)]
extern "C" fn prb_init(
    rb: *mut printk_ringbuffer,
    text_buf: *mut u8,
    textbits: u32,
    descs: *mut prb_desc,
    descbits: u32,
    infos: *mut printk_info,
) {
    unsafe {
        memset(
            descs as *mut (),
            0i32,
            _DESCS_COUNT!(descbits).wrapping_mul(core::mem::size_of::<prb_desc>() as u64),
        )
    };
    unsafe {
        memset(
            infos as *mut (),
            0i32,
            _DESCS_COUNT!(descbits)
                .wrapping_mul(core::mem::size_of::<printk_info>() as u64),
        )
    };
    unsafe {
        (*rb).desc_ring.count_bits = descbits;
        (*rb).desc_ring.descs = descs;
        (*rb).desc_ring.infos = infos;
    }
    atomic_long_set(
        unsafe { core::ptr::addr_of_mut!((*rb).desc_ring.head_id) },
        DESC0_ID!(descbits) as i64,
    );
    atomic_long_set(
        unsafe { core::ptr::addr_of_mut!((*rb).desc_ring.tail_id) },
        DESC0_ID!(descbits) as i64,
    );
    atomic_long_set(
        unsafe { core::ptr::addr_of_mut!((*rb).desc_ring.last_finalized_seq) },
        0i64,
    );
    unsafe {
        (*rb).text_data_ring.size_bits = textbits;
        (*rb).text_data_ring.data = text_buf;
    }
    atomic_long_set(
        unsafe { core::ptr::addr_of_mut!((*rb).text_data_ring.head_lpos) },
        BLK0_LPOS!(textbits) as i64,
    );
    atomic_long_set(
        unsafe { core::ptr::addr_of_mut!((*rb).text_data_ring.tail_lpos) },
        BLK0_LPOS!(textbits) as i64,
    );
    atomic_long_set(unsafe { core::ptr::addr_of_mut!((*rb).fail) }, 0i64);
    atomic_long_set(
        unsafe {
            core::ptr::addr_of_mut!((*descs
                .wrapping_offset(
                    _DESCS_COUNT!(descbits).wrapping_sub(1) as isize,
                )).state_var)
        },
        DESC0_SV!(descbits) as i64,
    );
    unsafe {
        (*descs
            .wrapping_offset(
                _DESCS_COUNT!(descbits).wrapping_sub(1) as isize,
            )).text_blk_lpos.begin = FAILED_LPOS as u64;
        (*descs
            .wrapping_offset(
                _DESCS_COUNT!(descbits).wrapping_sub(1) as isize,
            )).text_blk_lpos.next = FAILED_LPOS as u64;
        (*infos.wrapping_offset(0 as isize)).seq = (_DESCS_COUNT!(descbits) as u64)
            .wrapping_neg();
        (*infos.wrapping_offset(_DESCS_COUNT!(descbits).wrapping_sub(1) as isize)).seq = 0;
    }
}

/// prb_record_text_space() - Query the full actual used ringbuffer space for
///                           the text data of a reserved entry.
///
/// @e: The successfully reserved entry to query.
///
/// This is the public function available to writers to see how much actual
/// space is used in the ringbuffer to store the text data of the specified
/// entry.
///
/// This function is only valid if @e has been successfully reserved using
/// prb_reserve().
///
/// Context: Any context.
/// Return: The size in bytes used by the text data of the associated record.
#[unsafe(no_mangle)]
extern "C" fn prb_record_text_space(e: *mut prb_reserved_entry) -> u32 {
    unsafe { (*e).text_space }
}

static __slate_asm_string__prb_commit_0: [u8; 1] = *b"\0";

static __slate_asm_string__prb_commit_1: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_data_alloc_1: [u8; 1] = *b"\0";

static __slate_asm_string_data_alloc_2: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_data_realloc_1: [u8; 1] = *b"\0";

static __slate_asm_string_data_realloc_2: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_desc_reserve_1: [u8; 1] = *b"\0";

static __slate_asm_string_desc_reserve_2: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_desc_reserve_3: [u8; 1] = *b"\0";

static __slate_asm_string_desc_reserve_4: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_get_data_0: [u8; 1] = *b"\0";

static __slate_asm_string_get_data_1: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_get_data_10: [u8; 1] = *b"\0";

static __slate_asm_string_get_data_11: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_get_data_13: [u8; 1] = *b"\0";

static __slate_asm_string_get_data_14: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_get_data_3: [u8; 1] = *b"\0";

static __slate_asm_string_get_data_4: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_get_data_7: [u8; 1] = *b"\0";

static __slate_asm_string_get_data_8: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_prb_reserve_in_last_10: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_prb_reserve_in_last_4: [u8; 1] = *b"\0";

static __slate_asm_string_prb_reserve_in_last_5: [u8; 63] = *b"/home/takashi/c-corpus/linux/kernel/printk/printk_ringbuffer.c\0";

static __slate_asm_string_prb_reserve_in_last_9: [u8; 1] = *b"\0";
