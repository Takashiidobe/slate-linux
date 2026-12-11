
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
//!
//! Copyright (C) 1991, 1992  Linus Torvalds
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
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
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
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
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! label
//! Prevent speculative execution past this barrier.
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
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
//! writeable
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
//! Helper macro for scoped_guard().
//!
//! Note that the "!__is_cond_ptr(_name)" part of the condition ensures that
//! compiler would be sure that for the unconditional locks the body of the
//! loop (caller-provided code glued to the else clause) could not be skipped.
//! It is needed because the other part - "__guard_ptr(_name)(&scope)" - is too
//! hard to deduce (even if could be proven true for unconditional locks).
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
//! ARRAY_SIZE - get the number of elements in array @arr
//! @arr: array to be sized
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
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! signal pending
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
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
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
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
//! Helper macro to avoid gfp flags if they are the default one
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
//! Generate SD flag indexes
//! Resource type
//! ***DANGEROUS*** don't add guard page
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! set a selection
//! max nr of strings assigned to keys
//! See the comment in asm-generic/io.h about ioremap_np().
//! Shifted versions of the command enable bits are be used if the command
//! has no arguments (see kdb_check_flags). This allows commands, such as
//! go, to have different permissions depending upon whether it is called
//! with an argument.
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
// DECLARE_FLEX_ARRAY() - Declare a flexible array usable in a union
//
// @TYPE: The type of each flexible array element
// @NAME: The name of the flexible array member
//
// In order to have a flexible array member in a union or alone in a
// struct, it needs to be wrapped in an anonymous struct with at least 1
// named member, but that member can be empty.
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
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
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
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// strlen("ratelimit") + 1
// pr_warn - Print a warning-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_WARNING loglevel. It uses pr_fmt()
// to generate the format string.
// pr_info - Print an info-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_INFO loglevel. It uses pr_fmt() to
// generate the format string.
// pr_cont - Continues a previous log message in the same line.
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_CONT loglevel. It should only be
// used when continuing a log message with no newline ('\n') enclosed. Otherwise
// it defaults back to KERN_DEFAULT loglevel.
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
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
// "apic" Onboard APIC
// "sse"
// "pdpe1gb" GB pages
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
// The following macros are non-atomic versions of their non-underscored
// counterparts.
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
// Argument list too long
// Try again
// Text file busy
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
// restart by calling sys_restart_syscall
// Operation is not supported
// To support Context Analysis, we need to allow the compiler to see the
// acquisition and release of the context lock. However, the "cleanup" helpers
// wrap the lock in a struct passed through separate helper functions, which
// hides the lock alias from the compiler (no inter-procedural analysis).
//
// To make it work, we introduce an explicit alias to the context lock instance
// that is "cleaned" up with a separate cleanup helper. This helper is a dummy
// function that does nothing at runtime, but has the "_unlock" attribute to
// tell the compiler what happens at the end of the scope.
//
// To generalize the pattern, the WITH_LOCK_GUARD_1_ATTRS() macro should be used
// to redefine the constructor, which then also creates the alias variable with
// the right "cleanup" attribute, *after* DECLARE_LOCK_GUARD_1_ATTRS() has been
// used.
//
// Example usage:
//
//   DECLARE_LOCK_GUARD_1_ATTRS(mutex, __acquires(_T), __releases(*(struct mutex **)_T))
//   #define class_mutex_constructor(_T) WITH_LOCK_GUARD_1_ATTRS(mutex, _T)
//
// Note: To support the for-loop based scoped helpers, the auxiliary variable
// must be a pointer to the "class" type because it is defined in the same
// statement as the guard variable. However, we initialize it with the lock
// pointer (despite the type mismatch, the compiler's alias analysis still works
// as expected). The "_unlock" attribute receives a pointer to the auxiliary
// variable (a double pointer to the class type), and must be cast and
// dereferenced appropriately.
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
// strscpy - Copy a C-string into a sized buffer
// @dst: Where to copy the string to
// @src: Where to copy the string from
// @...: Size of destination buffer (optional)
//
// Copy the source string @src, or as much of it as fits, into the
// destination @dst buffer. The behavior is undefined if the string
// buffers overlap. The destination @dst buffer is always NUL terminated,
// unless it's zero-sized.
//
// The size argument @... is only required when @dst is not an array, or
// when the copy needs to be smaller than sizeof(@dst).
//
// Preferred to strncpy() since it always returns a valid string, and
// doesn't unnecessarily force the tail of the destination buffer to be
// zero padded. If padding is desired please use strscpy_pad().
//
// Returns the number of characters copied in @dst (not including the
// trailing %NUL) or -E2BIG if @size is 0 or the copy from @src was
// truncated.
// ZONE_MOVABLE allowed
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
// GFP_ZONE_BAD is a bitmap for all combinations of __GFP_DMA, __GFP_DMA32
// __GFP_HIGHMEM and __GFP_MOVABLE that are not permitted. One flag per
// entry starting with bit 0. Bit is set if the combination is not
// allowed.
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
// ptr must be evaluated and assigned to the temporary __ptr_pu before
// the assignment of x to __val_pu, to avoid any function calls
// involved in the ptr expression (possibly implicitly generated due
// to KASAN) from clobbering %ax.
// eval x once
// eval ptr once
// put_user - Write a simple value into user space.
// @x:   Value to copy to user space.
// @ptr: Destination address, in user space.
//
// Context: User context only. This function may sleep if pagefaults are
//          enabled.
//
// This macro copies a single simple value from kernel space to user
// space.  It supports simple types like char and int, but not larger
// data types like structures or arrays.
//
// @ptr must have pointer-to-simple-variable type, and @x must be assignable
// to the result of dereferencing @ptr.
//
// Return: zero on success, or -EFAULT on error.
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
// Generate SD flag bits
// Resource extended types
// No address assigned yet
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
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
macro_rules! ALIGN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x, $a)
    };
}

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

macro_rules! BITS_PER_TYPE__2 {
    () => {
        (core::mem::size_of::<u32>() as u64).wrapping_mul(8)
    };
}

macro_rules! BIT_WORD {
    ($nr:expr) => {
        ($nr) / 64
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_67>() as i32
    };
}

const CAP_SYS_ADMIN: i32 = 21i32;

const CON_DRIVER_FLAG_ATTR: i32 = 4i32;

const CON_DRIVER_FLAG_INIT: i32 = 2i32;

const CON_DRIVER_FLAG_MODULE: i32 = 1i32;

const CON_DRIVER_FLAG_ZOMBIE: i32 = 8i32;

const CUR_ALWAYS_BG: i32 = 0x000020i32;

const CUR_BG: i32 = 0x007000i32;

macro_rules! CUR_CHANGE {
    ($c:expr) => {
        ($c) & 0x00ff00
    };
}

const CUR_FG: i32 = 0x000700i32;

const CUR_INVERT_FG_BG: i32 = 0x000040i32;

macro_rules! CUR_MAKE {
    ($size:expr, $change:expr, $set:expr) => {
        ($size) | ($change) << 8i32 | ($set) << 16i32
    };
}

const CUR_NONE: i32 = 1i32;

macro_rules! CUR_SET {
    ($c:expr) => {
        (($c) & 0xff0000) >> 8i32
    };
}

macro_rules! CUR_SIZE {
    ($c:expr) => {
        ($c) & 0x00000f
    };
}

const CUR_SW: i32 = 0x000010i32;

const DEFAULT_BELL_DURATION: i32 = 1000i32 / 8i32;

const DEFAULT_BELL_PITCH: i32 = 750i32;

const DEFAULT_CURSOR_BLINK_MS: i32 = 200i32;

const EBUSY: i32 = 16i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const ENODATA: i32 = 61i32;

const ENODEV: i32 = 19i32;

const ENOMEM: i32 = 12i32;

const ENOSPC: i32 = 28i32;

const ENOSYS: i32 = 38i32;

const ENXIO: i32 = 6i32;

const EPERM: i32 = 1i32;

const ERESTARTSYS: i32 = 512i32;

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

/// Generate a mask for the specified type @t. Additional checks are made to
/// guarantee the value returned fits in that type, relying on
/// -Wshift-count-overflow compiler check to detect incompatible arguments.
/// For example, all these create build errors or warnings:
///
/// - GENMASK(15, 20): wrong argument order
/// - GENMASK(72, 15): doesn't fit unsigned long
/// - GENMASK_U32(33, 15): doesn't fit in a u32
macro_rules! GENMASK_TYPE {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!() >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            ) as $t
    };
}

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

const HZ: i32 = 1000i32;

const INT_MAX: i32 = (!0u32 >> 1i32) as i32;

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

/// IS_ERR_VALUE - Detect an error pointer.
/// @x: The pointer to check.
///
/// Like IS_ERR(), but does not generate a compiler warning if result is unused.
macro_rules! IS_ERR_VALUE {
    ($x:expr) => {
        unlikely!(((($x) as *mut ()) as u64) >= (4095i32.wrapping_neg() as u64))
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

const IUTF8: i32 = 0x4000i32;

const KD_FONT_OP_GET_TALL: i32 = 5i32;

const KD_FONT_OP_SET_TALL: i32 = 4i32;

const KD_GRAPHICS: i32 = 0x01i32;

const KD_TEXT: i32 = 0x00i32;

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

/// Maximum allocatable size
macro_rules! KMALLOC_MAX_SIZE {
    () => {
        1u64 << 10i32.wrapping_add(12i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const MAX_FONT_NAME: i32 = 32i32;

/// Change timeval to jiffies, trying to avoid the
/// most obvious overflows..
///
/// And some not so obvious.
///
/// Note that we don't want to return LONG_MAX, because
/// for various timeout reasons we often end up having
/// to wait "jiffies+1" in order to guarantee that we wait
/// at _least_ "jiffies" - so "jiffies+1" had better still
/// be positive.
macro_rules! MAX_JIFFY_OFFSET {
    () => {
        (((!0u64 >> 1i32) as i64) >> 1i32).wrapping_sub(1)
    };
}

const MAX_NR_CONSOLES: i32 = 63i32;

const MAX_NR_CON_DRIVER: i32 = 16i32;

const MIN_NR_CONSOLES: i32 = 1i32;

macro_rules! MKDEV {
    ($ma:expr, $mi:expr) => {
        ($ma) << 20i32 | $mi
    };
}

const MSEC_PER_SEC: i64 = 1000i64;

const NOTIFY_STOP: i32 = 0x0001i32 | 0x8000i32;

const NPAR: i32 = 16i32;

const N_TTY: i32 = 0i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

/// We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
macro_rules! PREEMPT_NEED_RESCHED {
    () => {
        !((1i64.wrapping_neg() as u64) >> 1i32)
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const SIZE_MAX: u64 = !(0i32 as u64);

const TTY_MAJOR: i32 = 4i32;

const TTY_NORMAL: i32 = 0i32;

const UCS_REPLACEMENT: i32 = 0xfffdi32;

const UCS_VS16: i32 = 0xfe0fi32;

const UCS_ZWS: i32 = 0x200bi32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

const USHRT_MAX: u16 = !0u32 as u16;

const VC_MAXCOL: i32 = 32767i32;

const VC_MAXROW: i32 = 32767i32;

const VC_TABSTOPS_COUNT: u32 = 256u32;

macro_rules! VESA_NO_BLANKING {
    () => {
        VESA_NO_BLANKING as i32
    };
}

macro_rules! VESA_VSYNC_SUSPEND {
    () => {
        VESA_VSYNC_SUSPEND as i32
    };
}

const VT_ALLOCATE: i32 = 0x0001i32;

const VT_AUTO: i32 = 0x00i32;

const VT_DEALLOCATE: i32 = 0x0002i32;

const VT_EVENT_BLANK: i32 = 0x0002i32;

const VT_EVENT_RESIZE: i32 = 0x0008i32;

const VT_EVENT_UNBLANK: i32 = 0x0004i32;

const VT_PREWRITE: i32 = 0x0005i32;

const VT_UPDATE: i32 = 0x0004i32;

const VT_WRITE: i32 = 0x0003i32;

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

macro_rules! __IRQ_MASK {
    ($x:expr) => {
        (1u64 << $x).wrapping_sub(1)
    };
}

macro_rules! __READ_ONCE {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i32) }
    };
}

macro_rules! __WRITE_ONCE {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut list_head,
                $val,
            )
        };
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

macro_rules! __chk_user_ptr {
    () => {
        0i32;
    };
}

/// __ffs - find first set bit in word
/// @word: The word to search
///
/// Undefined if no bit exists, so code should check against 0 first.
macro_rules! __ffs {
    ($word:expr) => {
        if unsafe { __slate_intrinsic_f217c4720f04f6db($word) } {
            ($word.trailing_zeros() as i32) as u64
        } else {
            variable__ffs($word)
        }
    };
}

macro_rules! __is_cond_ptr {
    () => {
        unsafe { class_console_lock_is_conditional }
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

macro_rules! __ismask {
    ($x:expr) => {
        unsafe {
            *(core::ptr::addr_of!(_ctype) as *const u8)
                .wrapping_offset(((($x) as u8) as i32) as isize)
        }
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__3 {
    () => {
        ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__2 {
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
macro_rules! __native_word {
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

macro_rules! __printk_index_emit {
    () => {};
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
macro_rules! __sign_use__3 {
    ($ux:expr) => {
        if is_signed_type__3!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<i32>() as u64) < 4) as i32),
                )
        }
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
macro_rules! __sign_use__4 {
    ($ux:expr) => {
        if is_signed_type__4!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32
                        .wrapping_mul(
                            (((const { core::mem::size_of::<u8>() }) as u64) < 4) as i32,
                        ),
                )
        }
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
macro_rules! __sign_use__2 {
    ($ux:expr) => {
        if is_signed_type__2!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32
                        .wrapping_mul(
                            (((const { core::mem::size_of::<u32>() }) as u64) < 4) as i32,
                        ),
                )
        }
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
macro_rules! __sign_use__5 {
    ($ux:expr) => {
        if is_signed_type__2!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<u32>() as u64) < 4) as i32),
                )
        }
    };
}

/// We need to compute the minimum and maximum values representable in a given
/// type. These macros may also be useful elsewhere. It would seem more obvious
/// to do something like:
///
/// #define type_min(T) (T)(is_signed_type(T) ? (T)1 << (8*sizeof(T)-1) : 0)
/// #define type_max(T) (T)(is_signed_type(T) ? ((T)1 << (8*sizeof(T)-1)) - 1 : ~(T)0)
///
/// Unfortunately, the middle expressions, strictly speaking, have
/// undefined behaviour, and at least some versions of gcc warn about
/// the type_max expression (but not if -fsanitize=undefined is in
/// effect; in that case, the warning is deferred to runtime...).
///
/// The slightly excessive casting in type_min is to make sure the
/// macros also produce sensible values for the exotic type _Bool. [The
/// overflow checkers only almost work for _Bool, but that's
/// a-feature-not-a-bug, since people shouldn't be doing arithmetic on
/// _Bools. Besides, the gcc builtins don't allow _Bool* as third
/// argument.]
///
/// Idea stolen from
/// https://mail-index.netbsd.org/tech-misc/2007/02/05/0000.html -
/// credit to Christian Biere.
macro_rules! __type_half_max {
    () => {
        (1i32 as u64)
            << 8u64
                .wrapping_mul(core::mem::size_of::<u64>() as u64)
                .wrapping_sub(1)
                .wrapping_sub((is_signed_type!() as i32) as u64)
    };
}

macro_rules! __type_max {
    () => {
        __type_half_max!().wrapping_sub(1).wrapping_add(__type_half_max!())
    };
}

macro_rules! __types_ok3__3 {
    ($ux:expr, $uy:expr, $uz:expr) => {
        __sign_use__4!($ux) & __sign_use__4!($uy) & __sign_use__4!($uz)
    };
}

macro_rules! __types_ok3 {
    ($ux:expr, $uy:expr, $uz:expr) => {
        __sign_use__5!($ux) & __sign_use__3!($uy) & __sign_use__5!($uz)
    };
}

macro_rules! __types_ok__3 {
    ($ux:expr, $uy:expr) => {
        __sign_use__3!($ux) & __sign_use__3!($uy)
    };
}

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use__2!($ux) & __sign_use__2!($uy)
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

macro_rules! absolute_pointer {
    ($val:expr) => {
        RELOC_HIDE!(($val) as *mut (), 0i32)
    };
}

macro_rules! alloc_tag_restore {
    () => {};
}

macro_rules! bitmap_size {
    ($nbits:expr) => {
        ALIGN!($nbits, 64i32) / 8
    };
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

macro_rules! clr_kbd {
    ($vc:expr, $x:expr) => {
        unsafe { vt_clr_kbd_mode_bit((*$vc).vc_num as u32, $x) };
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
                    .wrapping_offset(-(offsetof__3!() as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

const decarm: i32 = 2i32;

const decckm: i32 = 1i32;

macro_rules! in_interrupt {
    () => {
        irq_count!()
    };
}

/// in_range - Determine if a value lies within a range.
/// @val: Value to test.
/// @start: First value in range.
/// @len: Number of values in range.
///
/// This is more efficient than "if (start <= val && val < (start + len))".
/// It also gives a different answer if @start + @len overflows the size of
/// the type by a sufficient amount to encompass @val.  Decide for yourself
/// which behaviour you want, or prove that start + len never overflow.
/// Do not blindly replace one form with the other.
macro_rules! in_range {
    ($val:expr, $start:expr, $len:expr) => {
        {
            let __v: i32 = if (core::mem::size_of::<i32>() as u64)
                | (core::mem::size_of::<u32>() as u64)
                | (core::mem::size_of::<i32>() as u64)
                <= (core::mem::size_of::<u32>() as u64) {
                in_range32(($val) as u32, ($start) as u32, $len) as i32
            } else {
                in_range64(($val) as u64, ($start) as u64, ($len) as u64) as i32
            };
            __v
        }
    };
}

/// instrument_get_user() - add instrumentation to get_user()-like macros
/// @to: destination variable, may not be address-taken
///
/// get_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_get_user__2 {
    ($to:expr) => {
        let mut __v: u8;
        let mut __tmp: u64 = ($to) as u64;
        kmsan_unpoison_memory(
            core::ptr::addr_of_mut!(__tmp) as *const (),
            core::mem::size_of::<u64>() as u64,
        );
        let __v2: u8 = __tmp as u8;
        $to = __v2;
        __v = __v2;
    };
}

/// instrument_get_user() - add instrumentation to get_user()-like macros
/// @to: destination variable, may not be address-taken
///
/// get_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_get_user {
    ($to:expr) => {
        let mut __v: u32;
        let mut __tmp: u64 = ($to) as u64;
        kmsan_unpoison_memory(
            core::ptr::addr_of_mut!(__tmp) as *const (),
            core::mem::size_of::<u64>() as u64,
        );
        let __v2: u32 = __tmp as u32;
        $to = __v2;
        __v = __v2;
    };
}

/// instrument_put_user() - add instrumentation to put_user()-like macros
/// @from: source address
/// @ptr: userspace pointer to copy to
/// @size: number of bytes to copy
///
/// put_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_put_user__3 {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<u8>() as u64,
            0u64,
        );
    };
}

macro_rules! irq_count {
    () => {
        (preempt_count() as u64)
            & (__IRQ_MASK!(1i32.wrapping_add(3i32.wrapping_mul(IS_ENABLED__2!())))
                << 0i32
                    .wrapping_add(8i32)
                    .wrapping_add(8)
                    .wrapping_add(8)
                    .wrapping_add(4)
                | __IRQ_MASK!(4i32)
                    << 0i32.wrapping_add(8i32).wrapping_add(8).wrapping_add(8)
                | __IRQ_MASK!(8i32) << 0i32.wrapping_add(8i32))
    };
}

macro_rules! is_kbd {
    ($vc:expr, $x:expr) => {
        unsafe { vt_get_kbd_mode_bit((*$vc).vc_num as u32, $x) }
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__2 {
    () => {
        (1i32.wrapping_neg() as u32) < (1i32 as u32)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__4 {
    () => {
        ((1i32.wrapping_neg() as u8) as i32) < ((1i32 as u8) as i32)
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__3 {
    () => {
        (1i32.wrapping_neg() as i32) < 1i32
    };
}

macro_rules! isxdigit {
    ($c:expr) => {
        (__ismask!($c) as i32) & (0x04 | 0x40) != 0
    };
}

const kbdapplic: i32 = 0i32;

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

macro_rules! kmalloc_index {
    ($s:expr) => {
        __kmalloc_index($s, 1i32 != 0i32)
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

const lnm: i32 = 3i32;

const max_font_glyphs: i32 = 512i32;

const max_font_height: i32 = 128i32;

macro_rules! max_font_size {
    () => {
        512i32.wrapping_mul(64i32).wrapping_mul(128)
    };
}

const max_font_width: i32 = 64i32;

macro_rules! might_sleep {
    () => {
        might_resched();
    };
}

macro_rules! offsetof__3 {
    () => {
        0u64
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk {
    ($fmt:expr, $__VA_ARGS____0:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__2 {
    ($fmt:expr) => {
        printk_index_wrap__2!($fmt);
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__4 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3
        );
    };
}

/// printk - print a kernel message
/// @fmt: format string
///
/// This is printk(). It can be called from any context. We want it to work.
///
/// If printk indexing is enabled, _printk() is called from printk_index_wrap.
/// Otherwise, printk is simply #defined to _printk.
///
/// We try to grab the console_lock. If we succeed, it's easy - we log the
/// output and call the console drivers.  If we fail to get the semaphore, we
/// place the output into the log buffer and return. The current holder of
/// the console_sem will notice the new output in console_unlock(); and will
/// send it to the consoles before releasing the lock.
///
/// One effect of this deferred printing is that code which calls printk() and
/// then changes console_loglevel may break. This is because console_loglevel
/// is inspected when the actual printing occurs.
///
/// See also:
/// printf(3)
///
/// See the vsnprintf() documentation for format string extensions over C99.
macro_rules! printk__3 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

macro_rules! printk_index_wrap__2 {
    ($_fmt:expr) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8) };
    };
}

macro_rules! printk_index_wrap {
    ($_fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, $($__VA_ARGS__,)*) };
    };
}

/// Define the various spin_lock methods.  Note we define these
/// regardless of whether CONFIG_SMP or CONFIG_PREEMPTION are set. The
/// various methods are defined as nops in the case they are not
/// required.
macro_rules! raw_spin_trylock {
    ($lock:expr) => {
        unsafe { _raw_spin_trylock($lock) }
    };
}

macro_rules! raw_spin_unlock {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock($lock) };
    };
}

macro_rules! scr_readw {
    ($addr:expr) => {
        unsafe { *$addr }
    };
}

macro_rules! scr_writew {
    ($val:expr, $addr:expr) => {
        unsafe {
            *$addr = $val;
        }
    };
}

macro_rules! scr_writew__2 {
    ($val:expr, $addr:expr) => {
        unsafe {
            *$addr = ($val) as u16;
        }
    };
}

macro_rules! set_kbd {
    ($vc:expr, $x:expr) => {
        unsafe { vt_set_kbd_mode_bit((*$vc).vc_num as u32, $x) };
    };
}

/// small_const_nbits(n) is true precisely when it is known at compile-time
/// that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
/// various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
/// of size 0 are very rare, and a compile-time-known-size 0 is most likely
/// a sign of error. They will be handled correctly by the bit/bitmap APIs,
/// but using the out-of-line functions, so that the inline implementations
/// can unconditionally dereference the pointer(s).
macro_rules! small_const_nbits__2 {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_1c5364fcd9da51fe($nbits) }) && ($nbits) <= 64
            && ($nbits) > 0
    };
}

/// small_const_nbits(n) is true precisely when it is known at compile-time
/// that BITMAP_SIZE(n) is 1, i.e. 1 <= n <= BITS_PER_LONG. This allows
/// various bit/bitmap APIs to provide a fast inline implementation. Bitmaps
/// of size 0 are very rare, and a compile-time-known-size 0 is most likely
/// a sign of error. They will be handled correctly by the bit/bitmap APIs,
/// but using the out-of-line functions, so that the inline implementations
/// can unconditionally dereference the pointer(s).
macro_rules! small_const_nbits {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_f217c4720f04f6db($nbits) }) && ($nbits) <= 64
            && ($nbits) > 0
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

/// swap - swap values of @a and @b
/// @a: first value
/// @b: second value
macro_rules! swap__2 {
    ($a:expr, $b:expr) => {
        let __tmp: *mut u16 = $a;
        $a = $b;
        $b = __tmp;
    };
}

/// tty_alloc_driver - allocate tty driver
/// @lines: count of lines this driver can handle at most
/// @flags: some of enum tty_driver_flag, will be set in driver->flags
///
/// Returns: struct tty_driver or a PTR-encoded error (use IS_ERR() and friends).
macro_rules! tty_alloc_driver {
    ($lines:expr, $flags:expr) => {
        unsafe {
            __tty_alloc_driver(
                ($lines) as u32,
                core::ptr::null_mut::<module>(),
                ($flags) as u64,
            )
        }
    };
}

macro_rules! type_max {
    () => {
        __type_max!()
    };
}

macro_rules! unlikely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! update_screen {
    ($x:expr) => {
        redraw_screen($x, 0i32);
    };
}

macro_rules! vt_get_kmsg_redirect {
    () => {
        vt_kmsg_redirect(1i32.wrapping_neg())
    };
}

macro_rules! wake_up_interruptible {
    ($x:expr) => {
        unsafe { __wake_up($x, 0x00000001u32, 1i32, core::ptr::null_mut::<()>()) };
    };
}

unsafe extern "C" {
    static mut oops_in_progress: i32;
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __SCK__might_resched: static_call_key;
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut jiffies: u64;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static param_ops_byte: kernel_param_ops;
    static param_ops_int: kernel_param_ops;
    static param_array_ops: kernel_param_ops;
    static _ctype: [u8; 0];
    static mut tty_std_termios: ktermios;
    static tty_class: class;
    static dummy_con: consw;
    static mut ignore_console_lock_warning: __SlateRecord_types_h_188;
    static mut vt_dont_switch: bool;
    fn panic(arg0: *const u8, ...);
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __compiletime_assert_0();
    fn __compiletime_assert_1();
    fn __bad_size_call_parameter();
    fn __compiletime_assert_29();
    fn __xchg_wrong_size();
    fn __cmpxchg_wrong_size();
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn memdup_user(arg0: *const (), arg1: u64) -> *mut ();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memmove(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn strlen(arg0: *const u8) -> u64;
    fn kmemdup_noprof(arg0: *const (), arg1: u64, arg2: u32) -> *mut ();
    fn simple_strtoul(arg0: *const u8, arg1: *mut *mut u8, arg2: u32) -> u64;
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn _raw_spin_trylock(arg0: *mut raw_spinlock) -> i32;
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn __init_waitqueue_head(
        arg0: *mut wait_queue_head,
        arg1: *const u8,
        arg2: *mut lock_class_key,
    );
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn mod_timer(arg0: *mut timer_list, arg1: u64) -> i32;
    fn timer_delete_sync(arg0: *mut timer_list) -> i32;
    fn timer_delete(arg0: *mut timer_list) -> i32;
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn atomic_notifier_chain_register(
        arg0: *mut atomic_notifier_head,
        arg1: *mut notifier_block,
    ) -> i32;
    fn atomic_notifier_chain_unregister(
        arg0: *mut atomic_notifier_head,
        arg1: *mut notifier_block,
    ) -> i32;
    fn atomic_notifier_call_chain(
        arg0: *mut atomic_notifier_head,
        arg1: u64,
        arg2: *mut (),
    ) -> i32;
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn strncpy_from_user(arg0: *mut u8, arg1: *const u8, arg2: i64) -> i64;
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn capable(arg0: i32) -> bool;
    fn put_pid(arg0: *mut pid);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kvmalloc_node_noprof(arg0: u64, arg1: u64, arg2: u32, arg3: i32) -> *mut ();
    fn kvfree(arg0: *const ());
    fn register_chrdev_region(arg0: u32, arg1: u32, arg2: *const u8) -> i32;
    fn sysfs_notify(arg0: *mut kobject, arg1: *const u8, arg2: *const u8);
    fn sysfs_emit(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn __module_get(arg0: *mut module);
    fn try_module_get(arg0: *mut module) -> bool;
    fn module_put(arg0: *mut module);
    fn class_register(arg0: *const class) -> i32;
    fn device_create_with_groups(
        arg0: *const class,
        arg1: *mut device,
        arg2: u32,
        arg3: *mut (),
        arg4: *mut *const attribute_group,
        arg5: *const u8,
        ...
    ) -> *mut device;
    fn device_destroy(arg0: *const class, arg1: u32);
    fn cdev_init(arg0: *mut cdev, arg1: *const file_operations);
    fn cdev_add(arg0: *mut cdev, arg1: u32, arg2: u32) -> i32;
    fn __tty_alloc_driver(arg0: u32, arg1: *mut module, arg2: u64) -> *mut tty_driver;
    fn tty_register_driver(arg0: *mut tty_driver) -> i32;
    fn tty_port_init(arg0: *mut tty_port);
    fn tty_port_put(arg0: *mut tty_port);
    fn tty_port_install(
        arg0: *mut tty_port,
        arg1: *mut tty_driver,
        arg2: *mut tty_struct,
    ) -> i32;
    fn vcs_init() -> i32;
    fn tty_do_resize(arg0: *mut tty_struct, arg1: *mut winsize) -> i32;
    fn vt_ioctl(arg0: *mut tty_struct, arg1: u32, arg2: u64) -> i32;
    fn vt_compat_ioctl(arg0: *mut tty_struct, arg1: u32, arg2: u64) -> i64;
    fn __tty_insert_flip_string_flags(
        arg0: *mut tty_port,
        arg1: *const u8,
        arg2: *const u8,
        arg3: bool,
        arg4: u64,
    ) -> u64;
    fn tty_flip_buffer_push(arg0: *mut tty_port);
    fn hex_to_bin(arg0: u8) -> i32;
    fn vzalloc_noprof(arg0: u64) -> *mut ();
    fn vfree(arg0: *const ());
    fn register_console(arg0: *mut console);
    fn console_lock();
    fn console_unlock();
    fn is_console_locked() -> i32;
    fn vcs_make_sysfs(arg0: i32);
    fn vcs_remove_sysfs(arg0: i32);
    fn vc_SAK(arg0: *mut work_struct);
    fn inverse_translate(arg0: *const vc_data, arg1: u16, arg2: bool) -> u16;
    fn set_translate(arg0: u32, arg1: *mut vc_data) -> *mut u16;
    fn conv_uni_to_pc(arg0: *mut vc_data, arg1: i64) -> i32;
    fn console_map_init();
    fn ucs_get_width(arg0: u32) -> u32;
    fn ucs_recompose(arg0: u32, arg1: u32) -> u32;
    fn ucs_get_fallback(arg0: u32) -> u32;
    fn kd_mksound(arg0: u32, arg1: u32);
    fn con_set_default_unimap(arg0: *mut vc_data) -> i32;
    fn con_free_unimap(arg0: *mut vc_data);
    fn vt_event_post(arg0: u32, arg1: u32, arg2: u32);
    fn change_console(arg0: *mut vc_data);
    fn reset_vc(arg0: *mut vc_data);
    fn vt_get_shift_state() -> i32;
    fn vt_reset_keyboard(arg0: u32);
    fn vt_get_kbd_mode_bit(arg0: u32, arg1: i32) -> i32;
    fn vt_set_kbd_mode_bit(arg0: u32, arg1: i32);
    fn vt_clr_kbd_mode_bit(arg0: u32, arg1: i32);
    fn vt_set_led_state(arg0: u32, arg1: i32);
    fn vt_kbd_con_start(arg0: u32);
    fn vt_kbd_con_stop(arg0: u32);
    fn clear_selection();
    fn set_selection_user(arg0: *const tiocl_selection, arg1: *mut tty_struct) -> i32;
    fn paste_selection(arg0: *mut tty_struct) -> i32;
    fn sel_loadlut(arg0: *mut u32) -> i32;
    fn vc_is_sel(arg0: *const vc_data) -> bool;
    fn kbd_init() -> i32;
    fn vt_set_leds_compute_shiftstate();
    fn gcd(arg0: u64, arg1: u64) -> u64;
    fn __compiletime_assert_543();
    fn __compiletime_assert_546();
    fn __compiletime_assert_549();
    fn __compiletime_assert_564();
    fn __compiletime_assert_565();
    fn __compiletime_assert_569();
    fn __compiletime_assert_572();
    fn __compiletime_assert_575();
    fn __compiletime_assert_578();
    fn __compiletime_assert_581();
    fn __compiletime_assert_585();
    fn __compiletime_assert_586();
    fn __compiletime_assert_590();
    fn __compiletime_assert_591();
    fn __compiletime_assert_595();
    fn __compiletime_assert_596();
    fn __compiletime_assert_600();
    fn __compiletime_assert_601();
    fn __compiletime_assert_604();
    fn __compiletime_assert_626();
    fn __compiletime_assert_629();
    fn __compiletime_assert_674();
    fn __compiletime_assert_677();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.objectsize.i64.p0"]
    fn __slate_intrinsic_2913c0303de876b3(
        arg0: *const (),
        arg1: bool,
        arg2: bool,
        arg3: bool,
    ) -> u64;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_e1c548fa55baa574(arg0: i64) -> bool;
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

impl hlist_node {
    const ZERO: Self = Self {
        next: core::ptr::null_mut(),
        pprev: core::ptr::null_mut(),
    };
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

fn kasan_check_read(p: *const (), size: u32) -> bool {
    true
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
#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_site {
    addr: i32,
    key: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_static_call_types_h_65 {
    r#type: u64,
    mods: *mut static_call_mod,
    sites: *mut static_call_site,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_mod {}

// __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
// the symbol table so that objtool can reference it when it generates the
// .static_call_sites section.
#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_key {
    func: *mut (),
    __slate_anon_1: __SlateRecord_static_call_types_h_65,
}

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely!(overflow) != 0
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

impl lock_class_key {
    const ZERO: Self = Self {};
}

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

fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_0() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_1() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
}

// list_entry - get the struct for this entry
// @ptr:	the &struct list_head pointer.
// @type:	the type of the struct this is embedded in.
// @member:	the name of the list_head within the struct.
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
struct io_bitmap {}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_29() };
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

fn kmsan_unpoison_memory(address: *const (), size: u64) {}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[inline(always)]
fn arch_set_bit(nr: i64, addr: *mut u64) {
    if unsafe { __slate_intrinsic_e1c548fa55baa574(nr) } {
        unsafe {
            core::arch::asm!(
                "lock orb {1:l},({0:r})",
                in(reg) (((addr as *mut ()) as *const u8)
                    .wrapping_offset((nr >> 3i32) as isize) as *mut ()) as *mut u8,
                in(reg) 1i32 << (nr & 7i64),
                options(nostack, att_syntax),
            );
        }
    } else {
        unsafe {
            core::arch::asm!(
                "lock  btsq  {1:r},({0:r})",
                in(reg) addr as *mut i64,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
    }
}

#[inline(always)]
fn variable__ffs(mut word: u64) -> u64 {
    unsafe {
        core::arch::asm!(
            "tzcnt {1:r},{0:r}",
            lateout(reg) word,
            in(reg) word,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    word
}

// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "32: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 32b - ., 3; .popsection\n# {0}",
                    const 32i32,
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
                    "33: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 33b - ., 4; .popsection\n# {0}",
                    const 33i32,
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
fn set_bit(nr: i64, addr: *mut u64) {
    instrument_atomic_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_set_bit(nr, addr);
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

// 4th level page in 5-level paging case
// 3rd level page
// PMD_SHIFT determines the size of the area a middle-level
// page table can map
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_67 {}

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
    __slate_bits_0: __slate_bits::__SlateBits119U0,
}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn IS_ERR_OR_NULL(ptr: *const ()) -> bool {
    unlikely!(ptr.is_null()) != 0 || IS_ERR_VALUE!(ptr as u64) != 0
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
    __slate_bits_0: __slate_bits::__SlateBits124U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[inline(always)]
fn arch_atomic_try_cmpxchg(
    v: *mut __SlateRecord_types_h_188,
    old__0: &mut i32,
    new: i32,
) -> bool {
    let mut __v0: i64;
    let mut success: bool = false;
    let _old: *mut i32 = old__0 as *mut i32;
    let mut __old: i32 = unsafe { *_old };
    let __new: i32 = new;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            let __ptr: *mut u8 = unsafe {
                core::ptr::addr_of_mut!((*v).counter) as *mut u8
            };
            let __t0: u8;
            unsafe {
                core::arch::asm!(
                    "lock cmpxchgb {2:e}, ({1:r})\nsetz {0}",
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
                    "lock cmpxchgw {2:e}, ({1:r})\nsetz {0}",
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
                    "lock cmpxchgl {2:e}, ({1:r})\nsetz {0}",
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
                    "lock cmpxchgq {2:e}, ({1:r})\nsetz {0}",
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
    if unlikely!(!success) != 0 {
        unsafe {
            *_old = __old;
        }
    }
    __v0 = success as i64;
    __v0 != 0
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

#[inline(always)]
fn raw_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    arch_atomic_read(v)
}

#[inline(always)]
fn raw_atomic_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_188,
    old__0: &mut i32,
    new: i32,
) -> bool {
    arch_atomic_try_cmpxchg(v, old__0, new)
}

#[inline(always)]
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
}

#[inline(always)]
fn atomic_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_188,
    old__0: &mut i32,
    new: i32,
) -> bool {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    instrument_read_write(
        (old__0 as *mut i32) as *const (),
        core::mem::size_of::<i32>() as u64,
    );
    raw_atomic_try_cmpxchg_relaxed(v, old__0, new)
}

#[inline(always)]
fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        let mut val: u64 = 0;
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        val = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs!(val) } else { size };
    }
    unsafe { _find_next_bit(addr, size, offset) }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

fn memset16(mut s: *mut u16, v: u16, mut n: u64) -> *mut () {
    let s0: *mut u16 = s;
    unsafe {
        core::arch::asm!(
            "rep stosw",
            inlateout("di") s => s,
            inlateout("cx") n => n,
            in("ax") v,
            options(nostack, att_syntax),
        );
    }
    s0 as *mut ()
}

fn memset32(mut s: *mut u32, v: u32, mut n: u64) -> *mut () {
    let s0: *mut u32 = s;
    unsafe {
        core::arch::asm!(
            "rep stosl",
            inlateout("di") s => s,
            inlateout("cx") n => n,
            in("ax") v,
            options(nostack, att_syntax),
        );
    }
    s0 as *mut ()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[inline(always)]
fn bitmap_zero(dst: *mut u64, nbits: u32) {
    let len: u32 = bitmap_size!(nbits);
    if small_const_nbits__2!(nbits) {
        unsafe {
            *dst = 0;
        }
    } else {
        unsafe { memset(dst as *mut (), 0i32, len as u64) };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
// max3 - return maximum of three values
// @x: first value
// @y: second value
// @z: third value
// clamp - return a value clamped to a given range with typechecking
// @val: current value
// @lo: lowest allowable value
// @hi: highest allowable value
//
// This macro checks @val/@lo/@hi to make sure they have compatible
// signedness.
fn in_range64(val: u64, start: u64, len: u64) -> bool {
    val.wrapping_sub(start) < len
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

fn in_range32(val: u32, start: u32, len: u32) -> bool {
    val.wrapping_sub(start) < len
}

// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_nodemask_types_h_17 {
    bits: [u64; 1],
}

#[inline(always)]
fn might_resched() {
    let mut __v0: Option<unsafe extern "C" fn() -> i32>;
    __v0 = unsafe {
        core::mem::transmute::<*const (), Option<unsafe extern "C" fn() -> i32>>(
            __SCT__might_resched as *const (),
        )
    };
    unsafe { __v0.unwrap()() };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__might_resched_42: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

fn might_fault() {}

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
    __slate_bits_0: __slate_bits::__SlateBits125U0,
    pkru: u32,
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

#[inline(always)]
fn preempt_count() -> i32 {
    let mut __v0: u64;
    let mut pfo_val__: u64 = 0;
    unsafe {
        core::arch::asm!(
            "movq %gs:{1}(%rip), {0:r}",
            lateout(reg) pfo_val__,
            sym __preempt_count,
            options(pure, readonly, nostack, att_syntax),
        );
    }
    __v0 = (pfo_val__ as u64) as u64;
    (__v0 & !PREEMPT_NEED_RESCHED!()) as i32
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
struct hrtimer_clock_base {}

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
struct alloc_tag_counters {
    bytes: u64,
    calls: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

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
struct timerqueue_head {
    rb_root: rb_root_cached,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct timerqueue_linked_node {
    node: rb_node_linked,
    expires: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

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
struct timer_list {
    entry: hlist_node,
    expires: u64,
    function: Option<unsafe extern "C" fn(*mut timer_list)>,
    flags: u32,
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
struct k_sigaction {
    sa: sigaction,
}

// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
#[inline(always)]
fn spin_trylock(lock: *mut spinlock) -> i32 {
    unsafe { raw_spin_trylock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock)) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[inline(always)]
fn spin_unlock(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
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
struct syscall_user_dispatch {
    selector: *mut u8,
    offset: u64,
    len: u64,
    on_dispatch: bool,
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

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
struct user_namespace {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
    __slate_bits_0: __slate_bits::__SlateBits281U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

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
    __slate_bits_0: __slate_bits::__SlateBits68U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits68U1,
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
    __slate_bits_2: __slate_bits::__SlateBits68U2,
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
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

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
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

fn refcount_read(r: *const refcount_struct) -> u32 {
    atomic_read(unsafe { core::ptr::addr_of!((*r).refs) }) as u32
}

fn __refcount_add_not_zero(
    i: i32,
    r: *mut refcount_struct,
    oldp: Option<&mut i32>,
) -> bool {
    let mut oldp = oldp;
    let mut old__0: i32 = refcount_read(r as *const refcount_struct) as i32;
    while !(old__0 == 0) {
        if {
            let __t0 = unsafe { core::ptr::addr_of_mut!((*r).refs) };
            let __t1 = old__0.wrapping_add(i);
            atomic_try_cmpxchg_relaxed(__t0, &mut old__0, __t1)
        } {
            break;
        }
    }
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old__0;
    }
    if unlikely!(old__0 < 0 || old__0.wrapping_add(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_NOT_ZERO_OVF) };
    }
    old__0 != 0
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

fn __refcount_inc_not_zero(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_add_not_zero(1i32, r, oldp.as_deref_mut())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

fn refcount_inc_not_zero(r: *mut refcount_struct) -> bool {
    __refcount_inc_not_zero(r, None)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

fn kref_get_unless_zero(kref: *mut kref) -> i32 {
    refcount_inc_not_zero(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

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
struct mem_cgroup {}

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
struct swait_queue_head {
    lock: raw_spinlock,
    task_list: list_head,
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
struct completion {
    done: u32,
    wait: swait_queue_head,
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

fn _msecs_to_jiffies(m: u32) -> u64 {
    ((m as i64).wrapping_add(MSEC_PER_SEC / (HZ as i64)).wrapping_sub(1)
        / (MSEC_PER_SEC / (HZ as i64))) as u64
}

#[inline(always)]
fn msecs_to_jiffies(m: u32) -> u64 {
    if unsafe { __slate_intrinsic_1c5364fcd9da51fe(m) } {
        if (m as i32) < 0 {
            return MAX_JIFFY_OFFSET!() as u64;
        }
        return _msecs_to_jiffies(m);
    } else {
        return unsafe { __msecs_to_jiffies(m) };
    }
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

fn __init_work(work: *mut work_struct, onstack: i32) {}

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
}

fn schedule_work(work: *mut work_struct) -> bool {
    queue_work(unsafe { system_percpu_wq }, work)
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
struct folio_queue {}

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
struct notifier_block {
    notifier_call: Option<unsafe extern "C" fn(*mut notifier_block, u64, *mut ()) -> i32>,
    next: *mut notifier_block,
    priority: i32,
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
struct atomic_notifier_head {
    lock: spinlock,
    head: *mut notifier_block,
}

// Suits me
// Don't call further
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
struct uprobes_state {
    xol_area: *mut xol_area,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_286 {
    val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits411U0,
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

// Opaque type representing current VMA (vm_area_struct) flag state. Must be
// accessed via vma_flags_xxx() helper functions.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_869 {
    __vma_flags: [u64; 1],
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
struct rhash_head {
    next: *mut rhash_head,
}

fn check_object_size(ptr: *const (), n: u64, to_user: bool) {}

fn copy_overflow(size: i32, count: u64) {
    if IS_ENABLED__2!() != 0 {
        unsafe { __copy_overflow(size, count) };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

#[inline(always)]
fn check_copy_size(addr: *const (), bytes: u64, is_source: bool) -> bool {
    let sz: i32 = unsafe {
        __slate_intrinsic_2913c0303de876b3(
            addr,
            const { false },
            const { false },
            const { false },
        ) as i32
    };
    if unlikely!(sz >= 0 && (sz as u64) < bytes) != 0 {
        if !unsafe { __slate_intrinsic_f217c4720f04f6db(bytes) } {
            copy_overflow(sz, bytes);
        } else {
            if is_source {
                unsafe { __bad_copy_from() };
            } else {
                unsafe { __bad_copy_to() };
            }
        }
        return false;
    }
    let mut __v0: i64;
    let __ret_warn_on: i32 = (bytes > (INT_MAX as u64)) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "203: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 203b - ., 3; .popsection\n# {0}",
                const 203i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_check_copy_size_1,
                sym __slate_asm_string_check_copy_size_2,
                const 57i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "204: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 204b - ., 4; .popsection\n# {0}",
                const 204i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return false;
    }
    check_object_size(addr, bytes, is_source);
    true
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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

#[inline(always)]
fn copy_from_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(to as *const (), n, false) {
        return n;
    }
    unsafe { _copy_from_user(to, from, n) }
}

#[inline(always)]
fn copy_to_user(to: *mut (), from: *const (), n: u64) -> u64 {
    if !check_copy_size(from, n, true) {
        return n;
    }
    unsafe { _copy_to_user(to, from, n) }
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
struct key_tag {
    rcu: callback_head,
    usage: refcount_struct,
    removed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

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
struct upid {
    nr: i32,
    ns: *mut pid_namespace,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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
struct task_cputime_atomic {
    utime: __SlateRecord_types_h_195,
    stime: __SlateRecord_types_h_195,
    sum_exec_runtime: __SlateRecord_types_h_195,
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
struct thread_group_cputimer {
    cputime_atomic: task_cputime_atomic,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
    __slate_bits_0: __slate_bits::__SlateBits284U0,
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
    if !(__native_word!()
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
struct io_uring_cmd {}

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
struct ns_common {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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

// 192 bytes
#[repr(C)]
#[derive(Clone, Copy)]
union shortname_store {
    string: [u8; 40],
    words: [u64; 5],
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

#[repr(C)]
#[derive(Clone, Copy)]
struct module_param_attrs {}

fn mnt_idmap(mnt: &vfsmount) -> *mut mnt_idmap {
    // Pairs with smp_store_release() in do_idmap_mount().
    let mut __v0: *mut mnt_idmap;
    if !(__native_word__2!()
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
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits565U0,
    rcu: callback_head,
    r#ref: *mut percpu_ref,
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
struct percpu_ref {
    percpu_count_ptr: u64,
    data: *mut percpu_ref_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_slab_h_532 {}

// no-op
#[inline(always)]
fn __free_kfree(p: *mut ()) {
    let _T: *mut () = unsafe { *(p as *mut *mut ()) };
    if !IS_ERR_OR_NULL(_T as *const ()) {
        unsafe { kfree(_T as *const ()) };
    }
}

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
            unsafe { __compiletime_assert_392() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "393: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 393b - ., 3; .popsection\n# {0}",
                const 393i32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {}

#[inline(always)]
fn __free_kvfree(p: *mut ()) {
    let _T: *mut () = unsafe { *(p as *mut *mut ()) };
    if !IS_ERR_OR_NULL(_T as *const ()) {
        unsafe { kvfree(_T as *const ()) };
    }
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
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
union __SlateRecord_device_h_108 {
    show: Option<unsafe extern "C" fn(*mut device, *mut device_attribute, *mut u8) -> i64>,
    show_const: Option<unsafe extern "C" fn(*mut device, *const device_attribute, *mut u8) -> i64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_device_h_114 {
    store: Option<unsafe extern "C" fn(*mut device, *mut device_attribute, *const u8, u64) -> i64>,
    store_const: Option<unsafe extern "C" fn(*mut device, *const device_attribute, *const u8, u64) -> i64>,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct fasync_struct {
    fa_lock: rwlock,
    magic: i32,
    fa_fd: i32,
    fa_next: *mut fasync_struct,
    fa_file: *mut file,
    fa_rcu: callback_head,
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
struct serial_icounter_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct serial_struct {}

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
struct proc_dir_entry {}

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
union __SlateRecord_tty_buffer_h_11 {
    next: *mut tty_buffer,
    free: llist_node,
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
struct __SlateRecord_tty_port_h_118 {
    __slate_anon_0: __SlateRecord_tty_port_h_118_2,
    buf: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_tty_port_h_118_2 {
    kfifo: __kfifo,
    r#type: *mut u8,
    const_type: *const u8,
    rectype: *mut [u8; 0],
    ptr: *mut u8,
    ptr_const: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_h_212 {
    lock: spinlock,
    stopped: bool,
    tco_stopped: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_tty_h_218 {
    pgrp: *mut pid,
    session: *mut pid,
    lock: spinlock,
    pktstatus: u8,
    packet: bool,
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
    __slate_bits_0: __slate_bits::__SlateBits633U0,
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
union __SlateRecord_vmalloc_h_53 {
    next: *mut vm_struct,
    llnode: llist_node,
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
struct printk_buffers {}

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

// Permissions on a sysfs file: you didn't miss the 0 prefix did you?
// USER_READABLE >= GROUP_READABLE >= OTHER_READABLE
// USER_WRITABLE >= GROUP_WRITABLE
// OTHER_WRITABLE?  Generally considered a bad idea.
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
    __slate_bits_0: __slate_bits::__SlateBits576U0,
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
struct uni_pagedict {}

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

// module_param - typesafe helper for a module/cmdline parameter
// @name: the variable to alter, and exposed parameter name.
// @type: the type of the parameter
// @perm: visibility in sysfs.
//
// @name becomes the module parameter, or (prefixed by KBUILD_MODNAME and a
// ".") the kernel commandline parameter.  Note that - is changed to _, so
// the user can use "foo-bar=1" even for variable "foo_bar".
//
// @perm is 0 if the variable is not to appear in sysfs, or 0444
// for world-readable, 0644 for root-writable, etc.  Note that if it
// is writable, you may need to use kernel_param_lock() around
// accesses (esp. charp, which can be kfreed when it changes).
//
// The @type is simply pasted to refer to a param_ops_##type and a
// param_check_##type: for convenience many standard types are provided but
// you can create your own by defining those variables.
//
// Standard types are:
// 	byte, hexint, short, ushort, int, uint, long, ulong
// 	charp: a character pointer
// 	bool: a bool, values 0/1, y/n, Y/N.
// 	invbool: the above, only sense-reversed (N = true).
// module_param_named - typesafe helper for a renamed module/cmdline parameter
// @name: a valid C identifier which is the parameter name.
// @value: the actual lvalue to alter.
// @type: the type of the parameter
// @perm: visibility in sysfs.
//
// Usually it's a good idea to have variable names and user-exposed names the
// same, but that's harder if the variable must be non-static or is inside a
// structure.  This allows exposure under a different name.
// module_param_cb - general callback for a module/cmdline parameter
// @name: a valid C identifier which is the parameter name.
// @ops: the set & get operations for this parameter.
// @arg: args for @ops
// @perm: visibility in sysfs.
//
// The ops can have NULL set or get functions.
// This is the fundamental function for registering boot/module parameters.
// core_param - define a historical core kernel parameter.
// @name: the name of the cmdline and sysfs parameter (often the same as var)
// @var: the variable
// @type: the type of the parameter
// @perm: visibility in sysfs
//
// core_param is just like module_param(), but cannot be modular and
// doesn't add a prefix (such as "printk.").  This is for compatibility
// with __setup(), and it makes sense as truly core parameters aren't
// tied to the particular file they're in.
// All the helper functions
//
// The macros to do compile-time type checking stolen from Jakub
// Jelinek, who IIRC came up with this idea for the 2.4 module init code.
// module_param_array - a parameter which is an array of some type
// @name: the name of the array variable
// @type: the type, as per module_param()
// @nump: optional pointer filled in with the number written
// @perm: visibility in sysfs
//
// Input and output are as comma-separated values.  Commas inside values
// don't work properly (eg. an array of charp).
//
// ARRAY_SIZE(@name) is used to determine the number of elements in the
// array, so the definition must be visible.
// module_param_array_named - renamed parameter which is an array of some type
// @name: a valid C identifier which is the parameter name
// @array: the name of the array variable
// @type: the type, as per module_param()
// @nump: optional pointer filled in with the number written
// @perm: visibility in sysfs
//
// This exposes a different name than the actual variable name.  See
// module_param_named() for why this might be necessary.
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
struct __SlateRecord_vt_c_161 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_161_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_161_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_161_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_161_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_161_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_163 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_163_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_163_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_163_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_163_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_163_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_167 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_167_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_167_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_167_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_167_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_167_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_182 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_182_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_182_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_182_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_182_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_182_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1408_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1415_7 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_1422_7 {}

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
struct __SlateRecord_vt_c_3046 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3817 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3817_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3817_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3817_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3817_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3817_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3818 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3818_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3818_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3818_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3818_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3818_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3819 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3819_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3819_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3819_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3819_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3819_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3944 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3944_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3944_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3944_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3944_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_3944_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4315 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4315_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4315_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4315_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4315_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4315_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4316 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4316_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4316_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4316_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4316_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_vt_c_4316_6 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_HARDWALL_BIT: u32 = 20;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const REFCOUNT_ADD_NOT_ZERO_OVF: u32 = 0;

const WORK_OFFQ_POOL_SHIFT: u32 = 21;

const WORK_OFFQ_POOL_BITS: u32 = 31;

const WORK_STRUCT_STATIC: u32 = 0;

const WORK_CPU_UNBOUND: u32 = 64;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const TTY_DRIVER_RESET_TERMIOS: u32 = 2;

const TTY_DRIVER_REAL_RAW: u32 = 4;

const TTY_DRIVER_TYPE_CONSOLE: u32 = 1;

const VESA_NO_BLANKING: u32 = 0;

const VESA_VSYNC_SUSPEND: u32 = 1;

const VESA_BLANK_MAX: u32 = 3;

const SM_UP: u32 = 0;

const SM_DOWN: u32 = 1;

const VCI_HALF_BRIGHT: u32 = 0;

const VCI_NORMAL: u32 = 1;

const VCI_BOLD: u32 = 2;

const CON_PRINTBUFFER: u32 = 1;

const LAT1_MAP: u32 = 0;

const GRAF_MAP: u32 = 1;

const IBMPC_MAP: u32 = 2;

const USER_MAP: u32 = 3;

const blank_off: u32 = 0;

const blank_normal_wait: u32 = 1;

const blank_vesa_wait: u32 = 2;

const EPecma: u32 = 0;

const EPdec: u32 = 1;

const EPeq: u32 = 2;

const EPgt: u32 = 3;

const EPlt: u32 = 4;

const CSI_J_CURSOR_TO_END: u32 = 0;

const CSI_J_START_TO_CURSOR: u32 = 1;

const CSI_J_VISIBLE: u32 = 2;

const CSI_J_FULL: u32 = 3;

const CSI_K_CURSOR_TO_LINEEND: u32 = 0;

const CSI_K_LINESTART_TO_CURSOR: u32 = 1;

const CSI_K_LINE: u32 = 2;

const CSI_m_DEFAULT: u32 = 0;

const CSI_m_BOLD: u32 = 1;

const CSI_m_HALF_BRIGHT: u32 = 2;

const CSI_m_ITALIC: u32 = 3;

const CSI_m_UNDERLINE: u32 = 4;

const CSI_m_BLINK: u32 = 5;

const CSI_m_REVERSE: u32 = 7;

const CSI_m_PRI_FONT: u32 = 10;

const CSI_m_ALT_FONT1: u32 = 11;

const CSI_m_ALT_FONT2: u32 = 12;

const CSI_m_DOUBLE_UNDERLINE: u32 = 21;

const CSI_m_NORMAL_INTENSITY: u32 = 22;

const CSI_m_NO_ITALIC: u32 = 23;

const CSI_m_NO_UNDERLINE: u32 = 24;

const CSI_m_NO_BLINK: u32 = 25;

const CSI_m_NO_REVERSE: u32 = 27;

const CSI_m_FG_COLOR_BEG: u32 = 30;

const CSI_m_FG_COLOR: u32 = 38;

const CSI_m_DEFAULT_FG_COLOR: u32 = 39;

const CSI_m_BG_COLOR_BEG: u32 = 40;

const CSI_m_BG_COLOR: u32 = 48;

const CSI_m_DEFAULT_BG_COLOR: u32 = 49;

const CSI_m_UNDERLINE_COLOR: u32 = 58;

const CSI_m_BRIGHT_FG_COLOR_OFF: u32 = 60;

const CSI_m_BRIGHT_BG_COLOR_OFF: u32 = 60;

const CSI_DEC_hl_CURSOR_KEYS: u32 = 1;

const CSI_DEC_hl_132_COLUMNS: u32 = 3;

const CSI_DEC_hl_REVERSE_VIDEO: u32 = 5;

const CSI_DEC_hl_ORIGIN_MODE: u32 = 6;

const CSI_DEC_hl_AUTOWRAP: u32 = 7;

const CSI_DEC_hl_AUTOREPEAT: u32 = 8;

const CSI_DEC_hl_MOUSE_X10: u32 = 9;

const CSI_DEC_hl_SHOW_CURSOR: u32 = 25;

const CSI_DEC_hl_MOUSE_VT200: u32 = 1000;

const CSI_DEC_hl_ALT_SCREEN: u32 = 1049;

const CSI_DEC_hl_BRACKETED_PASTE: u32 = 2004;

const CSI_hl_DISPLAY_CTRL: u32 = 3;

const CSI_hl_INSERT: u32 = 4;

const CSI_hl_AUTO_NL: u32 = 20;

const CSI_RSB_COLOR_FOR_UNDERLINE: u32 = 1;

const CSI_RSB_COLOR_FOR_HALF_BRIGHT: u32 = 2;

const CSI_RSB_MAKE_CUR_COLOR_DEFAULT: u32 = 8;

const CSI_RSB_BLANKING_INTERVAL: u32 = 9;

const CSI_RSB_BELL_FREQUENCY: u32 = 10;

const CSI_RSB_BELL_DURATION: u32 = 11;

const CSI_RSB_BRING_CONSOLE_TO_FRONT: u32 = 12;

const CSI_RSB_UNBLANK: u32 = 13;

const CSI_RSB_VESA_OFF_INTERVAL: u32 = 14;

const CSI_RSB_BRING_PREV_CONSOLE_TO_FRONT: u32 = 15;

const CSI_RSB_CURSOR_BLINK_INTERVAL: u32 = 16;

const ESnormal: u32 = 0;

const ESesc: u32 = 1;

const ESsquare: u32 = 2;

const ESgetpars: u32 = 3;

const ESgetsubpars: u32 = 4;

const ESfunckey: u32 = 5;

const EShash: u32 = 6;

const ESsetG0: u32 = 7;

const ESsetG1: u32 = 8;

const ESpercent: u32 = 9;

const EScsiignore: u32 = 10;

const ESnonstd: u32 = 11;

const ESpalette: u32 = 12;

const ESosc: u32 = 13;

const ESANSI_first: u32 = 13;

const ESapc: u32 = 14;

const ESpm: u32 = 15;

const ESdcs: u32 = 16;

const ESANSI_last: u32 = 16;

const ASCII_NULL: u32 = 0;

const ASCII_BELL: u32 = 7;

const ASCII_BACKSPACE: u32 = 8;

const ASCII_IGNORE_FIRST: u32 = 8;

const ASCII_LINEFEED: u32 = 10;

const ASCII_FORMFEED: u32 = 12;

const ASCII_CAR_RET: u32 = 13;

const ASCII_IGNORE_LAST: u32 = 13;

const ASCII_SHIFTOUT: u32 = 14;

const ASCII_SHIFTIN: u32 = 15;

const ASCII_CANCEL: u32 = 24;

const ASCII_SUBSTITUTE: u32 = 26;

const ASCII_ESCAPE: u32 = 27;

const ASCII_CSI_IGNORE_FIRST: u32 = 32;

const ASCII_CSI_IGNORE_LAST: u32 = 63;

const ASCII_DEL: u32 = 127;

const ASCII_EXT_CSI: u32 = 155;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits281U0 {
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
    pub struct __SlateBits68U0 {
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
    pub struct __SlateBits68U1 {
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
    pub struct __SlateBits284U0 {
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
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits683U0 {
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
    pub struct __SlateBits680U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits683U1 {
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
    pub struct __SlateBits683U2 {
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
    pub struct __SlateBits683U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits730U0 {
        #[bits(1)]
        pub console: u8,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits68U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits119U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits125U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits565U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits633U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits576U0 {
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
    pub struct __SlateBits124U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits411U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits768U0 {
        #[bits(1)]
        pub charset: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits755U0 {
        #[bits(1)]
        pub vc_disp_ctrl: u32,
        #[bits(1)]
        pub vc_toggle_meta: u32,
        #[bits(1)]
        pub vc_decscnm: u32,
        #[bits(1)]
        pub vc_decom: u32,
        #[bits(1)]
        pub vc_decawm: u32,
        #[bits(1)]
        pub vc_deccm: u32,
        #[bits(1)]
        pub vc_decim: u32,
        #[bits(3)]
        pub vc_priv: u32,
        #[bits(1)]
        pub vc_need_wrap: u32,
        #[bits(1)]
        pub vc_can_do_color: u32,
        #[bits(2)]
        pub vc_report_mouse: u32,
        #[bits(1)]
        pub vc_bracketed_paste: u32,
        #[bits(1)]
        pub vc_utf: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits762U0 {
        #[bits(1)]
        pub allow_unsafe_takeover: u32,
        #[bits(1)]
        pub backlog: u32,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
}

impl __slate_bits::__SlateBits119U0 {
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

impl __slate_bits::__SlateBits124U0 {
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
struct ktermios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 19],
    c_ispeed: u32,
    c_ospeed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

impl winsize {
    const ZERO: Self = Self {
        ws_row: 0u16,
        ws_col: 0u16,
        ws_xpixel: 0u16,
        ws_ypixel: 0u16,
    };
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
    __slate_bits_0: __slate_bits::__SlateBits683U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits683U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits683U2,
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
    __slate_bits_3: __slate_bits::__SlateBits683U3,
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

impl class {
    const ZERO: Self = Self {
        name: core::ptr::null(),
        class_groups: core::ptr::null(),
        dev_groups: core::ptr::null(),
        dev_uevent: None,
        devnode: None,
        class_release: None,
        dev_release: None,
        shutdown_pre: None,
        ns_type: core::ptr::null(),
        namespace: None,
        get_ownership: None,
        pm: core::ptr::null(),
    };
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
struct device_attribute {
    attr: attribute,
    __slate_anon_1: __SlateRecord_device_h_108,
    __slate_anon_2: __SlateRecord_device_h_114,
}

// DEVICE_ATTR - Define a device attribute.
// @_name: Attribute name.
// @_mode: File mode.
// @_show: Show handler. Optional, but mandatory if attribute is readable.
// @_store: Store handler. Optional, but mandatory if attribute is writable.
//
// Convenience macro for defining a struct device_attribute.
//
// For example, ``DEVICE_ATTR(foo, 0644, foo_show, foo_store);`` expands to:
//
// .. code-block:: c
//
// 	struct device_attribute dev_attr_foo = {
// 		.attr	= { .name = "foo", .mode = 0644 },
// 		.show	= foo_show,
// 		.store	= foo_store,
// 	};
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
    __slate_bits_0: __slate_bits::__SlateBits680U0,
}

fn dev_get_drvdata(dev: *const device) -> *mut () {
    unsafe { (*dev).driver_data }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdev {
    kobj: kobject,
    owner: *mut module,
    ops: *const file_operations,
    list: list_head,
    dev: u32,
    count: u32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_operations {
    lookup: Option<unsafe extern "C" fn(*mut tty_driver, *mut file, i32) -> *mut tty_struct>,
    install: Option<unsafe extern "C" fn(*mut tty_driver, *mut tty_struct) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut tty_driver, *mut tty_struct)>,
    open: Option<unsafe extern "C" fn(*mut tty_struct, *mut file) -> i32>,
    close: Option<unsafe extern "C" fn(*mut tty_struct, *mut file)>,
    shutdown: Option<unsafe extern "C" fn(*mut tty_struct)>,
    cleanup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    write: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, u64) -> i64>,
    put_char: Option<unsafe extern "C" fn(*mut tty_struct, u8) -> i32>,
    flush_chars: Option<unsafe extern "C" fn(*mut tty_struct)>,
    write_room: Option<unsafe extern "C" fn(*mut tty_struct) -> u32>,
    chars_in_buffer: Option<unsafe extern "C" fn(*mut tty_struct) -> u32>,
    ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i64>,
    set_termios: Option<unsafe extern "C" fn(*mut tty_struct, *const ktermios)>,
    throttle: Option<unsafe extern "C" fn(*mut tty_struct)>,
    unthrottle: Option<unsafe extern "C" fn(*mut tty_struct)>,
    stop: Option<unsafe extern "C" fn(*mut tty_struct)>,
    start: Option<unsafe extern "C" fn(*mut tty_struct)>,
    hangup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    break_ctl: Option<unsafe extern "C" fn(*mut tty_struct, i32) -> i32>,
    flush_buffer: Option<unsafe extern "C" fn(*mut tty_struct)>,
    ldisc_ok: Option<unsafe extern "C" fn(*mut tty_struct, i32) -> i32>,
    set_ldisc: Option<unsafe extern "C" fn(*mut tty_struct)>,
    wait_until_sent: Option<unsafe extern "C" fn(*mut tty_struct, i32)>,
    send_xchar: Option<unsafe extern "C" fn(*mut tty_struct, u8)>,
    tiocmget: Option<unsafe extern "C" fn(*mut tty_struct) -> i32>,
    tiocmset: Option<unsafe extern "C" fn(*mut tty_struct, u32, u32) -> i32>,
    resize: Option<unsafe extern "C" fn(*mut tty_struct, *mut winsize) -> i32>,
    get_icount: Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_icounter_struct) -> i32>,
    get_serial: Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_struct) -> i32>,
    set_serial: Option<unsafe extern "C" fn(*mut tty_struct, *mut serial_struct) -> i32>,
    show_fdinfo: Option<unsafe extern "C" fn(*mut tty_struct, *mut seq_file)>,
    proc_show: Option<unsafe extern "C" fn(*mut seq_file, *mut ()) -> i32>,
}

impl tty_operations {
    const ZERO: Self = Self {
        lookup: None,
        install: None,
        remove: None,
        open: None,
        close: None,
        shutdown: None,
        cleanup: None,
        write: None,
        put_char: None,
        flush_chars: None,
        write_room: None,
        chars_in_buffer: None,
        ioctl: None,
        compat_ioctl: None,
        set_termios: None,
        throttle: None,
        unthrottle: None,
        stop: None,
        start: None,
        hangup: None,
        break_ctl: None,
        flush_buffer: None,
        ldisc_ok: None,
        set_ldisc: None,
        wait_until_sent: None,
        send_xchar: None,
        tiocmget: None,
        tiocmset: None,
        resize: None,
        get_icount: None,
        get_serial: None,
        set_serial: None,
        show_fdinfo: None,
        proc_show: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_driver {
    kref: kref,
    cdevs: *mut *mut cdev,
    owner: *mut module,
    driver_name: *const u8,
    name: *const u8,
    name_base: i32,
    major: i32,
    minor_start: i32,
    num: u32,
    r#type: u32,
    subtype: u32,
    init_termios: ktermios,
    flags: u64,
    proc_entry: *mut proc_dir_entry,
    other: *mut tty_driver,
    flip_wq: *mut workqueue_struct,
    ttys: *mut *mut tty_struct,
    ports: *mut *mut tty_port,
    termios: *mut *mut ktermios,
    driver_state: *mut (),
    ops: *const tty_operations,
    tty_drivers: list_head,
}

fn tty_set_operations(driver: *mut tty_driver, op: *const tty_operations) {
    unsafe {
        (*driver).ops = op;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ld_semaphore {
    count: __SlateRecord_types_h_195,
    wait_lock: raw_spinlock,
    wait_readers: u32,
    read_wait: list_head,
    write_wait: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_ldisc_ops {
    name: *mut u8,
    num: i32,
    open: Option<unsafe extern "C" fn(*mut tty_struct) -> i32>,
    close: Option<unsafe extern "C" fn(*mut tty_struct)>,
    flush_buffer: Option<unsafe extern "C" fn(*mut tty_struct)>,
    read: Option<unsafe extern "C" fn(*mut tty_struct, *mut file, *mut u8, u64, *mut *mut (), u64) -> i64>,
    write: Option<unsafe extern "C" fn(*mut tty_struct, *mut file, *const u8, u64) -> i64>,
    ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>,
    set_termios: Option<unsafe extern "C" fn(*mut tty_struct, *const ktermios)>,
    poll: Option<unsafe extern "C" fn(*mut tty_struct, *mut file, *mut poll_table_struct) -> u32>,
    hangup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    receive_buf: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, *const u8, u64)>,
    write_wakeup: Option<unsafe extern "C" fn(*mut tty_struct)>,
    dcd_change: Option<unsafe extern "C" fn(*mut tty_struct, bool)>,
    receive_buf2: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, *const u8, u64) -> u64>,
    lookahead_buf: Option<unsafe extern "C" fn(*mut tty_struct, *const u8, *const u8, u64)>,
    owner: *mut module,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_ldisc {
    ops: *const tty_ldisc_ops,
    tty: *mut tty_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __kfifo {
    r#in: u32,
    out: u32,
    mask: u32,
    esize: u32,
    data: *mut (),
}

// DECLARE_KFIFO_PTR - macro to declare a fifo pointer object
// @fifo: name of the declared fifo
// @type: type of the fifo elements
#[repr(C)]
#[derive(Clone, Copy)]
struct tty_buffer {
    __slate_anon_0: __SlateRecord_tty_buffer_h_11,
    used: u32,
    size: u32,
    commit: u32,
    lookahead: u32,
    read: u32,
    flags: bool,
    __slate_pad_7: [u8; 3],
    data: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_bufhead {
    head: *mut tty_buffer,
    flip_wq: *mut workqueue_struct,
    work: work_struct,
    lock: mutex,
    priority: __SlateRecord_types_h_188,
    sentinel: tty_buffer,
    free: llist_head,
    mem_used: __SlateRecord_types_h_188,
    mem_limit: i32,
    tail: *mut tty_buffer,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port_operations {
    carrier_raised: Option<unsafe extern "C" fn(*mut tty_port) -> bool>,
    dtr_rts: Option<unsafe extern "C" fn(*mut tty_port, bool)>,
    shutdown: Option<unsafe extern "C" fn(*mut tty_port)>,
    activate: Option<unsafe extern "C" fn(*mut tty_port, *mut tty_struct) -> i32>,
    destruct: Option<unsafe extern "C" fn(*mut tty_port)>,
}

impl tty_port_operations {
    const ZERO: Self = Self {
        carrier_raised: None,
        dtr_rts: None,
        shutdown: None,
        activate: None,
        destruct: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port_client_operations {
    receive_buf: Option<unsafe extern "C" fn(*mut tty_port, *const u8, *const u8, u64) -> u64>,
    lookahead_buf: Option<unsafe extern "C" fn(*mut tty_port, *const u8, *const u8, u64)>,
    write_wakeup: Option<unsafe extern "C" fn(*mut tty_port)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_port {
    buf: tty_bufhead,
    tty: *mut tty_struct,
    itty: *mut tty_struct,
    ops: *const tty_port_operations,
    client_ops: *const tty_port_client_operations,
    lock: spinlock,
    blocked_open: i32,
    count: i32,
    open_wait: wait_queue_head,
    delta_msr_wait: wait_queue_head,
    flags: u64,
    iflags: u64,
    __slate_bits_0: __slate_bits::__SlateBits730U0,
    mutex: mutex,
    buf_mutex: mutex,
    xmit_buf: *mut u8,
    xmit_fifo: __SlateRecord_tty_port_h_118,
    close_delay: u32,
    closing_wait: u32,
    drain_delay: i32,
    kref: kref,
    client_data: *mut (),
}

// tty_port::iflags bits -- use atomic bit ops
// device is initialized
// device is suspended
// device is open
// uart drivers: use the uart_port::status field and the UPSTAT_* defines
// for s/w-based flow control steering and carrier detection status
// h/w flow control enabled
// carrier detect enabled
// device exclusively opened by
// kernel
fn tty_port_get(port: *mut tty_port) -> *mut tty_port {
    if !::slate_support::opaque_is_null(port)
        && kref_get_unless_zero(unsafe { core::ptr::addr_of_mut!((*port).kref) }) != 0 {
        return port;
    }
    core::ptr::null_mut::<tty_port>()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_struct {
    kref: kref,
    index: i32,
    dev: *mut device,
    driver: *mut tty_driver,
    port: *mut tty_port,
    ops: *const tty_operations,
    ldisc: *mut tty_ldisc,
    ldisc_sem: ld_semaphore,
    atomic_write_lock: mutex,
    legacy_mutex: mutex,
    throttle_mutex: mutex,
    termios_rwsem: rw_semaphore,
    winsize_mutex: mutex,
    termios: ktermios,
    termios_locked: ktermios,
    name: [u8; 64],
    flags: u64,
    count: i32,
    receive_room: u32,
    winsize: winsize,
    flow: __SlateRecord_tty_h_212,
    ctrl: __SlateRecord_tty_h_218,
    hw_stopped: bool,
    closing: bool,
    flow_change: i32,
    link: *mut tty_struct,
    fasync: *mut fasync_struct,
    write_wait: wait_queue_head,
    read_wait: wait_queue_head,
    break_wait: wait_queue_head,
    hangup_work: work_struct,
    disc_data: *mut (),
    driver_data: *mut (),
    files_lock: spinlock,
    write_cnt: i32,
    write_buf: *mut u8,
    tty_files: list_head,
    SAK_work: work_struct,
}

fn tty_insert_flip_string_fixed_flag(
    port: *mut tty_port,
    chars: *const u8,
    mut flag: u8,
    size: u64,
) -> u64 {
    unsafe {
        __tty_insert_flip_string_flags(
            port,
            chars,
            core::ptr::addr_of_mut!(flag) as *const u8,
            false,
            size,
        )
    }
}

fn tty_insert_flip_string(port: *mut tty_port, chars: *const u8, size: u64) -> u64 {
    tty_insert_flip_string_fixed_flag(port, chars, TTY_NORMAL as u8, size)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct console_font_op {
    op: u32,
    flags: u32,
    width: u32,
    height: u32,
    charcount: u32,
    data: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct console_font {
    width: u32,
    height: u32,
    charcount: u32,
    data: *mut u8,
}

impl console_font {
    const ZERO: Self = Self {
        width: 0u32,
        height: 0u32,
        charcount: 0u32,
        data: core::ptr::null_mut(),
    };
}

// Set font
// Get font
// Set font to default, data points to name / NULL
// Obsolete, do not use
// reset direct map and flush TLB on unmap, can't be freed in atomic context
#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {
    __slate_anon_0: __SlateRecord_vmalloc_h_53,
    addr: *mut (),
    size: u64,
    flags: u64,
    pages: *mut *mut page,
    page_order: u32,
    nr_pages: u64,
    phys_addr: u64,
    caller: *const (),
    requested_size: u64,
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
struct dev_pagemap_ops {
    folio_free: Option<unsafe extern "C" fn(*mut folio)>,
    migrate_to_ram: Option<unsafe extern "C" fn(*mut vm_fault) -> u32>,
    memory_failure: Option<unsafe extern "C" fn(*mut dev_pagemap, u64, u64, i32) -> i32>,
    folio_split: Option<unsafe extern "C" fn(*mut folio, *mut folio)>,
}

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
struct consw {
    owner: *mut module,
    con_startup: Option<unsafe extern "C" fn() -> *const u8>,
    con_init: Option<unsafe extern "C" fn(*mut vc_data, bool)>,
    con_deinit: Option<unsafe extern "C" fn(*mut vc_data)>,
    con_clear: Option<unsafe extern "C" fn(*mut vc_data, u32, u32, u32)>,
    con_putc: Option<unsafe extern "C" fn(*mut vc_data, u16, u32, u32)>,
    con_putcs: Option<unsafe extern "C" fn(*mut vc_data, *const u16, u32, u32, u32)>,
    con_cursor: Option<unsafe extern "C" fn(*mut vc_data, bool)>,
    con_scroll: Option<unsafe extern "C" fn(*mut vc_data, u32, u32, u32, u32) -> bool>,
    con_switch: Option<unsafe extern "C" fn(*mut vc_data) -> bool>,
    con_blank: Option<unsafe extern "C" fn(*mut vc_data, u32, bool) -> bool>,
    con_font_set: Option<unsafe extern "C" fn(*mut vc_data, *const console_font, u32, u32) -> i32>,
    con_font_get: Option<unsafe extern "C" fn(*mut vc_data, *mut console_font, u32) -> i32>,
    con_font_default: Option<unsafe extern "C" fn(*mut vc_data, *mut console_font, *const u8) -> i32>,
    con_resize: Option<unsafe extern "C" fn(*mut vc_data, u32, u32, bool) -> i32>,
    con_set_palette: Option<unsafe extern "C" fn(*mut vc_data, *const u8)>,
    con_scrolldelta: Option<unsafe extern "C" fn(*mut vc_data, i32)>,
    con_set_origin: Option<unsafe extern "C" fn(*mut vc_data) -> bool>,
    con_save_screen: Option<unsafe extern "C" fn(*mut vc_data)>,
    con_build_attr: Option<unsafe extern "C" fn(*mut vc_data, u8, u32, bool, bool, bool, bool) -> u8>,
    con_invert_region: Option<unsafe extern "C" fn(*mut vc_data, *mut u16, i32)>,
}

#[unsafe(no_mangle)]
static mut conswitchp: *const consw = unsafe { core::mem::zeroed() };

#[repr(C)]
#[derive(Clone, Copy)]
struct nbcon_context {
    console: *mut console,
    spinwait_max_us: u32,
    prio: u32,
    __slate_bits_0: __slate_bits::__SlateBits762U0,
    pbufs: *mut printk_buffers,
    seq: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct nbcon_write_context {
    ctxt: nbcon_context,
    outbuf: *mut u8,
    len: u32,
    unsafe_takeover: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct console {
    name: [u8; 16],
    write: Option<unsafe extern "C" fn(*mut console, *const u8, u32)>,
    read: Option<unsafe extern "C" fn(*mut console, *mut u8, u32) -> i32>,
    device: Option<unsafe extern "C" fn(*mut console, *mut i32) -> *mut tty_driver>,
    unblank: Option<unsafe extern "C" fn()>,
    setup: Option<unsafe extern "C" fn(*mut console, *mut u8) -> i32>,
    exit: Option<unsafe extern "C" fn(*mut console) -> i32>,
    r#match: Option<unsafe extern "C" fn(*mut console, *mut u8, i32, *mut u8) -> i32>,
    flags: i16,
    index: i16,
    cflag: i32,
    ispeed: u32,
    ospeed: u32,
    seq: u64,
    dropped: u64,
    data: *mut (),
    node: hlist_node,
    write_atomic: Option<unsafe extern "C" fn(*mut console, *mut nbcon_write_context)>,
    write_thread: Option<unsafe extern "C" fn(*mut console, *mut nbcon_write_context)>,
    device_lock: Option<unsafe extern "C" fn(*mut console, *mut u64)>,
    device_unlock: Option<unsafe extern "C" fn(*mut console, u64)>,
    nbcon_state: __SlateRecord_types_h_188,
    nbcon_seq: __SlateRecord_types_h_195,
    nbcon_device_ctxt: nbcon_context,
    nbcon_prev_seq: __SlateRecord_types_h_195,
    pbufs: *mut printk_buffers,
    kthread: *mut task_struct,
    rcuwait: rcuwait,
    irq_work: irq_work,
}

// Some debug stub to catch some of the obvious races in the VT code
static class_console_lock_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_console_h_734 {
    lock: *mut (),
}

#[inline(always)]
fn class_console_lock_destructor(_T: *mut __SlateRecord_console_h_734) {
    unsafe { console_unlock() };
}

#[inline(always)]
fn class_console_lock_lock_ptr(_T: &__SlateRecord_console_h_734) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut ()) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_console_lock_constructor() -> __SlateRecord_console_h_734 {
    let mut _t: __SlateRecord_console_h_734 = __SlateRecord_console_h_734 {
        lock: 1i32 as *mut (),
    };
    let _T: *mut __SlateRecord_console_h_734 = core::ptr::addr_of_mut!(_t);
    unsafe { console_lock() };
    return _t;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vt_mode {
    mode: u8,
    waitv: u8,
    relsig: i16,
    acqsig: i16,
    frsig: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vc_state {
    x: u32,
    y: u32,
    color: u8,
    Gx_charset: [u8; 2],
    __slate_bits_0: __slate_bits::__SlateBits768U0,
    intensity: u32,
    italic: bool,
    underline: bool,
    blink: bool,
    reverse: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vc_font {
    width: u32,
    height: u32,
    charcount: u32,
    data: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vc_data {
    port: tty_port,
    state: vc_state,
    saved_state: vc_state,
    vc_num: u16,
    vc_cols: u32,
    vc_rows: u32,
    vc_size_row: u32,
    vc_scan_lines: u32,
    vc_cell_height: u32,
    vc_origin: u64,
    vc_scr_end: u64,
    vc_visible_origin: u64,
    vc_top: u32,
    vc_bottom: u32,
    vc_sw: *const consw,
    vc_screenbuf: *mut u16,
    vc_screenbuf_size: u32,
    vc_mode: u8,
    vc_attr: u8,
    vc_def_color: u8,
    vc_ulcolor: u8,
    vc_itcolor: u8,
    vc_halfcolor: u8,
    vc_cursor_type: u32,
    vc_complement_mask: u16,
    vc_s_complement_mask: u16,
    vc_pos: u64,
    vc_hi_font_mask: u16,
    vc_font: vc_font,
    vc_video_erase_char: u16,
    vc_state: u32,
    vc_npar: u32,
    vc_par: [u32; 16],
    vt_mode: vt_mode,
    vt_pid: *mut pid,
    vt_newvt: i32,
    paste_wait: wait_queue_head,
    __slate_bits_0: __slate_bits::__SlateBits755U0,
    vc_utf_count: u8,
    vc_utf_char: i32,
    vc_tab_stop: [u64; 4],
    vc_palette: [u8; 48],
    vc_translate: *mut u16,
    vc_bell_pitch: u32,
    vc_bell_duration: u32,
    vc_cur_blink_ms: u16,
    vc_display_fg: *mut *mut vc_data,
    uni_pagedict: *mut uni_pagedict,
    uni_pagedict_loc: *mut *mut uni_pagedict,
    vc_uni_lines: *mut *mut u32,
    vc_saved_screen: *mut u16,
    vc_saved_uni_lines: *mut *mut u32,
    vc_saved_cols: u32,
    vc_saved_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vc {
    d: *mut vc_data,
    SAK_work: work_struct,
}

#[unsafe(no_mangle)]
static mut vc_cons: __SlateAlign16<[vc; 63]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

#[unsafe(no_mangle)]
static mut fg_console: i32 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut last_console: i32 = unsafe { core::mem::zeroed() };

#[repr(C)]
#[derive(Clone, Copy)]
struct vt_notifier_param {
    vc: *mut vc_data,
    c: u32,
}

impl vt_notifier_param {
    const ZERO: Self = Self {
        vc: core::ptr::null_mut(),
        c: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tiocl_selection {
    xs: u16,
    ys: u16,
    xe: u16,
    ye: u16,
    sel_mode: u16,
}

// paste previous selection
// unblank screen
// these two don't return a value: they write it back in the type
// write shift state
// write whether mouse event are reported
// set vesa blanking mode
// restrict kernel messages to a vt
// get foreground vt
// scroll console
// keep screen blank even if a key is pressed
// return which vt was blanked
// get the vt the kernel messages are restricted to
// get whether paste may be bracketed
fn scr_memsetw(s: *mut u16, c: u16, count: u32) {
    memset16(s, c, (count / 2) as u64);
}

fn scr_memcpyw(d: *mut u16, s: *const u16, count: u32) {
    unsafe { memcpy(d as *mut (), s as *const (), count as u64) };
}

fn scr_memmovew(d: *mut u16, s: *const u16, count: u32) {
    unsafe { memmove(d as *mut (), s as *const (), count as u64) };
}

#[unsafe(no_mangle)]
static mut console_blanked: i32 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
extern "C" fn getconsxy(vc: *const vc_data, xy: *mut u8) {
    // clamp values if they don't fit
    let mut __v0: u32;
    let __UNIQUE_ID_x__672: u32 = unsafe { (*vc).state.x };
    let __UNIQUE_ID_y__673: u32 = 0xff;
    if __types_ok!(__UNIQUE_ID_x__672, __UNIQUE_ID_y__673) == 0 {
        unsafe { __compiletime_assert_674() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__672 < __UNIQUE_ID_y__673 {
        __UNIQUE_ID_x__672
    } else {
        __UNIQUE_ID_y__673
    };
    unsafe {
        *xy.wrapping_offset(0 as isize) = __v0 as u8;
    }
    let mut __v1: u32;
    let __UNIQUE_ID_x__675: u32 = unsafe { (*vc).state.y };
    let __UNIQUE_ID_y__676: u32 = 0xff;
    if __types_ok!(__UNIQUE_ID_x__675, __UNIQUE_ID_y__676) == 0 {
        unsafe { __compiletime_assert_677() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__675 < __UNIQUE_ID_y__676 {
        __UNIQUE_ID_x__675
    } else {
        __UNIQUE_ID_y__676
    };
    unsafe {
        *xy.wrapping_offset(1 as isize) = __v1 as u8;
    }
}

#[unsafe(no_mangle)]
static mut do_poke_blanked_console: i32 = unsafe { core::mem::zeroed() };

fn font_glyph_pitch(width: u32) -> u32 {
    width.wrapping_add(8).wrapping_sub(1) / 8
}

fn font_glyph_size(width: u32, vpitch: u32) -> u32 {
    font_glyph_pitch(width).wrapping_mul(vpitch)
}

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

// Hopefully this will be a rather complete VT102 implementation.
//
// Beeping thanks to John T Kohl.
//
// Virtual Consoles, Screen Blanking, Screen Dumping, Color, Graphics
//   Chars, and VT100 enhancements by Peter MacDonald.
//
// Copy and paste function by Andrew Haylett,
//   some enhancements by Alessandro Rubini.
//
// Code to check for different video-cards mostly by Galen Hunt,
// <g-hunt@ee.utah.edu>
//
// Rudimentary ISO 10646/Unicode/UTF-8 character set support by
// Markus Kuhn, <mskuhn@immd4.informatik.uni-erlangen.de>.
//
// Dynamic allocation of consoles, aeb@cwi.nl, May 1994
// Resizing of consoles, aeb, 940926
//
// Code for xterm like mouse click reporting by Peter Orbaek 20-Jul-94
// <poe@daimi.aau.dk>
//
// User-defined bell sound, new setterm control sequences and printk
// redirection by Martin Mares <mj@k332.feld.cvut.cz> 19-Nov-95
//
// APM screenblank bug fixed Takashi Manabe <manabe@roy.dsl.tutics.tut.jp>
//
// Merge with the abstract console driver by Geert Uytterhoeven
// <geert@linux-m68k.org>, Jan 1997.
//
//   Original m68k console driver modifications by
//
//     - Arno Griffioen <arno@usn.nl>
//     - David Carter <carter@cs.bris.ac.uk>
//
//   The abstract console driver provides a generic interface for a text
//   console. It supports VGA text mode, frame buffer based graphical consoles
//   and special graphics processors that are only accessible through some
//   registers (e.g. a TMS340x0 GSP).
//
//   The interface to the hardware is specified using a special structure
//   (struct consw) which contains function pointers to console operations
//   (see <linux/console.h> for more information).
//
// Support for changeable cursor shape
// by Pavel Machek <pavel@atrey.karlin.mff.cuni.cz>, August 1997
//
// Ported to i386 and con_scrolldelta fixed
// by Emmanuel Marty <core@ggi-project.org>, April 1998
//
// Resurrected character buffers in videoram plus lots of other trickery
// by Martin Mares <mj@atrey.karlin.mff.cuni.cz>, July 1998
//
// Removed old-style timers, introduced console_timer, made timer
// deletion SMP-safe.  17Jun00, Andrew Morton
//
// Removed console_lock, enabled interrupts across all console operations
// 13 March 2001, Andrew Morton
//
// Fixed UTF-8 mode so alternate charset modes always work according
// to control sequences interpreted in do_con_trol function
// preserving backward VT100 semigraphics compatibility,
// malformed UTF sequences represented as sequences of replacement glyphs,
// original codes or '?' as a last resort if replacement glyph is undefined
// by Adam Tla/lka <atlka@pg.gda.pl>, Aug 2006
#[repr(C)]
#[derive(Clone, Copy)]
struct con_driver {
    con: *const consw,
    desc: *const u8,
    dev: *mut device,
    node: i32,
    first: i32,
    last: i32,
    flag: i32,
}

static mut registered_con_driver: __SlateAlign16<[con_driver; 16]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_vc_cons_505: *mut () = unsafe {
    core::ptr::addr_of_mut!(vc_cons.0) as *mut ()
};

static mut con_driver_map: __SlateAlign16<[*const consw; 63]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

#[unsafe(no_mangle)]
static mut default_utf8: i32 = 1;

fn __check_default_utf8() -> *mut i32 {
    core::ptr::addr_of_mut!(default_utf8)
}

static __param_str_default_utf8: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    *b"vt.default_utf8\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_default_utf8: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_default_utf8.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_161>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_161_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_161_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_161_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_161_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_161_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(default_utf8) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_506: [u8; 29] = *b"vt.parmtype=default_utf8:int\0";

#[unsafe(no_mangle)]
static mut global_cursor_default: i32 = -1;

fn __check_global_cursor_default() -> *mut i32 {
    core::ptr::addr_of_mut!(global_cursor_default)
}

static __param_str_global_cursor_default: __SlateAlign16<[u8; 25]> = __SlateAlign16(
    *b"vt.global_cursor_default\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_global_cursor_default: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_global_cursor_default.0)
            as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_163>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_163_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_163_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_163_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_163_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_163_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(global_cursor_default) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_507: [u8; 38] = *b"vt.parmtype=global_cursor_default:int\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_global_cursor_default_508: *mut () = core::ptr::addr_of_mut!(global_cursor_default)
    as *mut ();

static mut cur_default: i32 = 2;

fn __check_cur_default() -> *mut i32 {
    core::ptr::addr_of_mut!(cur_default)
}

static __param_str_cur_default: [u8; 15] = *b"vt.cur_default\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_cur_default: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_cur_default) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_167>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_167_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_167_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_167_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_167_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_167_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(cur_default) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_509: [u8; 28] = *b"vt.parmtype=cur_default:int\0";

/// ignore_poke: don't unblank the screen when things are typed.  This is
/// mainly for the privacy of braille terminal users.
static mut ignore_poke: i32 = unsafe { core::mem::zeroed() };

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_console_blanked_510: *mut () = core::ptr::addr_of_mut!(console_blanked)
    as *mut ();

static mut vesa_blank_mode: u32 = unsafe { core::mem::zeroed() };

static mut vesa_off_interval: i32 = unsafe { core::mem::zeroed() };

static mut blankinterval: i32 = unsafe { core::mem::zeroed() };

fn __check_consoleblank() -> *mut i32 {
    core::ptr::addr_of_mut!(blankinterval)
}

static __param_str_consoleblank: [u8; 13] = *b"consoleblank\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_consoleblank: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_consoleblank) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_182>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_182_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_182_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_182_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_182_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_182_6>() as i32)
            .wrapping_add(0o444i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(blankinterval) as *mut (),
        };
        __t0
    },
);

static mut console_work: work_struct = work_struct {
    data: __SlateRecord_types_h_195 {
        counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1u64)
            << (WORK_OFFQ_POOL_SHIFT as i32) | (WORK_STRUCT_STATIC as u64)) as i64,
    },
    entry: unsafe {
        list_head {
            next: core::ptr::addr_of_mut!(console_work.entry),
            prev: core::ptr::addr_of_mut!(console_work.entry),
        }
    },
    func: Some(console_callback),
};

static mut con_driver_unregister_work: work_struct = work_struct {
    data: __SlateRecord_types_h_195 {
        counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1u64)
            << (WORK_OFFQ_POOL_SHIFT as i32) | (WORK_STRUCT_STATIC as u64)) as i64,
    },
    entry: unsafe {
        list_head {
            next: core::ptr::addr_of_mut!(con_driver_unregister_work.entry),
            prev: core::ptr::addr_of_mut!(con_driver_unregister_work.entry),
        }
    },
    func: Some(con_driver_unregister_callback),
};

/// fg_console is the current virtual console,
/// last_console is the last used one,
/// want_console is the console we want to switch to,
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_fg_console_511: *mut () = core::ptr::addr_of_mut!(fg_console)
    as *mut ();

#[unsafe(no_mangle)]
static mut want_console: i32 = -1;

/// For each existing display, we have a pointer to console currently visible
/// on that display, allowing consoles other than fg_console to be refreshed
/// appropriately. Unless the low-level driver supplies its own display_fg
/// variable, we use this one for the "master display".
static mut master_display_fg: *mut vc_data = unsafe { core::mem::zeroed() };

// Unfortunately, we need to delay tty echo when we're currently writing to the
// console since the code is (and always was) not re-entrant, so we schedule
// all flip requests to process context with schedule-task() and run it from
// console_callback().
/// For the same reason, we defer scrollback to the console callback.
static mut scrollback_delta: i32 = unsafe { core::mem::zeroed() };

/// Hook so that the power management routines can (un)blank
/// the console on our behalf.
#[unsafe(no_mangle)]
static mut console_blank_hook: Option<unsafe extern "C" fn(i32) -> i32> = unsafe {
    core::mem::zeroed()
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_console_blank_hook_512: *mut () = core::ptr::addr_of_mut!(console_blank_hook)
    as *mut ();

static mut console_timer: timer_list = {
    let mut __t0: timer_list = unsafe { core::mem::zeroed() };
    __t0.entry = hlist_node {
        next: unsafe {
            (((0x300i32 as *mut ()) as *const u8)
                .wrapping_offset(0xdead000000000000u64 as isize) as *mut ())
                as *mut hlist_node
        },
        ..hlist_node::ZERO
    };
    __t0.function = Some(blank_screen_t);
    __t0.flags = 0u32;
    __t0
};

static mut blank_state: i32 = unsafe { core::mem::zeroed() };

static mut blank_timer_expired: i32 = unsafe { core::mem::zeroed() };

// struct vc_font
/// vc_font_pitch - Calculates the number of bytes between two adjacent scanlines
/// @font: The VC font
///
/// Returns:
/// The number of bytes between two adjacent scanlines in the font data
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.vc_font_pitch")]
extern "C" fn vc_font_pitch(font: *const vc_font) -> u32 {
    font_glyph_pitch(unsafe { (*font).width })
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_vc_font_pitch_513: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const vc_font) -> u32>, *mut ()>(
        Some(vc_font_pitch),
    )
};

/// vc_font_size - Calculates the size of the font data in bytes
/// @font: The VC font
///
/// vc_font_size() calculates the number of bytes of font data in the
/// font specified by @font. The function calculates the size from the
/// font parameters.
///
/// Returns:
/// The size of the font data in bytes.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.vc_font_size")]
extern "C" fn vc_font_size(font: *const vc_font) -> u32 {
    unsafe {
        font_glyph_size((*font).width, (*font).height).wrapping_mul((*font).charcount)
    }
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_vc_cons: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_global_cursor_default: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_console_blanked: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_fg_console: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_console_blank_hook: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_vc_font_pitch: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_vc_font_size: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_register_vt_notifier: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_unregister_vt_notifier: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_update_region: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_redraw_screen: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___vc_resize: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_color_table: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_default_red: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_default_grn: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_default_blu: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section\t\".con_initcall.init\", \"a\"\t\t\n__initcall__kmod_vt__620_3913_con_initcon:\t\t\t\n.long\t{16} - .\t\n.previous\t\t\t\t\t\n\n.section \".export_symbol\",\"a\" ; __export_symbol_con_is_bound: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_con_is_visible: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_con_debug_enter: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_con_debug_leave: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_do_unregister_con_driver: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_do_take_over_console: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_give_up_console: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section\t\".initcall2.init\", \"a\"\t\t\n__initcall__kmod_vt__651_4646_vtconsole_class_init2:\t\t\t\n.long\t{24} - .\t\n.previous\t\t\t\t\t\n\n.section \".export_symbol\",\"a\" ; __export_symbol_do_blank_screen: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_do_unblank_screen: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_screen_glyph: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_screen_glyph_unicode: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_screen_pos: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous",
    sym vc_cons,
    sym global_cursor_default,
    sym console_blanked,
    sym fg_console,
    sym console_blank_hook,
    sym vc_font_pitch,
    sym vc_font_size,
    sym register_vt_notifier,
    sym unregister_vt_notifier,
    sym update_region,
    sym redraw_screen,
    sym __vc_resize,
    sym color_table,
    sym default_red,
    sym default_grn,
    sym default_blu,
    sym con_init,
    sym con_is_bound,
    sym con_is_visible,
    sym con_debug_enter,
    sym con_debug_leave,
    sym do_unregister_con_driver,
    sym do_take_over_console,
    sym give_up_console,
    sym vtconsole_class_init,
    sym do_blank_screen,
    sym do_unblank_screen,
    sym screen_glyph,
    sym screen_glyph_unicode,
    sym screen_pos,
    options(att_syntax),
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_vc_font_size_514: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const vc_font) -> u32>, *mut ()>(
        Some(vc_font_size),
    )
};

/// /sys/class/tty/tty0/
///
/// the attribute 'active' contains the name of the current vc
/// console and it supports poll() to detect vc switches
static mut tty0dev: *mut device = unsafe { core::mem::zeroed() };

/// Notifier list for console events.
static mut vt_notifier_list: atomic_notifier_head = {
    let mut __t0: atomic_notifier_head = unsafe { core::mem::zeroed() };
    __t0.lock = spinlock {
        __slate_anon_0: {
            let mut __t1: __SlateRecord_spinlock_types_h_18 = unsafe {
                core::mem::zeroed()
            };
            __t1.rlock = raw_spinlock {
                raw_lock: qspinlock {
                    __slate_anon_0: {
                        let mut __t2: __SlateRecord_qspinlock_types_h_15 = unsafe {
                            core::mem::zeroed()
                        };
                        __t2.val = __SlateRecord_types_h_188 {
                            counter: 0i32,
                        };
                        __t2
                    },
                },
            };
            __t1
        },
    };
    __t0.head = core::ptr::null_mut::<notifier_block>();
    __t0
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.register_vt_notifier")]
extern "C" fn register_vt_notifier(nb: *mut notifier_block) -> i32 {
    unsafe {
        atomic_notifier_chain_register(core::ptr::addr_of_mut!(vt_notifier_list), nb)
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_register_vt_notifier_515: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut notifier_block) -> i32>, *mut ()>(
        Some(register_vt_notifier),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.unregister_vt_notifier")]
extern "C" fn unregister_vt_notifier(nb: *mut notifier_block) -> i32 {
    unsafe {
        atomic_notifier_chain_unregister(core::ptr::addr_of_mut!(vt_notifier_list), nb)
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_unregister_vt_notifier_516: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut notifier_block) -> i32>, *mut ()>(
        Some(unregister_vt_notifier),
    )
};

fn notify_write(vc: *mut vc_data, unicode: u32) {
    let mut param: vt_notifier_param = {
        let mut __t0: vt_notifier_param = unsafe { core::mem::zeroed() };
        __t0.vc = vc;
        __t0.c = unicode;
        __t0
    };
    unsafe {
        atomic_notifier_call_chain(
            core::ptr::addr_of_mut!(vt_notifier_list),
            VT_WRITE as u64,
            core::ptr::addr_of_mut!(param) as *mut (),
        )
    };
}

fn notify_update(vc: *mut vc_data) {
    let mut param: vt_notifier_param = {
        let mut __t0: vt_notifier_param = unsafe { core::mem::zeroed() };
        __t0.vc = vc;
        __t0
    };
    unsafe {
        atomic_notifier_call_chain(
            core::ptr::addr_of_mut!(vt_notifier_list),
            VT_UPDATE as u64,
            core::ptr::addr_of_mut!(param) as *mut (),
        )
    };
}

// Low-Level Functions
fn con_is_fg(vc: *const vc_data) -> bool {
    unsafe { ((*vc).vc_num as i32) == fg_console }
}

fn con_should_update(vc: *const vc_data) -> bool {
    con_is_visible(vc) && (unsafe { console_blanked }) == 0
}

fn screenpos(vc: *const vc_data, offset: u32, viewed: bool) -> *mut u16 {
    let origin: u64 = unsafe {
        if viewed { (*vc).vc_visible_origin } else { (*vc).vc_origin }
    };
    origin.wrapping_add(offset as u64) as *mut u16
}

fn con_putc(vc: *mut vc_data, mut ca: u16, y: u32, x: u32) {
    if (unsafe { (*(*vc).vc_sw).con_putc }) != None {
        unsafe { (*(*vc).vc_sw).con_putc.unwrap()(vc, ca, y, x) };
    } else {
        unsafe {
            (*(*vc).vc_sw).con_putcs
                .unwrap()(vc, core::ptr::addr_of_mut!(ca) as *const u16, 1u32, y, x)
        };
    }
}

/// Called  from the keyboard irq path..
fn scrolldelta(lines: i32) {
    // FIXME
    //
    // scrolldelta needs some kind of consistency lock, but the BKL was
    // and still is not protecting versus the scheduled back end
    unsafe {
        scrollback_delta = scrollback_delta.wrapping_add(lines);
    }
    schedule_console_callback();
}

#[unsafe(no_mangle)]
extern "C" fn schedule_console_callback() {
    schedule_work(core::ptr::addr_of_mut!(console_work));
}

// Code to manage unicode-based screen buffers
// Our screen buffer is preceded by an array of line pointers so that
// scrolling only implies some pointer shuffling.
fn vc_uniscr_alloc(cols: u32, rows: u32) -> *mut *mut u32 {
    let mut uni_lines: *mut *mut u32 = core::ptr::null_mut();
    let mut p: *mut () = core::ptr::null_mut();
    let mut memsize: u32 = 0;
    let col_size: u32 = (cols as u64).wrapping_mul(core::mem::size_of::<u32>() as u64)
        as u32;
    // allocate everything in one go
    memsize = col_size.wrapping_mul(rows);
    memsize = (memsize as u64)
        .wrapping_add(
            (rows as u64).wrapping_mul(core::mem::size_of::<*mut u32>() as u64),
        ) as u32;
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe { vzalloc_noprof(memsize as u64) };
        alloc_tag_restore!();
    } else {
        _res = unsafe { vzalloc_noprof(memsize as u64) };
    }
    __v1 = _res;
    __v0 = __v1;
    uni_lines = __v0 as *mut *mut u32;
    if ::slate_support::opaque_is_null(uni_lines) {
        return core::ptr::null_mut::<*mut u32>();
    }
    // initial line pointers
    p = uni_lines.wrapping_offset(rows as isize) as *mut ();
    for i in 0..rows {
        unsafe {
            *uni_lines.wrapping_offset(i as isize) = p as *mut u32;
        }
        p = unsafe { (p as *const u8).wrapping_offset(col_size as isize) as *mut () };
    }
    uni_lines
}

fn vc_uniscr_free(uni_lines: *mut *mut u32) {
    unsafe { vfree(uni_lines as *const ()) };
}

fn vc_uniscr_set(vc: *mut vc_data, new_uni_lines: *mut *mut u32) {
    vc_uniscr_free(unsafe { (*vc).vc_uni_lines });
    unsafe {
        (*vc).vc_uni_lines = new_uni_lines;
    }
}

fn vc_uniscr_putc(vc: *mut vc_data, uc: u32) {
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        unsafe {
            *(*(*vc).vc_uni_lines.wrapping_offset((*vc).state.y as isize))
                .wrapping_offset((*vc).state.x as isize) = uc;
        }
    }
}

fn vc_uniscr_insert(vc: *mut vc_data, nr: u32) {
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        let ln: *mut u32 = unsafe {
            *(*vc).vc_uni_lines.wrapping_offset((*vc).state.y as isize)
        };
        let x: u32 = unsafe { (*vc).state.x };
        let cols: u32 = unsafe { (*vc).vc_cols };
        unsafe {
            memmove(
                ln.wrapping_offset(x.wrapping_add(nr) as isize) as *mut (),
                ln.wrapping_offset(x as isize) as *const (),
                (cols.wrapping_sub(x).wrapping_sub(nr) as u64)
                    .wrapping_mul(core::mem::size_of::<u32>() as u64),
            )
        };
        memset32(ln.wrapping_offset(x as isize), b' ' as u32, nr as u64);
    }
}

fn vc_uniscr_delete(vc: *mut vc_data, nr: u32) {
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        let ln: *mut u32 = unsafe {
            *(*vc).vc_uni_lines.wrapping_offset((*vc).state.y as isize)
        };
        let x: u32 = unsafe { (*vc).state.x };
        let cols: u32 = unsafe { (*vc).vc_cols };
        unsafe {
            memmove(
                ln.wrapping_offset(x as isize) as *mut (),
                ln.wrapping_offset(x.wrapping_add(nr) as isize) as *const (),
                (cols.wrapping_sub(x).wrapping_sub(nr) as u64)
                    .wrapping_mul(core::mem::size_of::<u32>() as u64),
            )
        };
        memset32(
            ln.wrapping_offset(cols.wrapping_sub(nr) as isize),
            b' ' as u32,
            nr as u64,
        );
    }
}

fn vc_uniscr_clear_line(vc: *mut vc_data, x: u32, nr: u32) {
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        memset32(
            unsafe {
                (*(*vc).vc_uni_lines.wrapping_offset((*vc).state.y as isize))
                    .wrapping_offset(x as isize)
            },
            b' ' as u32,
            nr as u64,
        );
    }
}

fn vc_uniscr_clear_lines(vc: *mut vc_data, mut y: u32, mut nr: u32) {
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        loop {
            let __v1: u32 = nr;
            nr = __v1.wrapping_sub(1);
            if __v1 == 0 {
                break;
            }
            let __v0: u32 = y;
            y = __v0.wrapping_add(1);
            unsafe {
                memset32(
                    *(*vc).vc_uni_lines.wrapping_offset(__v0 as isize),
                    b' ' as u32,
                    (*vc).vc_cols as u64,
                )
            };
        }
    }
}

/// juggling array rotation algorithm (complexity O(N), size complexity O(1))
fn juggle_array(array: *mut *mut u32, size: u32, nr: u32) {
    let mut gcd_idx: u32 = 0;
    gcd_idx = 0;
    while (gcd_idx as u64) < unsafe { gcd(nr as u64, size as u64) } {
        let gcd_idx_val: *mut u32 = unsafe { *array.wrapping_offset(gcd_idx as isize) };
        let mut dst_idx: u32 = gcd_idx;
        loop {
            let src_idx: u32 = dst_idx.wrapping_add(nr) % size;
            if src_idx == gcd_idx {
                break;
            }
            unsafe {
                *array.wrapping_offset(dst_idx as isize) = *array
                    .wrapping_offset(src_idx as isize);
            }
            dst_idx = src_idx;
        }
        unsafe {
            *array.wrapping_offset(dst_idx as isize) = gcd_idx_val;
        }
        gcd_idx = gcd_idx.wrapping_add(1);
    }
}

fn vc_uniscr_scroll(vc: *mut vc_data, top: u32, bottom: u32, dir: u32, nr: u32) {
    let uni_lines: *mut *mut u32 = unsafe { (*vc).vc_uni_lines };
    let size: u32 = bottom.wrapping_sub(top);
    if ::slate_support::opaque_is_null(uni_lines) {
        return;
    }
    if dir == SM_DOWN {
        juggle_array(
            uni_lines.wrapping_offset(top as isize),
            size,
            size.wrapping_sub(nr),
        );
        vc_uniscr_clear_lines(vc, top, nr);
    } else {
        juggle_array(uni_lines.wrapping_offset(top as isize), size, nr);
        vc_uniscr_clear_lines(vc, bottom.wrapping_sub(nr), nr);
    }
}

fn vc_uniscr_getc(vc: *mut vc_data, relative_pos: i32) -> u32 {
    let pos: i32 = unsafe {
        (*vc).state.x
            .wrapping_add((*vc).__slate_bits_0.__get_vc_need_wrap())
            .wrapping_add(relative_pos as u32) as i32
    };
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines })
        && (unsafe { in_range!(pos, 0i32, (*vc).vc_cols) }) != 0 {
        return unsafe {
            *(*(*vc).vc_uni_lines.wrapping_offset((*vc).state.y as isize))
                .wrapping_offset(pos as isize)
        };
    }
    0
}

fn vc_uniscr_copy_area(
    dst_lines: *mut *mut u32,
    dst_cols: u32,
    dst_rows: u32,
    src_lines: *mut *mut u32,
    src_cols: u32,
    mut src_top_row: u32,
    src_bot_row: u32,
) {
    let mut dst_row: u32 = 0;
    if ::slate_support::opaque_is_null(dst_lines) {
        return;
    }
    while src_top_row < src_bot_row {
        let src_line: *mut u32 = unsafe {
            *src_lines.wrapping_offset(src_top_row as isize)
        };
        let dst_line: *mut u32 = unsafe { *dst_lines.wrapping_offset(dst_row as isize) };
        unsafe {
            memcpy(
                dst_line as *mut (),
                src_line as *const (),
                (src_cols as u64).wrapping_mul(core::mem::size_of::<u32>() as u64),
            )
        };
        if dst_cols.wrapping_sub(src_cols) != 0 {
            memset32(
                dst_line.wrapping_offset(src_cols as isize),
                b' ' as u32,
                dst_cols.wrapping_sub(src_cols) as u64,
            );
        }
        src_top_row = src_top_row.wrapping_add(1);
        dst_row = dst_row.wrapping_add(1);
    }
    while dst_row < dst_rows {
        let dst_line: *mut u32 = unsafe { *dst_lines.wrapping_offset(dst_row as isize) };
        memset32(dst_line, b' ' as u32, dst_cols as u64);
        dst_row = dst_row.wrapping_add(1);
    }
}

/// Called from vcs_read() to make sure unicode screen retrieval is possible.
/// This will initialize the unicode screen buffer if not already done.
/// This returns 0 if OK, or a negative error code otherwise.
/// In particular, -ENODATA is returned if the console is not in UTF-8 mode.
#[unsafe(no_mangle)]
extern "C" fn vc_uniscr_check(vc: *mut vc_data) -> i32 {
    let mut uni_lines: *mut *mut u32 = core::ptr::null_mut();
    let mut p: *mut u16 = core::ptr::null_mut();
    let mut x: i32 = 0;
    let mut y: i32 = 0;
    let mut mask: i32 = 0;
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "517: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 517b - ., 3; .popsection\n# {0}",
                const 517i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_vc_uniscr_check_1,
                sym __slate_asm_string_vc_uniscr_check_2,
                const 527i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "518: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 518b - ., 4; .popsection\n# {0}",
                const 518i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*vc).__slate_bits_0.__get_vc_utf() as i32 }) == 0 {
        return ENODATA.wrapping_neg();
    }
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        return 0;
    }
    uni_lines = unsafe { vc_uniscr_alloc((*vc).vc_cols, (*vc).vc_rows) };
    if ::slate_support::opaque_is_null(uni_lines) {
        return ENOMEM.wrapping_neg();
    }
    // Let's populate it initially with (imperfect) reverse translation.
    // This is the next best thing we can do short of having it enabled
    // from the start even when no users rely on this functionality. True
    // unicode content will be available after a complete screen refresh.
    p = unsafe { (*vc).vc_origin as *mut u16 };
    mask = (unsafe { (*vc).vc_hi_font_mask as i32 }) | 0xff;
    y = 0;
    while (y as u32) < unsafe { (*vc).vc_rows } {
        let line: *mut u32 = unsafe { *uni_lines.wrapping_offset(y as isize) };
        x = 0;
        while (x as u32) < unsafe { (*vc).vc_cols } {
            let __v3: *mut u16 = p;
            p = __v3.wrapping_offset(1 as isize);
            let glyph: u16 = ((unsafe { *__v3 as i32 }) & mask) as u16;
            unsafe {
                *line.wrapping_offset(x as isize) = inverse_translate(
                    vc as *const vc_data,
                    glyph,
                    true,
                ) as u32;
            }
            x = x.wrapping_add(1);
        }
        y = y.wrapping_add(1);
    }
    unsafe {
        (*vc).vc_uni_lines = uni_lines;
    }
    0
}

/// Called from vcs_read() to get the unicode data from the screen.
/// This must be preceded by a successful call to vc_uniscr_check() once
/// the console lock has been taken.
#[unsafe(no_mangle)]
extern "C" fn vc_uniscr_copy_line(
    vc: *const vc_data,
    dest: *mut (),
    viewed: bool,
    mut row: u32,
    mut col: u32,
    mut nr: u32,
) {
    let uni_lines: *mut *mut u32 = unsafe { (*vc).vc_uni_lines };
    let offset: i32 = row
        .wrapping_mul(unsafe { (*vc).vc_size_row })
        .wrapping_add(col.wrapping_mul(2)) as i32;
    let mut pos: u64 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(uni_lines) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "519: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 519b - ., 3; .popsection\n# {0}",
                const 519i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_vc_uniscr_copy_line_1,
                sym __slate_asm_string_vc_uniscr_copy_line_2,
                const 572i32,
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
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    pos = screenpos(vc, offset as u32, viewed) as u64;
    if pos >= unsafe { (*vc).vc_origin } && pos < unsafe { (*vc).vc_scr_end } {
        // Desired position falls in the main screen buffer.
        // However the actual row/col might be different if
        // scrollback is active.
        row = (pos.wrapping_sub(unsafe { (*vc).vc_origin })
            / unsafe { (*vc).vc_size_row as u64 }) as u32;
        col = (pos.wrapping_sub(unsafe { (*vc).vc_origin })
            % unsafe { (*vc).vc_size_row as u64 } / 2) as u32;
        unsafe {
            memcpy(
                dest,
                (*uni_lines.wrapping_offset(row as isize)).wrapping_offset(col as isize)
                    as *const (),
                (nr as u64).wrapping_mul(core::mem::size_of::<u32>() as u64),
            )
        };
    } else {
        // Scrollback is active. For now let's simply backtranslate
        // the screen glyphs until the unicode screen buffer does
        // synchronize with console display drivers for a scrollback
        // buffer of its own.
        let mut p: *mut u16 = pos as *mut u16;
        let mask: i32 = (unsafe { (*vc).vc_hi_font_mask as i32 }) | 0xff;
        let mut uni_buf: *mut u32 = dest as *mut u32;
        loop {
            let __v5: u32 = nr;
            nr = __v5.wrapping_sub(1);
            if __v5 == 0 {
                break;
            }
            let __v3: *mut u16 = p;
            p = __v3.wrapping_offset(1 as isize);
            let glyph: u16 = ((unsafe { *__v3 as i32 }) & mask) as u16;
            let __v4: *mut u32 = uni_buf;
            uni_buf = __v4.wrapping_offset(1 as isize);
            unsafe {
                *__v4 = inverse_translate(vc, glyph, true) as u32;
            }
        }
    }
}

fn con_scroll(vc: *mut vc_data, top: u32, bottom: u32, dir: u32, mut nr: u32) {
    let rows: u32 = bottom.wrapping_sub(top);
    let mut clear: *mut u16 = core::ptr::null_mut();
    let mut dst: *mut u16 = core::ptr::null_mut();
    let mut src: *mut u16 = core::ptr::null_mut();
    if top.wrapping_add(nr) >= bottom {
        nr = rows.wrapping_sub(1);
    }
    if bottom > unsafe { (*vc).vc_rows } || top >= bottom || nr < 1 {
        return;
    }
    vc_uniscr_scroll(vc, top, bottom, dir, nr);
    if con_is_visible(vc as *const vc_data)
        && unsafe { (*(*vc).vc_sw).con_scroll.unwrap()(vc, top, bottom, dir, nr) } {
        return;
    }
    let __v0: *mut u16 = unsafe {
        (*vc).vc_origin.wrapping_add((*vc).vc_size_row.wrapping_mul(top) as u64)
            as *mut u16
    };
    clear = __v0;
    src = __v0;
    dst = unsafe {
        (*vc).vc_origin
            .wrapping_add((*vc).vc_size_row.wrapping_mul(top.wrapping_add(nr)) as u64)
            as *mut u16
    };
    if dir == SM_UP {
        clear = src
            .wrapping_offset(
                rows.wrapping_sub(nr).wrapping_mul(unsafe { (*vc).vc_cols }) as isize,
            );
        swap__2!(src, dst);
    }
    scr_memmovew(
        dst,
        src as *const u16,
        rows.wrapping_sub(nr).wrapping_mul(unsafe { (*vc).vc_size_row }),
    );
    unsafe {
        scr_memsetw(clear, (*vc).vc_video_erase_char, (*vc).vc_size_row.wrapping_mul(nr))
    };
}

fn do_update_region(vc: *mut vc_data, start: u64, mut count: i32) {
    let mut xx: u32 = 0;
    let mut yy: u32 = 0;
    let mut offset: u32 = 0;
    let mut p: *mut u16 = start as *mut u16;
    offset = (start.wrapping_sub(unsafe { (*vc).vc_origin }) / 2) as u32;
    xx = offset % unsafe { (*vc).vc_cols };
    yy = offset / unsafe { (*vc).vc_cols };
    loop {
        let mut attrib: u16 = ((scr_readw!(p) as i32) & 0xff00) as u16;
        let mut startx: i32 = xx as i32;
        let mut q: *mut u16 = p;
        while xx < unsafe { (*vc).vc_cols } && count != 0 {
            if (attrib as i32) != (scr_readw!(p) as i32) & 0xff00 {
                if p > q {
                    unsafe {
                        (*(*vc).vc_sw).con_putcs
                            .unwrap()(
                            vc,
                            q as *const u16,
                            (p.offset_from(q as *mut u16) as i64) as u32,
                            yy,
                            startx as u32,
                        )
                    };
                }
                startx = xx as i32;
                q = p;
                attrib = ((scr_readw!(p) as i32) & 0xff00) as u16;
            }
            p = p.wrapping_offset(1 as isize);
            xx = xx.wrapping_add(1);
            count = count.wrapping_sub(1);
        }
        if p > q {
            unsafe {
                (*(*vc).vc_sw).con_putcs
                    .unwrap()(
                    vc,
                    q as *const u16,
                    (p.offset_from(q as *mut u16) as i64) as u32,
                    yy,
                    startx as u32,
                )
            };
        }
        if count == 0 {
            break;
        }
        xx = 0;
        yy = yy.wrapping_add(1);
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.update_region")]
extern "C" fn update_region(vc: *mut vc_data, start: u64, count: i32) {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "521: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 521b - ., 3; .popsection\n# {0}",
                const 521i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_update_region_1,
                sym __slate_asm_string_update_region_2,
                const 666i32,
                const 2305i32,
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
    if con_should_update(vc as *const vc_data) {
        hide_cursor(vc);
        do_update_region(vc, start, count);
        set_cursor(vc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_update_region_523: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut vc_data, u64, i32)>, *mut ()>(
        Some(update_region),
    )
};

// Structure of attributes is hardware-dependent
fn build_attr(
    vc: *mut vc_data,
    _color: u8,
    _intensity: u32,
    _blink: bool,
    _underline: bool,
    _reverse: bool,
    _italic: bool,
) -> u8 {
    if (unsafe { (*(*vc).vc_sw).con_build_attr }) != None {
        return unsafe {
            (*(*vc).vc_sw).con_build_attr
                .unwrap()(vc, _color, _intensity, _blink, _underline, _reverse, _italic)
        };
    }
    // ++roman: I completely changed the attribute format for monochrome
    // mode (!can_do_color). The formerly used MDA (monochrome display
    // adapter) format didn't allow the combination of certain effects.
    // Now the attribute is just a bit vector:
    //  Bit 0..1: intensity (0..2)
    //  Bit 2   : underline
    //  Bit 3   : reverse
    //  Bit 7   : blink
    let mut a: u8 = _color;
    if (unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 }) == 0 {
        return (_intensity | (((_italic as i32) << 1i32) as u32)
            | (((_underline as i32) << 2i32) as u32)
            | (((_reverse as i32) << 3i32) as u32) | (((_blink as i32) << 7i32) as u32))
            as u8;
    }
    if _italic {
        a = ((a as i32) & 0xf0 | unsafe { (*vc).vc_itcolor as i32 }) as u8;
    } else {
        if _underline {
            a = ((a as i32) & 0xf0 | unsafe { (*vc).vc_ulcolor as i32 }) as u8;
        } else {
            if _intensity == VCI_HALF_BRIGHT {
                a = ((a as i32) & 0xf0 | unsafe { (*vc).vc_halfcolor as i32 }) as u8;
            }
        }
    }
    if _reverse {
        a = ((a as i32) & 0x88 | ((a as i32) >> 4i32 | (a as i32) << 4i32) & 0x77) as u8;
    }
    if _blink {
        a = ((a as i32) ^ 0x80) as u8;
    }
    if _intensity == VCI_BOLD {
        a = ((a as i32) ^ 0x08) as u8;
    }
    if (unsafe { (*vc).vc_hi_font_mask as i32 }) == 0x100 {
        a = ((a as i32) << 1i32) as u8;
    }
    a
}

fn update_attr(vc: *mut vc_data) {
    unsafe {
        (*vc).vc_attr = build_attr(
            vc,
            (*vc).state.color,
            (*vc).state.intensity,
            (*vc).state.blink,
            (*vc).state.underline,
            ((*vc).state.reverse as i32)
                ^ ((*vc).__slate_bits_0.__get_vc_decscnm() as i32) != 0,
            (*vc).state.italic,
        );
        (*vc).vc_video_erase_char = ((b' ' as i32)
            | (build_attr(
                vc,
                (*vc).state.color,
                VCI_NORMAL,
                (*vc).state.blink,
                false,
                ((*vc).__slate_bits_0.__get_vc_decscnm() as i32) != 0,
                false,
            ) as i32) << 8i32) as u16;
    }
}

/// Note: inverting the screen twice should revert to the original state
#[unsafe(no_mangle)]
extern "C" fn invert_screen(
    vc: *mut vc_data,
    offset: i32,
    mut count: i32,
    viewed: bool,
) {
    let mut p: *mut u16 = core::ptr::null_mut();
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "524: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 524b - ., 3; .popsection\n# {0}",
                const 524i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_invert_screen_1,
                sym __slate_asm_string_invert_screen_2,
                const 737i32,
                const 2305i32,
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
    (__ret_warn_on != 0) as i64;
    count /= 2;
    p = screenpos(vc as *const vc_data, offset as u32, viewed);
    if (unsafe { (*(*vc).vc_sw).con_invert_region }) != None {
        unsafe { (*(*vc).vc_sw).con_invert_region.unwrap()(vc, p, count) };
    } else {
        let mut q: *mut u16 = p;
        let mut cnt: i32 = count;
        let mut a: u16 = 0;
        if (unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 }) == 0 {
            loop {
                let __v3: i32 = cnt;
                cnt = __v3.wrapping_sub(1);
                if __v3 == 0 {
                    break;
                }
                a = scr_readw!(q);
                a = ((a as i32) ^ 0x0800) as u16;
                scr_writew!(a, q);
                q = q.wrapping_offset(1 as isize);
            }
        } else {
            if (unsafe { (*vc).vc_hi_font_mask as i32 }) == 0x100 {
                loop {
                    let __v5: i32 = cnt;
                    cnt = __v5.wrapping_sub(1);
                    if __v5 == 0 {
                        break;
                    }
                    a = scr_readw!(q);
                    a = ((a as i32) & 0x11ff | ((a as i32) & 0xe000) >> 4i32
                        | ((a as i32) & 0x0e00) << 4i32) as u16;
                    scr_writew!(a, q);
                    q = q.wrapping_offset(1 as isize);
                }
            } else {
                loop {
                    let __v7: i32 = cnt;
                    cnt = __v7.wrapping_sub(1);
                    if __v7 == 0 {
                        break;
                    }
                    a = scr_readw!(q);
                    a = ((a as i32) & 0x88ff | ((a as i32) & 0x7000) >> 4i32
                        | ((a as i32) & 0x0700) << 4i32) as u16;
                    scr_writew!(a, q);
                    q = q.wrapping_offset(1 as isize);
                }
            }
        }
    }
    if con_should_update(vc as *const vc_data) {
        do_update_region(vc, p as u64, count);
    }
    notify_update(vc);
}

/// used by selection: complement pointer position
#[unsafe(no_mangle)]
extern "C" fn complement_pos(vc: *mut vc_data, offset: i32) {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "526: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 526b - ., 3; .popsection\n# {0}",
                const 526i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_complement_pos_1,
                sym __slate_asm_string_complement_pos_2,
                const 788i32,
                const 2305i32,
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
    (__ret_warn_on != 0) as i64;
    if (unsafe { old_offset }) != -1 && (unsafe { old_offset }) >= 0
        && unsafe { (old_offset as u32) < (*vc).vc_screenbuf_size } {
        unsafe {
            scr_writew!(
                old,
                screenpos(vc as *const vc_data, old_offset as u32, 1i32 != 0i32)
            );
        }
        if con_should_update(vc as *const vc_data) {
            unsafe { con_putc(vc, old, oldy as u32, oldx as u32) };
        }
        notify_update(vc);
    }
    unsafe {
        old_offset = offset;
    }
    if offset != -1 && offset >= 0
        && (offset as u32) < unsafe { (*vc).vc_screenbuf_size } {
        let mut new: u16 = 0;
        let p: *mut u16 = screenpos(vc as *const vc_data, offset as u32, true);
        unsafe {
            old = scr_readw!(p);
        }
        new = unsafe { ((old as i32) ^ ((*vc).vc_complement_mask as i32)) as u16 };
        scr_writew!(new, p);
        if con_should_update(vc as *const vc_data) {
            unsafe {
                oldx = (((offset >> 1i32) as u32) % (*vc).vc_cols) as u16;
                oldy = (((offset >> 1i32) as u32) / (*vc).vc_cols) as u16;
            }
            unsafe { con_putc(vc, new, oldy as u32, oldx as u32) };
        }
        notify_update(vc);
    }
}

static mut old_offset: i32 = -1;

static mut old: u16 = unsafe { core::mem::zeroed() };

static mut oldx: u16 = unsafe { core::mem::zeroed() };

static mut oldy: u16 = unsafe { core::mem::zeroed() };

fn insert_char(vc: *mut vc_data, nr: u32) {
    let p: *mut u16 = unsafe { (*vc).vc_pos as *mut u16 };
    vc_uniscr_insert(vc, nr);
    scr_memmovew(
        p.wrapping_offset(nr as isize),
        p as *const u16,
        unsafe {
            (*vc).vc_cols.wrapping_sub((*vc).state.x).wrapping_sub(nr).wrapping_mul(2)
        },
    );
    scr_memsetw(p, unsafe { (*vc).vc_video_erase_char }, nr.wrapping_mul(2));
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
    if con_should_update(vc as *const vc_data) {
        do_update_region(
            vc,
            p as u64,
            unsafe { (*vc).vc_cols.wrapping_sub((*vc).state.x) as i32 },
        );
    }
}

fn delete_char(vc: *mut vc_data, nr: u32) {
    let p: *mut u16 = unsafe { (*vc).vc_pos as *mut u16 };
    vc_uniscr_delete(vc, nr);
    scr_memmovew(
        p,
        p.wrapping_offset(nr as isize) as *const u16,
        unsafe {
            (*vc).vc_cols.wrapping_sub((*vc).state.x).wrapping_sub(nr).wrapping_mul(2)
        },
    );
    scr_memsetw(
        p
            .wrapping_offset(unsafe { (*vc).vc_cols as isize })
            .wrapping_offset(-unsafe { (*vc).state.x as isize })
            .wrapping_offset(-(nr as isize)),
        unsafe { (*vc).vc_video_erase_char },
        nr.wrapping_mul(2),
    );
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
    if con_should_update(vc as *const vc_data) {
        do_update_region(
            vc,
            p as u64,
            unsafe { (*vc).vc_cols.wrapping_sub((*vc).state.x) as i32 },
        );
    }
}

static mut softcursor_original: i32 = -1;

fn add_softcursor(vc: *mut vc_data) {
    let mut i: i32 = unsafe { scr_readw!((*vc).vc_pos as *mut u16) as i32 };
    let r#type: u32 = unsafe { (*vc).vc_cursor_type };
    if r#type & (CUR_SW as u32) == 0 {
        return;
    }
    if (unsafe { softcursor_original }) != -1 {
        return;
    }
    unsafe {
        softcursor_original = i;
    }
    i = ((i as u32) | CUR_SET!(r#type)) as i32;
    i = ((i as u32) ^ CUR_CHANGE!(r#type)) as i32;
    if r#type & (CUR_ALWAYS_BG as u32) != 0
        && (unsafe { softcursor_original }) & CUR_BG == i & CUR_BG {
        i ^= CUR_BG;
    }
    if r#type & (CUR_INVERT_FG_BG as u32) != 0 && i & CUR_FG == (i & CUR_BG) >> 4i32 {
        i ^= CUR_FG;
    }
    unsafe {
        scr_writew__2!(i, (*vc).vc_pos as *mut u16);
    }
    if con_should_update(vc as *const vc_data) {
        unsafe { con_putc(vc, i as u16, (*vc).state.y, (*vc).state.x) };
    }
}

fn hide_softcursor(vc: *mut vc_data) {
    if (unsafe { softcursor_original }) != -1 {
        unsafe {
            scr_writew__2!(softcursor_original, (*vc).vc_pos as *mut u16);
        }
        if con_should_update(vc as *const vc_data) {
            unsafe {
                con_putc(vc, softcursor_original as u16, (*vc).state.y, (*vc).state.x)
            };
        }
        unsafe {
            softcursor_original = -1;
        }
    }
}

fn hide_cursor(vc: *mut vc_data) {
    if unsafe { vc_is_sel(vc as *const vc_data) } {
        unsafe { clear_selection() };
    }
    unsafe { (*(*vc).vc_sw).con_cursor.unwrap()(vc, false) };
    hide_softcursor(vc);
}

fn set_cursor(vc: *mut vc_data) {
    if !con_is_fg(vc as *const vc_data) || (unsafe { console_blanked }) != 0
        || (unsafe { (*vc).vc_mode as i32 }) == KD_GRAPHICS {
        return;
    }
    if (unsafe { (*vc).__slate_bits_0.__get_vc_deccm() as i32 }) != 0 {
        if unsafe { vc_is_sel(vc as *const vc_data) } {
            unsafe { clear_selection() };
        }
        add_softcursor(vc);
        if (unsafe { CUR_SIZE!((*vc).vc_cursor_type) }) != (CUR_NONE as u32) {
            unsafe { (*(*vc).vc_sw).con_cursor.unwrap()(vc, true) };
        }
    } else {
        hide_cursor(vc);
    }
}

fn set_origin(vc: *mut vc_data) {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "528: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 528b - ., 3; .popsection\n# {0}",
                const 528i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_set_origin_1,
                sym __slate_asm_string_set_origin_2,
                const 903i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "529: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 529b - ., 4; .popsection\n# {0}",
                const 529i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if !con_is_visible(vc as *const vc_data)
        || (unsafe { (*(*vc).vc_sw).con_set_origin }) == None
        || !unsafe { (*(*vc).vc_sw).con_set_origin.unwrap()(vc) } {
        unsafe {
            (*vc).vc_origin = (*vc).vc_screenbuf as u64;
        }
    }
    unsafe {
        (*vc).vc_visible_origin = (*vc).vc_origin;
        (*vc).vc_scr_end = (*vc).vc_origin.wrapping_add((*vc).vc_screenbuf_size as u64);
        (*vc).vc_pos = (*vc).vc_origin
            .wrapping_add((*vc).vc_size_row.wrapping_mul((*vc).state.y) as u64)
            .wrapping_add(2u32.wrapping_mul((*vc).state.x) as u64);
    }
}

fn save_screen(vc: *mut vc_data) {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "530: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 530b - ., 3; .popsection\n# {0}",
                const 530i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_save_screen_1,
                sym __slate_asm_string_save_screen_2,
                const 917i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "531: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 531b - ., 4; .popsection\n# {0}",
                const 531i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*(*vc).vc_sw).con_save_screen }) != None {
        unsafe { (*(*vc).vc_sw).con_save_screen.unwrap()(vc) };
    }
}

fn flush_scrollback(vc: *mut vc_data) {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "532: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 532b - ., 3; .popsection\n# {0}",
                const 532i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_flush_scrollback_1,
                sym __slate_asm_string_flush_scrollback_2,
                const 925i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "533: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 533b - ., 4; .popsection\n# {0}",
                const 533i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    set_origin(vc);
    if !con_is_visible(vc as *const vc_data) {
        return;
    }
    // The legacy way for flushing the scrollback buffer is to use a side
    // effect of the con_switch method. We do it only on the foreground
    // console as background consoles have no scrollback buffers in that
    // case and we obviously don't want to switch to them.
    hide_cursor(vc);
    unsafe { (*(*vc).vc_sw).con_switch.unwrap()(vc) };
    set_cursor(vc);
}

// Redrawing of screen
#[unsafe(no_mangle)]
extern "C" fn clear_buffer_attributes(vc: *mut vc_data) {
    let mut p: *mut u16 = unsafe { (*vc).vc_origin as *mut u16 };
    let mut count: i32 = ((unsafe { (*vc).vc_screenbuf_size }) / 2) as i32;
    let mask: i32 = (unsafe { (*vc).vc_hi_font_mask as i32 }) | 0xff;
    while count > 0 {
        scr_writew__2!(
            (scr_readw!(p) as i32) & mask
                | (unsafe { (*vc).vc_video_erase_char as i32 }) & !mask,
            p
        );
        count = count.wrapping_sub(1);
        p = p.wrapping_offset(1 as isize);
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.redraw_screen")]
extern "C" fn redraw_screen(vc: *mut vc_data, is_switch: i32) {
    let mut redraw: bool = false;
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "534: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 534b - ., 3; .popsection\n# {0}",
                const 534i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_redraw_screen_1,
                sym __slate_asm_string_redraw_screen_2,
                const 961i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "535: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 535b - ., 4; .popsection\n# {0}",
                const 535i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if ::slate_support::opaque_is_null(vc) {
        // strange ...
        //
        // printk("redraw_screen: tty %d not allocated ??\n", new_console+1);
        return;
    }
    if is_switch != 0 {
        let old_vc: *mut vc_data = unsafe { vc_cons.0[fg_console as usize].d };
        if old_vc == vc {
            return;
        }
        if !con_is_visible(vc as *const vc_data) {
            redraw = true;
        }
        unsafe {
            *(*vc).vc_display_fg = vc;
            fg_console = (*vc).vc_num as i32;
        }
        hide_cursor(old_vc);
        if !con_is_visible(old_vc as *const vc_data) {
            save_screen(old_vc);
            set_origin(old_vc);
        }
        if !::slate_support::opaque_is_null(unsafe { tty0dev }) {
            unsafe {
                sysfs_notify(
                    core::ptr::addr_of_mut!((*tty0dev).kobj),
                    core::ptr::null::<u8>(),
                    c"active".as_ptr() as *const u8,
                )
            };
        }
    } else {
        hide_cursor(vc);
        redraw = true;
    }
    if redraw {
        let mut update: bool = false;
        let old_was_color: i32 = unsafe {
            (*vc).__slate_bits_0.__get_vc_can_do_color() as i32
        };
        set_origin(vc);
        update = unsafe { (*(*vc).vc_sw).con_switch.unwrap()(vc) };
        set_palette(vc);
        // If console changed from mono<->color, the best we can do
        // is to clear the buffer attributes. As it currently stands,
        // rebuilding new attributes from the old buffer is not doable
        // without overly complex code.
        if old_was_color
            != unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 } {
            update_attr(vc);
            clear_buffer_attributes(vc);
        }
        if update && (unsafe { (*vc).vc_mode as i32 }) != KD_GRAPHICS {
            do_update_region(
                vc,
                unsafe { (*vc).vc_origin },
                ((unsafe { (*vc).vc_screenbuf_size }) / 2) as i32,
            );
        }
    }
    set_cursor(vc);
    if is_switch != 0 {
        unsafe { vt_set_leds_compute_shiftstate() };
        notify_update(vc);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_redraw_screen_536: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut vc_data, i32)>, *mut ()>(
        Some(redraw_screen),
    )
};

// Allocation, freeing and resizing of VTs.
#[unsafe(no_mangle)]
extern "C" fn vc_cons_allocated(i: u32) -> i32 {
    (i < (MAX_NR_CONSOLES as u32)
        && !::slate_support::opaque_is_null(unsafe { vc_cons.0[i as usize].d })) as i32
}

fn visual_init(vc: *mut vc_data, num: i32, init: bool) {
    // ++Geert: vc->vc_sw->con_init determines console size
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_sw }) {
        unsafe { module_put((*(*vc).vc_sw).owner) };
    }
    unsafe {
        (*vc).vc_sw = conswitchp;
    }
    if !::slate_support::opaque_is_null(unsafe { con_driver_map.0[num as usize] }) {
        unsafe {
            (*vc).vc_sw = con_driver_map.0[num as usize];
        }
    }
    unsafe { __module_get((*(*vc).vc_sw).owner) };
    unsafe {
        (*vc).vc_num = num as u16;
        (*vc).vc_display_fg = core::ptr::addr_of_mut!(master_display_fg);
    }
    if !::slate_support::opaque_is_null(unsafe { (*vc).uni_pagedict_loc }) {
        unsafe { con_free_unimap(vc) };
    }
    unsafe {
        (*vc).uni_pagedict_loc = core::ptr::addr_of_mut!((*vc).uni_pagedict);
        (*vc).uni_pagedict = core::ptr::null_mut::<uni_pagedict>();
        (*vc).vc_hi_font_mask = 0;
        (*vc).vc_complement_mask = 0;
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_can_do_color(0u32) };
    unsafe {
        (*vc).vc_cur_blink_ms = DEFAULT_CURSOR_BLINK_MS as u16;
    }
    unsafe { (*(*vc).vc_sw).con_init.unwrap()(vc, init) };
    if (unsafe { (*vc).vc_complement_mask }) == 0 {
        unsafe {
            (*vc).vc_complement_mask = (if ((*vc).__slate_bits_0.__get_vc_can_do_color()
                as i32) != 0 {
                0x7700i32
            } else {
                0x0800i32
            }) as u16;
        }
    }
    unsafe {
        (*vc).vc_s_complement_mask = (*vc).vc_complement_mask;
        (*vc).vc_size_row = (*vc).vc_cols << 1i32;
        (*vc).vc_screenbuf_size = (*vc).vc_rows.wrapping_mul((*vc).vc_size_row);
    }
}

fn visual_deinit(vc: *mut vc_data) {
    unsafe { (*(*vc).vc_sw).con_deinit.unwrap()(vc) };
    unsafe { module_put((*(*vc).vc_sw).owner) };
}

#[unsafe(link_section = ".text.slate_distinct.vt.vc_port_destruct")]
extern "C" fn vc_port_destruct(port: *mut tty_port) {
    let vc: *mut vc_data = container_of!(port, vc_data);
    unsafe { kfree(vc as *const ()) };
}

static vc_port_ops: __SlateConst<tty_port_operations> = __SlateConst(
    tty_port_operations {
        destruct: Some(vc_port_destruct),
        ..tty_port_operations::ZERO
    },
);

/// return 0 on success
#[unsafe(no_mangle)]
extern "C" fn vc_allocate(currcons: u32) -> i32 {
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_7: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_8: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_11: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_12: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut param: vt_notifier_param = vt_notifier_param::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(param) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut vc: *mut vc_data = core::ptr::null_mut();
    let mut err: i32 = 0;
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "537: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 537b - ., 3; .popsection\n# {0}",
                const 537i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_vc_allocate_1,
                sym __slate_asm_string_vc_allocate_2,
                const 1088i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "538: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 538b - ., 4; .popsection\n# {0}",
                const 538i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if currcons >= (MAX_NR_CONSOLES as u32) {
        return ENXIO.wrapping_neg();
    }
    if !::slate_support::opaque_is_null(unsafe { vc_cons.0[currcons as usize].d }) {
        return 0;
    }
    // due to the granularity of kmalloc, we waste some memory here
    //
    // the alloc is done in two steps, to optimize the common situation
    // of a 25x80 console (structsize=216, screenbuf_size=4000)
    //
    // although the numbers above are not valid since long ago, the
    // point is still up-to-date and the comment still has its value
    // even if only as a historical artifact.  --mj, July 1998
    let mut __v3: *mut vc_data;
    let __obj_size: u64 = size_mul(832u64, 1u64);
    let mut __v4: *mut ();
    let mut __v5: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kzalloc_noprof(
            __obj_size,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kzalloc_noprof(
            __obj_size,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_7 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_7)
                }
            },
        );
    }
    __v5 = _res;
    __v4 = __v5;
    __v3 = __v4 as *mut vc_data;
    vc = __v3;
    param.vc = __v3;
    if ::slate_support::opaque_is_null(vc) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        vc_cons.0[currcons as usize].d = vc;
    }
    unsafe { tty_port_init(core::ptr::addr_of_mut!((*vc).port)) };
    unsafe {
        (*vc).port.ops = core::ptr::addr_of!(vc_port_ops.0);
    }
    __init_work(
        unsafe { core::ptr::addr_of_mut!(vc_cons.0[currcons as usize].SAK_work) },
        0i32,
    );
    unsafe {
        (*core::ptr::addr_of_mut!(vc_cons.0[currcons as usize].SAK_work)).data = *{
            __slate_compound_8 = __SlateRecord_types_h_195 {
                counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                    << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
            };
            core::ptr::addr_of_mut!(__slate_compound_8)
        };
    }
    INIT_LIST_HEAD(
        unsafe {
            core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(vc_cons.0[currcons
                as usize].SAK_work)).entry)
        },
    );
    unsafe {
        (*core::ptr::addr_of_mut!(vc_cons.0[currcons as usize].SAK_work)).func = core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut work_struct)>>(
            vc_SAK as *const (),
        );
    }
    visual_init(vc, currcons as i32, true);
    if ::slate_support::opaque_is_null(unsafe { *(*vc).uni_pagedict_loc }) {
        unsafe { con_set_default_unimap(vc) };
    }
    err = EINVAL.wrapping_neg();
    if !((unsafe { (*vc).vc_cols }) > (VC_MAXCOL as u32)
        || (unsafe { (*vc).vc_rows }) > (VC_MAXROW as u32)
        || (unsafe { (*vc).vc_screenbuf_size as u64 }) > KMALLOC_MAX_SIZE!()
        || (unsafe { (*vc).vc_screenbuf_size }) == 0) {
        err = ENOMEM.wrapping_neg();
        let mut __v9: *mut ();
        let mut __v10: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                _kzalloc_noprof(
                    (*vc).vc_screenbuf_size as u64,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                    *{
                        __slate_compound_11 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_11)
                    },
                )
            };
            alloc_tag_restore!();
        } else {
            _res = unsafe {
                _kzalloc_noprof(
                    (*vc).vc_screenbuf_size as u64,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                    *{
                        __slate_compound_12 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_12)
                    },
                )
            };
        }
        __v10 = _res;
        __v9 = __v10;
        unsafe {
            (*vc).vc_screenbuf = __v9 as *mut u16;
        }
        if !::slate_support::opaque_is_null(unsafe { (*vc).vc_screenbuf }) {
            // If no drivers have overridden us and the user didn't pass a
            // boot option, default to displaying the cursor
            if (unsafe { global_cursor_default }) == -1 {
                unsafe {
                    global_cursor_default = 1;
                }
            }
            vc_init(vc, 1i32);
            unsafe { vcs_make_sysfs(currcons as i32) };
            unsafe {
                atomic_notifier_call_chain(
                    core::ptr::addr_of_mut!(vt_notifier_list),
                    VT_ALLOCATE as u64,
                    core::ptr::addr_of_mut!(param) as *mut (),
                )
            };
            return 0;
        }
    }
    visual_deinit(vc);
    if !::slate_support::opaque_is_null(unsafe { *(*vc).uni_pagedict_loc }) {
        unsafe { con_free_unimap(vc) };
    }
    unsafe { kfree(vc as *const ()) };
    unsafe {
        vc_cons.0[currcons as usize].d = core::ptr::null_mut::<vc_data>();
    }
    err
}

static mut __key__1109: lock_class_key = lock_class_key::ZERO;

fn resize_screen(vc: *mut vc_data, width: i32, height: i32, from_user: bool) -> i32 {
    // Resizes the resolution of the display adapater
    let mut err: i32 = 0;
    if (unsafe { (*(*vc).vc_sw).con_resize }) != None {
        err = unsafe {
            (*(*vc).vc_sw).con_resize
                .unwrap()(vc, width as u32, height as u32, from_user)
        };
    }
    err
}

// vc_do_resize - resizing method for the tty
// @tty: tty being resized
// @vc: virtual console private data
// @cols: columns
// @lines: lines
// @from_user: invoked by a user?
//
// Resize a virtual console, clipping according to the actual constraints. If
// the caller passes a tty structure then update the termios winsize
// information and perform any necessary signal handling.
//
// Locking: Caller must hold the console semaphore. Takes the termios rwsem and
// ctrl.lock of the tty IFF a tty is passed.
fn vc_do_resize(
    tty: *mut tty_struct,
    vc: *mut vc_data,
    cols: u32,
    lines: u32,
    from_user: bool,
) -> i32 {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut old_origin: u64 = 0;
    let mut new_origin: u64 = 0;
    let mut new_scr_end: u64 = 0;
    let mut rlth: u64 = 0;
    let mut rrem: u64 = 0;
    let mut err: u64 = 0;
    let mut end: u64 = 0;
    let mut old_rows: u32 = 0;
    let mut old_row_size: u32 = 0;
    let mut first_copied_row: u32 = 0;
    let mut new_cols: u32 = 0;
    let mut new_rows: u32 = 0;
    let mut new_row_size: u32 = 0;
    let mut new_screen_size: u32 = 0;
    let mut oldscreen: *mut u16 = core::ptr::null_mut();
    let mut newscreen: *mut u16 = core::ptr::null_mut();
    let mut new_uniscr: *mut *mut u32 = core::ptr::null_mut::<*mut u32>();
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "539: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 539b - ., 3; .popsection\n# {0}",
                const 539i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_vc_do_resize_1,
                sym __slate_asm_string_vc_do_resize_2,
                const 1181i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "540: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 540b - ., 4; .popsection\n# {0}",
                const 540i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if cols > (VC_MAXCOL as u32) || lines > (VC_MAXROW as u32) {
        return EINVAL.wrapping_neg();
    }
    new_cols = if cols != 0 { cols } else { unsafe { (*vc).vc_cols } };
    new_rows = if lines != 0 { lines } else { unsafe { (*vc).vc_rows } };
    new_row_size = new_cols << 1i32;
    new_screen_size = new_row_size.wrapping_mul(new_rows);
    if new_cols == unsafe { (*vc).vc_cols } && new_rows == unsafe { (*vc).vc_rows } {
        // This function is being called here to cover the case
        // where the userspace calls the FBIOPUT_VSCREENINFO twice,
        // passing the same fb_var_screeninfo containing the fields
        // yres/xres equal to a number non-multiple of vc_font.height
        // and yres_virtual/xres_virtual equal to number lesser than the
        // vc_font.height and yres/xres.
        // In the second call, the struct fb_var_screeninfo isn't
        // being modified by the underlying driver because of the
        // if above, and this causes the fbcon_display->vrows to become
        // negative and it eventually leads to out-of-bound
        // access by the imageblit function.
        // To give the correct values to the struct and to not have
        // to deal with possible errors from the code below, we call
        // the resize_screen here as well.
        return resize_screen(vc, new_cols as i32, new_rows as i32, from_user);
    }
    if (new_screen_size as u64) > KMALLOC_MAX_SIZE!() || new_screen_size == 0 {
        return EINVAL.wrapping_neg();
    }
    let mut __v3: *mut ();
    let mut __v4: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kzalloc_noprof(
            new_screen_size as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                | ((1u64 << (___GFP_HARDWALL_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kzalloc_noprof(
            new_screen_size as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                | ((1u64 << (___GFP_HARDWALL_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
                }
            },
        );
    }
    __v4 = _res;
    __v3 = __v4;
    newscreen = __v3 as *mut u16;
    if ::slate_support::opaque_is_null(newscreen) {
        return ENOMEM.wrapping_neg();
    }
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_uni_lines }) {
        new_uniscr = vc_uniscr_alloc(new_cols, new_rows);
        if ::slate_support::opaque_is_null(new_uniscr) {
            unsafe { kfree(newscreen as *const ()) };
            return ENOMEM.wrapping_neg();
        }
    }
    if unsafe { vc_is_sel(vc as *const vc_data) } {
        unsafe { clear_selection() };
    }
    old_rows = unsafe { (*vc).vc_rows };
    old_row_size = unsafe { (*vc).vc_size_row };
    err = resize_screen(vc, new_cols as i32, new_rows as i32, from_user) as u64;
    if err != 0 {
        unsafe { kfree(newscreen as *const ()) };
        vc_uniscr_free(new_uniscr);
        return err as i32;
    }
    unsafe {
        (*vc).vc_rows = new_rows;
        (*vc).vc_cols = new_cols;
        (*vc).vc_size_row = new_row_size;
        (*vc).vc_screenbuf_size = new_screen_size;
    }
    let mut __v7: u32;
    let __UNIQUE_ID_x__541: u32 = old_row_size;
    let __UNIQUE_ID_y__542: u32 = new_row_size;
    if __types_ok!(__UNIQUE_ID_x__541, __UNIQUE_ID_y__542) == 0 {
        unsafe { __compiletime_assert_543() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v7 = if __UNIQUE_ID_x__541 < __UNIQUE_ID_y__542 {
        __UNIQUE_ID_x__541
    } else {
        __UNIQUE_ID_y__542
    };
    rlth = __v7 as u64;
    rrem = (new_row_size as u64).wrapping_sub(rlth);
    old_origin = unsafe { (*vc).vc_origin };
    new_origin = (newscreen as i64) as u64;
    new_scr_end = new_origin.wrapping_add(new_screen_size as u64);
    if (unsafe { (*vc).state.y }) > new_rows {
        if old_rows.wrapping_sub(unsafe { (*vc).state.y }) < new_rows {
            // Cursor near the bottom, copy contents from the
            // bottom of buffer
            first_copied_row = old_rows.wrapping_sub(new_rows);
        } else {
            // Cursor is in no man's land, copy 1/2 screenful
            // from the top and bottom of cursor position
            first_copied_row = unsafe { (*vc).state.y.wrapping_sub(new_rows / 2) };
        }
        old_origin = old_origin
            .wrapping_add(first_copied_row.wrapping_mul(old_row_size) as u64);
    } else {
        first_copied_row = 0;
    }
    let mut __v8: u32;
    let __UNIQUE_ID_x__544: u32 = old_rows;
    let __UNIQUE_ID_y__545: u32 = new_rows;
    if __types_ok!(__UNIQUE_ID_x__544, __UNIQUE_ID_y__545) == 0 {
        unsafe { __compiletime_assert_546() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v8 = if __UNIQUE_ID_x__544 < __UNIQUE_ID_y__545 {
        __UNIQUE_ID_x__544
    } else {
        __UNIQUE_ID_y__545
    };
    end = old_origin.wrapping_add(old_row_size.wrapping_mul(__v8) as u64);
    let __v9: *mut *mut u32 = unsafe { (*vc).vc_uni_lines };
    let mut __v10: u32;
    let __UNIQUE_ID_x__547: u32 = old_rows;
    let __UNIQUE_ID_y__548: u32 = new_rows;
    if __types_ok!(__UNIQUE_ID_x__547, __UNIQUE_ID_y__548) == 0 {
        unsafe { __compiletime_assert_549() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v10 = if __UNIQUE_ID_x__547 < __UNIQUE_ID_y__548 {
        __UNIQUE_ID_x__547
    } else {
        __UNIQUE_ID_y__548
    };
    vc_uniscr_copy_area(
        new_uniscr,
        new_cols,
        new_rows,
        __v9,
        (rlth / 2) as u32,
        first_copied_row,
        __v10,
    );
    vc_uniscr_set(vc, new_uniscr);
    update_attr(vc);
    while old_origin < end {
        scr_memcpyw(
            new_origin as *mut u16,
            (old_origin as *mut u16) as *const u16,
            rlth as u32,
        );
        if rrem != 0 {
            scr_memsetw(
                (new_origin.wrapping_add(rlth) as *mut ()) as *mut u16,
                unsafe { (*vc).vc_video_erase_char },
                rrem as u32,
            );
        }
        old_origin = old_origin.wrapping_add(old_row_size as u64);
        new_origin = new_origin.wrapping_add(new_row_size as u64);
    }
    if new_scr_end > new_origin {
        scr_memsetw(
            (new_origin as *mut ()) as *mut u16,
            unsafe { (*vc).vc_video_erase_char },
            new_scr_end.wrapping_sub(new_origin) as u32,
        );
    }
    oldscreen = unsafe { (*vc).vc_screenbuf };
    unsafe {
        (*vc).vc_screenbuf = newscreen;
        (*vc).vc_screenbuf_size = new_screen_size;
    }
    set_origin(vc);
    unsafe { kfree(oldscreen as *const ()) };
    // do part of a reset_terminal()
    unsafe {
        (*vc).vc_top = 0;
        (*vc).vc_bottom = (*vc).vc_rows;
    }
    unsafe { gotoxy(vc, (*vc).state.x as i32, (*vc).state.y as i32) };
    save_cur(vc);
    if !::slate_support::opaque_is_null(tty) {
        // Rewrite the requested winsize data with the actual
        // resulting sizes
        let mut ws: winsize = winsize::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(ws) as *mut _) as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize)
            };
        }
        unsafe {
            memset(
                core::ptr::addr_of_mut!(ws) as *mut (),
                0i32,
                core::mem::size_of::<winsize>() as u64,
            )
        };
        ws.ws_row = unsafe { (*vc).vc_rows as u16 };
        ws.ws_col = unsafe { (*vc).vc_cols as u16 };
        ws.ws_ypixel = unsafe { (*vc).vc_scan_lines as u16 };
        unsafe { tty_do_resize(tty, core::ptr::addr_of_mut!(ws)) };
    }
    if con_is_visible(vc as *const vc_data) {
        update_screen!(vc);
    }
    unsafe {
        vt_event_post(VT_EVENT_RESIZE as u32, (*vc).vc_num as u32, (*vc).vc_num as u32)
    };
    notify_update(vc);
    err as i32
}

/// __vc_resize - resize a VT
/// @vc: virtual console
/// @cols: columns
/// @rows: rows
/// @from_user: invoked by a user?
///
/// Resize a virtual console as seen from the console end of things. We use the
/// common vc_do_resize() method to update the structures.
///
/// Locking: The caller must hold the console sem to protect console internals
/// and @vc->port.tty.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.__vc_resize")]
extern "C" fn __vc_resize(
    vc: *mut vc_data,
    cols: u32,
    rows: u32,
    from_user: bool,
) -> i32 {
    vc_do_resize(unsafe { (*vc).port.tty }, vc, cols, rows, from_user)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___vc_resize_550: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut vc_data, u32, u32, bool) -> i32>, *mut ()>(
        Some(__vc_resize),
    )
};

/// vt_resize - resize a VT
/// @tty: tty to resize
/// @ws: winsize attributes
///
/// Resize a virtual terminal. This is called by the tty layer as we register
/// our own handler for resizing. The mutual helper does all the actual work.
///
/// Locking: Takes the console sem and the called methods then take the tty
/// termios_rwsem and the tty ctrl.lock in that order.
#[unsafe(link_section = ".text.slate_distinct.vt.vt_resize")]
extern "C" fn vt_resize(tty: *mut tty_struct, ws: *mut winsize) -> i32 {
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    let mut __UNIQUE_ID_guard_551: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_551) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    unsafe { vc_do_resize(tty, vc, (*ws).ws_col as u32, (*ws).ws_row as u32, false) }
}

#[unsafe(no_mangle)]
extern "C" fn vc_deallocate(currcons: u32) -> *mut vc_data {
    let mut vc: *mut vc_data = core::ptr::null_mut::<vc_data>();
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "552: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 552b - ., 3; .popsection\n# {0}",
                const 552i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_vc_deallocate_1,
                sym __slate_asm_string_vc_deallocate_2,
                const 1360i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "553: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 553b - ., 4; .popsection\n# {0}",
                const 553i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if vc_cons_allocated(currcons) != 0 {
        let mut param: vt_notifier_param = vt_notifier_param::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(param) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize)
            };
        }
        let __v3: *mut vc_data = unsafe { vc_cons.0[currcons as usize].d };
        vc = __v3;
        param.vc = __v3;
        unsafe {
            atomic_notifier_call_chain(
                core::ptr::addr_of_mut!(vt_notifier_list),
                VT_DEALLOCATE as u64,
                core::ptr::addr_of_mut!(param) as *mut (),
            )
        };
        unsafe { vcs_remove_sysfs(currcons as i32) };
        visual_deinit(vc);
        unsafe { con_free_unimap(vc) };
        unsafe { put_pid((*vc).vt_pid) };
        vc_uniscr_set(vc, core::ptr::null_mut::<*mut u32>());
        unsafe { kfree((*vc).vc_screenbuf as *const ()) };
        unsafe {
            vc_cons.0[currcons as usize].d = core::ptr::null_mut::<vc_data>();
        }
        if !::slate_support::opaque_is_null(unsafe { (*vc).vc_saved_screen }) {
            unsafe { kfree((*vc).vc_saved_screen as *const ()) };
            unsafe {
                (*vc).vc_saved_screen = core::ptr::null_mut::<u16>();
            }
        }
        vc_uniscr_free(unsafe { (*vc).vc_saved_uni_lines });
        unsafe {
            (*vc).vc_saved_uni_lines = core::ptr::null_mut::<*mut u32>();
        }
    }
    vc
}

// VT102 emulator
#[unsafe(no_mangle)]
static color_table: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0u8, 4u8, 2u8, 6u8, 1u8, 5u8, 3u8, 7u8, 8u8, 12u8, 10u8, 14u8, 9u8, 13u8, 11u8,
        15u8,
    ],
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_color_table_554: *mut () = core::ptr::addr_of!(color_table.0)
    as *mut ();

/// the default colour table, for VGA+ colour systems
#[unsafe(no_mangle)]
static mut default_red: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x00u8, 170u8, 0x00u8, 170u8, 0x00u8, 170u8, 0x00u8, 170u8, 0x55u8, 255u8,
        0x55u8, 255u8, 0x55u8, 255u8, 0x55u8, 255u8,
    ],
);

fn __check_default_red() -> *mut u8 {
    unsafe {
        (core::ptr::addr_of_mut!(default_red.0) as *mut u8).wrapping_offset(0 as isize)
    }
}

static __param_arr_default_red: __SlateConst<kparam_array> = __SlateConst(
    kparam_array {
        max: ((core::mem::size_of::<[u8; 16]>() as u64)
                / (core::mem::size_of::<u8>() as u64))
            .wrapping_add(
                (core::mem::size_of::<__SlateRecord_vt_c_1408>() as i32) as u64,
            ) as u32,
        elemsize: core::mem::size_of::<u8>() as u32,
        num: core::ptr::null_mut::<u32>(),
        ops: core::ptr::addr_of!(param_ops_byte),
        elem: unsafe { core::ptr::addr_of_mut!(default_red.0) as *mut () },
    },
);

static __param_str_default_red: [u8; 15] = *b"vt.default_red\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_default_red: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_default_red) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_array_ops);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_1408_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1408_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1408_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1408_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1408_6>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1408_7>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arr: core::ptr::addr_of!(__param_arr_default_red.0),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_555: [u8; 38] = *b"vt.parmtype=default_red:array of byte\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_default_red_556: *mut () = unsafe {
    core::ptr::addr_of_mut!(default_red.0) as *mut ()
};

#[unsafe(no_mangle)]
static mut default_grn: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x00u8, 0x00u8, 170u8, 0x55u8, 0x00u8, 0x00u8, 170u8, 170u8, 0x55u8, 0x55u8,
        255u8, 255u8, 0x55u8, 0x55u8, 255u8, 255u8,
    ],
);

fn __check_default_grn() -> *mut u8 {
    unsafe {
        (core::ptr::addr_of_mut!(default_grn.0) as *mut u8).wrapping_offset(0 as isize)
    }
}

static __param_arr_default_grn: __SlateConst<kparam_array> = __SlateConst(
    kparam_array {
        max: ((core::mem::size_of::<[u8; 16]>() as u64)
                / (core::mem::size_of::<u8>() as u64))
            .wrapping_add(
                (core::mem::size_of::<__SlateRecord_vt_c_1415>() as i32) as u64,
            ) as u32,
        elemsize: core::mem::size_of::<u8>() as u32,
        num: core::ptr::null_mut::<u32>(),
        ops: core::ptr::addr_of!(param_ops_byte),
        elem: unsafe { core::ptr::addr_of_mut!(default_grn.0) as *mut () },
    },
);

static __param_str_default_grn: [u8; 15] = *b"vt.default_grn\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_default_grn: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_default_grn) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_array_ops);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_1415_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1415_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1415_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1415_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1415_6>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1415_7>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arr: core::ptr::addr_of!(__param_arr_default_grn.0),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_557: [u8; 38] = *b"vt.parmtype=default_grn:array of byte\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_default_grn_558: *mut () = unsafe {
    core::ptr::addr_of_mut!(default_grn.0) as *mut ()
};

#[unsafe(no_mangle)]
static mut default_blu: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    [
        0x00u8, 0x00u8, 0x00u8, 0x00u8, 170u8, 170u8, 170u8, 170u8, 0x55u8, 0x55u8,
        0x55u8, 0x55u8, 255u8, 255u8, 255u8, 255u8,
    ],
);

fn __check_default_blu() -> *mut u8 {
    unsafe {
        (core::ptr::addr_of_mut!(default_blu.0) as *mut u8).wrapping_offset(0 as isize)
    }
}

static __param_arr_default_blu: __SlateConst<kparam_array> = __SlateConst(
    kparam_array {
        max: ((core::mem::size_of::<[u8; 16]>() as u64)
                / (core::mem::size_of::<u8>() as u64))
            .wrapping_add(
                (core::mem::size_of::<__SlateRecord_vt_c_1422>() as i32) as u64,
            ) as u32,
        elemsize: core::mem::size_of::<u8>() as u32,
        num: core::ptr::null_mut::<u32>(),
        ops: core::ptr::addr_of!(param_ops_byte),
        elem: unsafe { core::ptr::addr_of_mut!(default_blu.0) as *mut () },
    },
);

static __param_str_default_blu: [u8; 15] = *b"vt.default_blu\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_default_blu: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_default_blu) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_array_ops);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_1422_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1422_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1422_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1422_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1422_6>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_1422_7>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arr: core::ptr::addr_of!(__param_arr_default_blu.0),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_559: [u8; 38] = *b"vt.parmtype=default_blu:array of byte\0";

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_default_blu_560: *mut () = unsafe {
    core::ptr::addr_of_mut!(default_blu.0) as *mut ()
};

/// gotoxy() must verify all boundaries, because the arguments
/// might also be negative. If the given position is out of
/// bounds, the cursor is placed at the nearest margin.
fn gotoxy(vc: *mut vc_data, new_x: i32, new_y: i32) {
    let mut min_y: i32 = 0;
    let mut max_y: i32 = 0;
    if new_x < 0 {
        unsafe {
            (*vc).state.x = 0;
        }
    } else {
        if (new_x as u32) >= unsafe { (*vc).vc_cols } {
            unsafe {
                (*vc).state.x = (*vc).vc_cols.wrapping_sub(1);
            }
        } else {
            unsafe {
                (*vc).state.x = new_x as u32;
            }
        }
    }
    if (unsafe { (*vc).__slate_bits_0.__get_vc_decom() as i32 }) != 0 {
        min_y = unsafe { (*vc).vc_top as i32 };
        max_y = unsafe { (*vc).vc_bottom as i32 };
    } else {
        min_y = 0;
        max_y = unsafe { (*vc).vc_rows as i32 };
    }
    if new_y < min_y {
        unsafe {
            (*vc).state.y = min_y as u32;
        }
    } else {
        if new_y >= max_y {
            unsafe {
                (*vc).state.y = max_y.wrapping_sub(1) as u32;
            }
        } else {
            unsafe {
                (*vc).state.y = new_y as u32;
            }
        }
    }
    unsafe {
        (*vc).vc_pos = (*vc).vc_origin
            .wrapping_add((*vc).state.y.wrapping_mul((*vc).vc_size_row) as u64)
            .wrapping_add(((*vc).state.x << 1i32) as u64);
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

/// for absolute user moves, when decom is set
fn gotoxay(vc: *mut vc_data, new_x: i32, new_y: i32) {
    gotoxy(
        vc,
        new_x,
        (if (unsafe { (*vc).__slate_bits_0.__get_vc_decom() as i32 }) != 0 {
            unsafe { (*vc).vc_top.wrapping_add(new_y as u32) }
        } else {
            new_y as u32
        }) as i32,
    );
}

#[unsafe(no_mangle)]
extern "C" fn scrollback(vc: *mut vc_data) {
    scrolldelta(((unsafe { (*vc).vc_rows }) / 2).wrapping_neg() as i32);
}

#[unsafe(no_mangle)]
extern "C" fn scrollfront(vc: *mut vc_data, mut lines: i32) {
    if lines == 0 {
        lines = ((unsafe { (*vc).vc_rows }) / 2) as i32;
    }
    scrolldelta(lines);
}

fn lf(vc: *mut vc_data) {
    // don't scroll if above bottom of scrolling region, or
    // if below scrolling region
    if unsafe { (*vc).state.y.wrapping_add(1) == (*vc).vc_bottom } {
        unsafe { con_scroll(vc, (*vc).vc_top, (*vc).vc_bottom, SM_UP, 1u32) };
    } else {
        if unsafe { (*vc).state.y < (*vc).vc_rows.wrapping_sub(1) } {
            unsafe {
                (*vc).state.y = (*vc).state.y.wrapping_add(1);
                (*vc).vc_pos = (*vc).vc_pos.wrapping_add((*vc).vc_size_row as u64);
            }
        }
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
    notify_write(vc, b'\n' as u32);
}

fn ri(vc: *mut vc_data) {
    // don't scroll if below top of scrolling region, or
    // if above scrolling region
    if unsafe { (*vc).state.y == (*vc).vc_top } {
        unsafe { con_scroll(vc, (*vc).vc_top, (*vc).vc_bottom, SM_DOWN, 1u32) };
    } else {
        if (unsafe { (*vc).state.y }) > 0 {
            unsafe {
                (*vc).state.y = (*vc).state.y.wrapping_sub(1);
                (*vc).vc_pos = (*vc).vc_pos.wrapping_sub((*vc).vc_size_row as u64);
            }
        }
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

fn cr(vc: *mut vc_data) {
    unsafe {
        (*vc).vc_pos = (*vc).vc_pos.wrapping_sub(((*vc).state.x << 1i32) as u64);
        (*vc).state.x = 0;
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
    notify_write(vc, b'\r' as u32);
}

fn bs(vc: *mut vc_data) {
    if (unsafe { (*vc).state.x }) != 0 {
        unsafe {
            (*vc).vc_pos = (*vc).vc_pos.wrapping_sub(2);
            (*vc).state.x = (*vc).state.x.wrapping_sub(1);
        }
        unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
        notify_write(vc, b'\x08' as u32);
    }
}

fn del(vc: *mut vc_data) {
    // ignored
}

fn csi_J(vc: *mut vc_data, vpar: u32) {
    let mut start: *mut u16 = core::ptr::null_mut();
    let mut count: u32 = 0;
    match vpar {
        CSI_J_CURSOR_TO_END => {
            unsafe {
                vc_uniscr_clear_line(
                    vc,
                    (*vc).state.x,
                    (*vc).vc_cols.wrapping_sub((*vc).state.x),
                )
            };
            unsafe {
                vc_uniscr_clear_lines(
                    vc,
                    (*vc).state.y.wrapping_add(1),
                    (*vc).vc_rows.wrapping_sub((*vc).state.y).wrapping_sub(1),
                )
            };
            count = ((unsafe { (*vc).vc_scr_end.wrapping_sub((*vc).vc_pos) }) >> 1i32)
                as u32;
            start = unsafe { (*vc).vc_pos as *mut u16 };
        }
        CSI_J_START_TO_CURSOR => {
            vc_uniscr_clear_line(vc, 0u32, unsafe { (*vc).state.x.wrapping_add(1) });
            vc_uniscr_clear_lines(vc, 0u32, unsafe { (*vc).state.y });
            count = ((unsafe { (*vc).vc_pos.wrapping_sub((*vc).vc_origin) }) >> 1i32)
                .wrapping_add(1) as u32;
            start = unsafe { (*vc).vc_origin as *mut u16 };
        }
        CSI_J_FULL => {
            flush_scrollback(vc);
            vc_uniscr_clear_lines(vc, 0u32, unsafe { (*vc).vc_rows });
            count = unsafe { (*vc).vc_cols.wrapping_mul((*vc).vc_rows) };
            start = unsafe { (*vc).vc_origin as *mut u16 };
        }
        CSI_J_VISIBLE => {
            vc_uniscr_clear_lines(vc, 0u32, unsafe { (*vc).vc_rows });
            count = unsafe { (*vc).vc_cols.wrapping_mul((*vc).vc_rows) };
            start = unsafe { (*vc).vc_origin as *mut u16 };
        }
        _ => {
            return;
        }
    }
    scr_memsetw(start, unsafe { (*vc).vc_video_erase_char }, 2u32.wrapping_mul(count));
    if con_should_update(vc as *const vc_data) {
        do_update_region(vc, start as u64, count as i32);
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

fn csi_K(vc: *mut vc_data) {
    let mut count: u32 = 0;
    let start: *mut u16 = unsafe { (*vc).vc_pos as *mut u16 };
    let mut offset: i32 = 0;
    match unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) } {
        CSI_K_CURSOR_TO_LINEEND => {
            offset = 0;
            count = unsafe { (*vc).vc_cols.wrapping_sub((*vc).state.x) };
        }
        CSI_K_LINESTART_TO_CURSOR => {
            offset = unsafe { (*vc).state.x.wrapping_neg() as i32 };
            count = unsafe { (*vc).state.x.wrapping_add(1) };
        }
        CSI_K_LINE => {
            offset = unsafe { (*vc).state.x.wrapping_neg() as i32 };
            count = unsafe { (*vc).vc_cols };
        }
        _ => {
            return;
        }
    }
    vc_uniscr_clear_line(
        vc,
        unsafe { (*vc).state.x.wrapping_add(offset as u32) },
        count,
    );
    scr_memsetw(
        start.wrapping_offset(offset as isize),
        unsafe { (*vc).vc_video_erase_char },
        2u32.wrapping_mul(count),
    );
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
    if con_should_update(vc as *const vc_data) {
        do_update_region(
            vc,
            start.wrapping_offset(offset as isize) as u64,
            count as i32,
        );
    }
}

// erase the following count positions
fn csi_X(vc: *mut vc_data) {
    // not vt100?
    let mut __v0: u32;
    let __UNIQUE_ID_v__561: u32 = unsafe {
        *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize)
    };
    let __UNIQUE_ID_l__562: i32 = 1;
    let __UNIQUE_ID_h__563: u32 = unsafe { (*vc).vc_cols.wrapping_sub((*vc).state.x) };
    if statically_true!((__UNIQUE_ID_l__562 as u32) > __UNIQUE_ID_h__563) {
        unsafe { __compiletime_assert_564() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if __types_ok3!(__UNIQUE_ID_v__561, __UNIQUE_ID_l__562, __UNIQUE_ID_h__563) == 0 {
        unsafe { __compiletime_assert_565() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_v__561 >= __UNIQUE_ID_h__563 {
        __UNIQUE_ID_h__563
    } else if __UNIQUE_ID_v__561 <= (__UNIQUE_ID_l__562 as u32) {
        __UNIQUE_ID_l__562 as u32
    } else {
        __UNIQUE_ID_v__561
    };
    let count: u32 = __v0;
    vc_uniscr_clear_line(vc, unsafe { (*vc).state.x }, count);
    unsafe {
        scr_memsetw(
            (*vc).vc_pos as *mut u16,
            (*vc).vc_video_erase_char,
            2u32.wrapping_mul(count),
        )
    };
    if con_should_update(vc as *const vc_data) {
        unsafe {
            (*(*vc).vc_sw).con_clear.unwrap()(vc, (*vc).state.y, (*vc).state.x, count)
        };
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

fn default_attr(vc: *mut vc_data) {
    unsafe {
        (*vc).state.intensity = VCI_NORMAL;
        (*vc).state.italic = false;
        (*vc).state.underline = false;
        (*vc).state.reverse = false;
        (*vc).state.blink = false;
        (*vc).state.color = (*vc).vc_def_color;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rgb {
    r: u8,
    g: u8,
    b: u8,
}

impl rgb {
    const ZERO: Self = Self {
        r: 0u8,
        g: 0u8,
        b: 0u8,
    };
}

fn rgb_from_256(mut i: u32, c: *mut rgb) {
    if i < 8 {
        // Standard colours.
        unsafe {
            (*c).r = (if i & 1 != 0 { 0xaai32 } else { 0x00i32 }) as u8;
            (*c).g = (if i & 2 != 0 { 0xaai32 } else { 0x00i32 }) as u8;
            (*c).b = (if i & 4 != 0 { 0xaai32 } else { 0x00i32 }) as u8;
        }
    } else {
        if i < 16 {
            unsafe {
                (*c).r = (if i & 1 != 0 { 0xffi32 } else { 0x55i32 }) as u8;
                (*c).g = (if i & 2 != 0 { 0xffi32 } else { 0x55i32 }) as u8;
                (*c).b = (if i & 4 != 0 { 0xffi32 } else { 0x55i32 }) as u8;
            }
        } else {
            if i < 232 {
                // 6x6x6 colour cube.
                i = i.wrapping_sub(16);
                unsafe {
                    (*c).b = ((i % 6).wrapping_mul(255) / 6) as u8;
                }
                i /= 6;
                unsafe {
                    (*c).g = ((i % 6).wrapping_mul(255) / 6) as u8;
                }
                i /= 6;
                unsafe {
                    (*c).r = (i.wrapping_mul(255) / 6) as u8;
                }
            } else {
                let __v0: u8 = i.wrapping_mul(10).wrapping_sub(2312) as u8;
                unsafe {
                    (*c).b = __v0;
                    (*c).g = __v0;
                    (*c).r = __v0;
                }
            }
        }
    } // Grayscale ramp.
}

#[unsafe(link_section = ".text.slate_distinct.vt.rgb_foreground")]
extern "C" fn rgb_foreground(vc: *mut vc_data, c: *const rgb) {
    let mut hue: u8 = 0;
    let mut __v0: i32;
    let __UNIQUE_ID_x__566: u8 = unsafe { (*c).r };
    let __UNIQUE_ID_y__567: u8 = unsafe { (*c).g };
    let __UNIQUE_ID_z__568: u8 = unsafe { (*c).b };
    if __types_ok3__3!(__UNIQUE_ID_x__566, __UNIQUE_ID_y__567, __UNIQUE_ID_z__568) == 0 {
        unsafe { __compiletime_assert_569() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__566 as i32)
        > if (__UNIQUE_ID_y__567 as i32) > (__UNIQUE_ID_z__568 as i32) {
            __UNIQUE_ID_y__567 as i32
        } else {
            __UNIQUE_ID_z__568 as i32
        } {
        __UNIQUE_ID_x__566 as i32
    } else if (__UNIQUE_ID_y__567 as i32) > (__UNIQUE_ID_z__568 as i32) {
        __UNIQUE_ID_y__567 as i32
    } else {
        __UNIQUE_ID_z__568 as i32
    };
    let max: u8 = __v0 as u8;
    if (unsafe { (*c).r as i32 }) > (max as i32) / 2 {
        hue = ((hue as i32) | 4) as u8;
    }
    if (unsafe { (*c).g as i32 }) > (max as i32) / 2 {
        hue = ((hue as i32) | 2) as u8;
    }
    if (unsafe { (*c).b as i32 }) > (max as i32) / 2 {
        hue = ((hue as i32) | 1) as u8;
    }
    if (hue as i32) == 7 && (max as i32) <= 0x55 {
        hue = 0;
        unsafe {
            (*vc).state.intensity = VCI_BOLD;
        }
    } else {
        if (max as i32) > 0xaa {
            unsafe {
                (*vc).state.intensity = VCI_BOLD;
            }
        } else {
            unsafe {
                (*vc).state.intensity = VCI_NORMAL;
            }
        }
    }
    unsafe {
        (*vc).state.color = (((*vc).state.color as i32) & 0xf0 | (hue as i32)) as u8;
    }
}

#[unsafe(link_section = ".text.slate_distinct.vt.rgb_background")]
extern "C" fn rgb_background(vc: *mut vc_data, c: *const rgb) {
    // For backgrounds, err on the dark side.
    unsafe {
        (*vc).state.color = (((*vc).state.color as i32) & 0x0f
            | (((*c).r as i32) & 0x80) >> 1i32 | (((*c).g as i32) & 0x80) >> 2i32
            | (((*c).b as i32) & 0x80) >> 3i32) as u8;
    }
}

/// ITU T.416 Higher colour modes. They break the usual properties of SGR codes
/// and thus need to be detected and ignored by hand.
///
/// Subcommands 3 (CMY) and 4 (CMYK) are so insane there's no point in
/// supporting them.
fn vc_t416_color(
    vc: *mut vc_data,
    mut i: i32,
    set_color: Option<unsafe extern "C" fn(*mut vc_data, *const rgb)>,
) -> i32 {
    let mut c: rgb = rgb::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(c) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 3usize) };
    }
    i = i.wrapping_add(1);
    if (i as u32) > unsafe { (*vc).vc_npar } {
        return i;
    }
    if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) }) == 5
        && (i.wrapping_add(1) as u32) <= unsafe { (*vc).vc_npar } {
        // 256 colours
        i = i.wrapping_add(1);
        rgb_from_256(
            unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) },
            core::ptr::addr_of_mut!(c),
        );
    } else {
        if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) }) == 2
            && (i.wrapping_add(3) as u32) <= unsafe { (*vc).vc_npar } {
            // 24 bit
            c.r = unsafe {
                *(*vc).vc_par.as_mut_ptr().wrapping_offset(i.wrapping_add(1) as isize)
                    as u8
            };
            c.g = unsafe {
                *(*vc).vc_par.as_mut_ptr().wrapping_offset(i.wrapping_add(2) as isize)
                    as u8
            };
            c.b = unsafe {
                *(*vc).vc_par.as_mut_ptr().wrapping_offset(i.wrapping_add(3) as isize)
                    as u8
            };
            i = i.wrapping_add(3);
        } else {
            return i;
        }
    }
    unsafe { set_color.unwrap()(vc, core::ptr::addr_of_mut!(c) as *const rgb) };
    i
}

/// console_lock is held
fn csi_m(vc: *mut vc_data) {
    let mut i: i32 = 0;
    i = 0;
    while (i as u32) <= unsafe { (*vc).vc_npar } {
        match unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) } {
            CSI_m_DEFAULT => {
                default_attr(vc); // all attributes off
            }
            CSI_m_BOLD => {
                unsafe {
                    (*vc).state.intensity = VCI_BOLD;
                }
            }
            CSI_m_HALF_BRIGHT => {
                unsafe {
                    (*vc).state.intensity = VCI_HALF_BRIGHT;
                }
            }
            CSI_m_ITALIC => {
                unsafe {
                    (*vc).state.italic = true;
                }
            }
            CSI_m_DOUBLE_UNDERLINE | CSI_m_UNDERLINE => {
                unsafe {
                    (*vc).state.underline = true;
                }
                // No console drivers support double underline, so
                // convert it to a single underline.
            }
            CSI_m_BLINK => {
                unsafe {
                    (*vc).state.blink = true;
                }
            }
            CSI_m_REVERSE => {
                unsafe {
                    (*vc).state.reverse = true;
                }
            }
            CSI_m_PRI_FONT => {
                unsafe {
                    (*vc).vc_translate = set_translate(
                        *(*vc).state.Gx_charset
                            .as_mut_ptr()
                            .wrapping_offset(
                                ((*vc).state.__slate_bits_0.__get_charset() as i32) as isize,
                            ) as u32,
                        vc,
                    );
                }
                // ANSI X3.64-1979 (SCO-ish?)
                // Select primary font, don't display control chars if
                // defined, don't set bit 8 on output.
                unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(0u32) };
                unsafe { (*vc).__slate_bits_0.__set_vc_toggle_meta(0u32) };
            }
            CSI_m_ALT_FONT1 => {
                unsafe {
                    (*vc).vc_translate = set_translate(IBMPC_MAP, vc);
                }
                // ANSI X3.64-1979 (SCO-ish?)
                // Select first alternate font, lets chars < 32 be
                // displayed as ROM chars.
                unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(1u32) };
                unsafe { (*vc).__slate_bits_0.__set_vc_toggle_meta(0u32) };
            }
            CSI_m_ALT_FONT2 => {
                unsafe {
                    (*vc).vc_translate = set_translate(IBMPC_MAP, vc);
                }
                // ANSI X3.64-1979 (SCO-ish?)
                // Select second alternate font, toggle high bit
                // before displaying as ROM char.
                unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(1u32) };
                unsafe { (*vc).__slate_bits_0.__set_vc_toggle_meta(1u32) };
            }
            CSI_m_NORMAL_INTENSITY => {
                unsafe {
                    (*vc).state.intensity = VCI_NORMAL;
                }
            }
            CSI_m_NO_ITALIC => {
                unsafe {
                    (*vc).state.italic = false;
                }
            }
            CSI_m_NO_UNDERLINE => {
                unsafe {
                    (*vc).state.underline = false;
                }
            }
            CSI_m_NO_BLINK => {
                unsafe {
                    (*vc).state.blink = false;
                }
            }
            CSI_m_NO_REVERSE => {
                unsafe {
                    (*vc).state.reverse = false;
                }
            }
            CSI_m_FG_COLOR => {
                i = vc_t416_color(vc, i, Some(rgb_foreground));
            }
            CSI_m_BG_COLOR => {
                i = vc_t416_color(vc, i, Some(rgb_background));
            }
            CSI_m_DEFAULT_FG_COLOR => {
                unsafe {
                    (*vc).state.color = (((*vc).vc_def_color as i32) & 0x0f
                        | ((*vc).state.color as i32) & 0xf0) as u8;
                }
            }
            CSI_m_DEFAULT_BG_COLOR => {
                unsafe {
                    (*vc).state.color = (((*vc).vc_def_color as i32) & 0xf0
                        | ((*vc).state.color as i32) & 0x0f) as u8;
                }
            }
            90..=97 => {
                unsafe {
                    (*vc).state.intensity = VCI_BOLD;
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(i as isize))
                        .wrapping_sub(CSI_m_BRIGHT_FG_COLOR_OFF);
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(i as isize))
                        .wrapping_sub(CSI_m_FG_COLOR_BEG);
                    (*vc).state.color = ((color_table.0[*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(i as isize) as usize] as i32)
                        | ((*vc).state.color as i32) & 0xf0) as u8;
                }
            }
            30..=37 => {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(i as isize))
                        .wrapping_sub(CSI_m_FG_COLOR_BEG);
                    (*vc).state.color = ((color_table.0[*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(i as isize) as usize] as i32)
                        | ((*vc).state.color as i32) & 0xf0) as u8;
                }
            }
            100..=107 => {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(i as isize))
                        .wrapping_sub(CSI_m_BRIGHT_BG_COLOR_OFF);
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(i as isize))
                        .wrapping_sub(CSI_m_BG_COLOR_BEG);
                    (*vc).state.color = ((color_table.0[*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(i as isize) as usize] as i32) << 4i32
                        | ((*vc).state.color as i32) & 0x0f) as u8;
                }
            }
            40..=47 => {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(i as isize))
                        .wrapping_sub(CSI_m_BG_COLOR_BEG);
                    (*vc).state.color = ((color_table.0[*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(i as isize) as usize] as i32) << 4i32
                        | ((*vc).state.color as i32) & 0x0f) as u8;
                }
            }
            _ => {}
        }
        i = i.wrapping_add(1);
    }
    update_attr(vc);
}

fn respond_string(p: *const u8, len: u64, port: *mut tty_port) {
    tty_insert_flip_string(port, p, len);
    unsafe { tty_flip_buffer_push(port) };
}

fn cursor_report(vc: *mut vc_data, tty: *mut tty_struct) {
    let mut buf: __SlateAlign16<[u8; 40]> = __SlateAlign16([0u8; 40]);
    let mut len: i32 = 0;
    len = unsafe {
        sprintf(
            buf.0.as_mut_ptr(),
            c"\x1b[%d;%dR".as_ptr() as *const u8,
            (*vc).state.y
                .wrapping_add(
                    if ((*vc).__slate_bits_0.__get_vc_decom() as i32) != 0 {
                        (*vc).vc_top.wrapping_add(1)
                    } else {
                        1
                    },
                ),
            (*vc).state.x.wrapping_add(1),
        )
    };
    respond_string(buf.0.as_mut_ptr() as *const u8, len as u64, unsafe { (*tty).port });
}

fn status_report(tty: *mut tty_struct) {
    unsafe {
        respond_string(
            teminal_ok.as_ptr() as *const u8,
            strlen(teminal_ok.as_ptr() as *const u8),
            (*tty).port,
        )
    };
}

static teminal_ok: &core::ffi::CStr = c"\x1b[0n";

fn respond_ID(tty: *mut tty_struct) {
    // terminal answer to an ESC-Z or csi0c query.
    unsafe {
        respond_string(
            vt102_id.as_ptr() as *const u8,
            strlen(vt102_id.as_ptr() as *const u8),
            (*tty).port,
        )
    };
}

static vt102_id: &core::ffi::CStr = c"\x1b[?6c";

#[unsafe(no_mangle)]
extern "C" fn mouse_report(tty: *mut tty_struct, butt: i32, mrx: i32, mry: i32) {
    let mut buf: [u8; 8] = [0u8; 8];
    let mut len: i32 = 0;
    len = unsafe {
        sprintf(
            buf.as_mut_ptr(),
            c"\x1b[M%c%c%c".as_ptr() as *const u8,
            ((b' ' as i32).wrapping_add(butt) as u8) as i32,
            ((b'!' as i32).wrapping_add(mrx) as u8) as i32,
            ((b'!' as i32).wrapping_add(mry) as u8) as i32,
        )
    };
    respond_string(buf.as_mut_ptr() as *const u8, len as u64, unsafe { (*tty).port });
}

/// invoked via ioctl(TIOCLINUX) and through set_selection_user
#[unsafe(no_mangle)]
extern "C" fn mouse_reporting() -> i32 {
    unsafe {
        (*vc_cons.0[fg_console as usize].d).__slate_bits_0.__get_vc_report_mouse() as i32
    }
}

/// invoked via ioctl(TIOCLINUX)
fn get_bracketed_paste(tty: *mut tty_struct) -> i32 {
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    unsafe { (*vc).__slate_bits_0.__get_vc_bracketed_paste() as i32 }
}

/// console_lock is held
fn enter_alt_screen(vc: *mut vc_data) {
    let size: u32 = unsafe { (*vc).vc_rows.wrapping_mul((*vc).vc_cols).wrapping_mul(2) };
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_saved_screen }) {
        return;
    } // Already inside an alt-screen
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            kmemdup_noprof(
                ((*vc).vc_origin as *mut u16) as *const (),
                size as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            kmemdup_noprof(
                ((*vc).vc_origin as *mut u16) as *const (),
                size as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
    }
    __v1 = _res;
    __v0 = __v1;
    unsafe {
        (*vc).vc_saved_screen = __v0 as *mut u16;
    }
    if ::slate_support::opaque_is_null(unsafe { (*vc).vc_saved_screen }) {
        return;
    }
    unsafe {
        (*vc).vc_saved_uni_lines = (*vc).vc_uni_lines;
        (*vc).vc_uni_lines = core::ptr::null_mut::<*mut u32>();
        (*vc).vc_saved_rows = (*vc).vc_rows;
        (*vc).vc_saved_cols = (*vc).vc_cols;
    }
    save_cur(vc);
    // clear entire screen
    csi_J(vc, CSI_J_FULL);
}

// console_lock is held
fn leave_alt_screen(vc: *mut vc_data) {
    let mut __v0: u32;
    let __UNIQUE_ID_x__570: u32 = unsafe { (*vc).vc_saved_rows };
    let __UNIQUE_ID_y__571: u32 = unsafe { (*vc).vc_rows };
    if __types_ok!(__UNIQUE_ID_x__570, __UNIQUE_ID_y__571) == 0 {
        unsafe { __compiletime_assert_572() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__570 < __UNIQUE_ID_y__571 {
        __UNIQUE_ID_x__570
    } else {
        __UNIQUE_ID_y__571
    };
    let rows: u32 = __v0;
    let mut __v1: u32;
    let __UNIQUE_ID_x__573: u32 = unsafe { (*vc).vc_saved_cols };
    let __UNIQUE_ID_y__574: u32 = unsafe { (*vc).vc_cols };
    if __types_ok!(__UNIQUE_ID_x__573, __UNIQUE_ID_y__574) == 0 {
        unsafe { __compiletime_assert_575() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__573 < __UNIQUE_ID_y__574 {
        __UNIQUE_ID_x__573
    } else {
        __UNIQUE_ID_y__574
    };
    let cols: u32 = __v1;
    let mut src: *mut u16 = core::ptr::null_mut();
    let mut dest: *mut u16 = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(unsafe { (*vc).vc_saved_screen }) {
        return;
    } // Not inside an alt-screen
    for r in 0..rows {
        src = unsafe {
            (*vc).vc_saved_screen
                .wrapping_offset(r.wrapping_mul((*vc).vc_saved_cols) as isize)
        };
        dest = unsafe {
            ((*vc).vc_origin as *mut u16)
                .wrapping_offset(r.wrapping_mul((*vc).vc_cols) as isize)
        };
        unsafe {
            memcpy(dest as *mut (), src as *const (), 2u32.wrapping_mul(cols) as u64)
        };
    }
    // If the console was resized while in the alternate screen,
    // resize the saved unicode buffer to the current dimensions.
    // On allocation failure new_uniscr is NULL, causing the old
    // buffer to be freed and vc_uni_lines to be lazily rebuilt
    // via vc_uniscr_check() when next needed.
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_saved_uni_lines })
        && unsafe {
            (*vc).vc_saved_rows != (*vc).vc_rows || (*vc).vc_saved_cols != (*vc).vc_cols
        } {
        let new_uniscr: *mut *mut u32 = unsafe {
            vc_uniscr_alloc((*vc).vc_cols, (*vc).vc_rows)
        };
        if !::slate_support::opaque_is_null(new_uniscr) {
            unsafe {
                vc_uniscr_copy_area(
                    new_uniscr,
                    (*vc).vc_cols,
                    (*vc).vc_rows,
                    (*vc).vc_saved_uni_lines,
                    cols,
                    0u32,
                    rows,
                )
            };
        }
        vc_uniscr_free(unsafe { (*vc).vc_saved_uni_lines });
        unsafe {
            (*vc).vc_saved_uni_lines = new_uniscr;
        }
    }
    vc_uniscr_set(vc, unsafe { (*vc).vc_saved_uni_lines });
    unsafe {
        (*vc).vc_saved_uni_lines = core::ptr::null_mut::<*mut u32>();
    }
    restore_cur(vc);
    // Update the entire screen
    if con_should_update(vc as *const vc_data) {
        do_update_region(
            vc,
            unsafe { (*vc).vc_origin },
            ((unsafe { (*vc).vc_screenbuf_size }) / 2) as i32,
        );
    }
    unsafe { kfree((*vc).vc_saved_screen as *const ()) };
    unsafe {
        (*vc).vc_saved_screen = core::ptr::null_mut::<u16>();
    }
}

/// console_lock is held
fn csi_DEC_hl(vc: *mut vc_data, on_off: bool) {
    let mut i: u32 = 0;
    i = 0;
    while i <= unsafe { (*vc).vc_npar } {
        '__slate_break_0: {
            match unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) } {
                CSI_DEC_hl_CURSOR_KEYS => {
                    if on_off {
                        set_kbd!(vc, decckm);
                    } else {
                        clr_kbd!(vc, decckm);
                    }
                }
                CSI_DEC_hl_132_COLUMNS => {
                    break '__slate_break_0; // unimplemented
                }
                CSI_DEC_hl_REVERSE_VIDEO => {
                    if (unsafe { (*vc).__slate_bits_0.__get_vc_decscnm() as i32 })
                        != (on_off as i32) {
                        unsafe { (*vc).__slate_bits_0.__set_vc_decscnm(on_off as u32) };
                        invert_screen(
                            vc,
                            0i32,
                            unsafe { (*vc).vc_screenbuf_size as i32 },
                            false,
                        );
                        update_attr(vc);
                    }
                }
                CSI_DEC_hl_ORIGIN_MODE => {
                    unsafe { (*vc).__slate_bits_0.__set_vc_decom(on_off as u32) };
                    gotoxay(vc, 0i32, 0i32);
                }
                CSI_DEC_hl_AUTOWRAP => {
                    unsafe { (*vc).__slate_bits_0.__set_vc_decawm(on_off as u32) };
                }
                CSI_DEC_hl_AUTOREPEAT => {
                    if on_off {
                        set_kbd!(vc, decarm);
                    } else {
                        clr_kbd!(vc, decarm);
                    }
                }
                CSI_DEC_hl_MOUSE_X10 => {
                    unsafe {
                        (*vc).__slate_bits_0
                            .__set_vc_report_mouse((on_off as i32) as u32)
                    };
                }
                CSI_DEC_hl_SHOW_CURSOR => {
                    unsafe { (*vc).__slate_bits_0.__set_vc_deccm(on_off as u32) };
                }
                CSI_DEC_hl_MOUSE_VT200 => {
                    let __t0 = (if on_off { 2i32 } else { 0i32 }) as u32;
                    unsafe { (*vc).__slate_bits_0.__set_vc_report_mouse(__t0) };
                }
                CSI_DEC_hl_BRACKETED_PASTE => {
                    unsafe {
                        (*vc).__slate_bits_0.__set_vc_bracketed_paste(on_off as u32)
                    };
                }
                CSI_DEC_hl_ALT_SCREEN => {
                    if on_off {
                        enter_alt_screen(vc);
                    } else {
                        leave_alt_screen(vc);
                    }
                }
                _ => {}
            }
        }
        i = i.wrapping_add(1);
    }
}

/// console_lock is held
fn csi_hl(vc: *mut vc_data, on_off: bool) {
    let mut i: u32 = 0;
    i = 0;
    while i <= unsafe { (*vc).vc_npar } {
        match unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(i as isize) } {
            CSI_hl_DISPLAY_CTRL => {
                // ANSI modes set/reset
                unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(on_off as u32) };
            }
            CSI_hl_INSERT => {
                unsafe { (*vc).__slate_bits_0.__set_vc_decim(on_off as u32) };
            }
            CSI_hl_AUTO_NL => {
                if on_off {
                    set_kbd!(vc, lnm);
                } else {
                    clr_kbd!(vc, lnm);
                }
            }
            _ => {}
        }
        i = i.wrapping_add(1);
    }
}

// csi_RSB - csi+] (Right Square Bracket) handler
//
// These are linux console private sequences.
//
// console_lock is held
fn csi_RSB(vc: *mut vc_data) {
    match unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) } {
        CSI_RSB_COLOR_FOR_UNDERLINE => {
            if (unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 }) != 0
                && (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) })
                    < 16 {
                unsafe {
                    (*vc).vc_ulcolor = color_table.0[*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize) as usize];
                }
                if unsafe { (*vc).state.underline } {
                    update_attr(vc);
                }
            }
        }
        CSI_RSB_COLOR_FOR_HALF_BRIGHT => {
            if (unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 }) != 0
                && (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) })
                    < 16 {
                unsafe {
                    (*vc).vc_halfcolor = color_table.0[*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize) as usize];
                }
                if (unsafe { (*vc).state.intensity }) == VCI_HALF_BRIGHT {
                    update_attr(vc);
                }
            }
        }
        CSI_RSB_MAKE_CUR_COLOR_DEFAULT => {
            unsafe {
                (*vc).vc_def_color = (*vc).vc_attr;
            }
            if (unsafe { (*vc).vc_hi_font_mask as i32 }) == 0x100 {
                unsafe {
                    (*vc).vc_def_color = (((*vc).vc_def_color as i32) >> 1i32) as u8;
                }
            }
            default_attr(vc);
            update_attr(vc);
        }
        CSI_RSB_BLANKING_INTERVAL => {
            let mut __v1: u32;
            let __UNIQUE_ID_x__576: u32 = unsafe {
                *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize)
            };
            let __UNIQUE_ID_y__577: u32 = 60;
            if __types_ok!(__UNIQUE_ID_x__576, __UNIQUE_ID_y__577) == 0 {
                unsafe { __compiletime_assert_578() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v1 = if __UNIQUE_ID_x__576 < __UNIQUE_ID_y__577 {
                __UNIQUE_ID_x__576
            } else {
                __UNIQUE_ID_y__577
            };
            unsafe {
                blankinterval = __v1.wrapping_mul(60) as i32;
            }
            poke_blanked_console();
        }
        CSI_RSB_BELL_FREQUENCY => {
            if (unsafe { (*vc).vc_npar }) >= 1 {
                unsafe {
                    (*vc).vc_bell_pitch = *(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize);
                }
            } else {
                unsafe {
                    (*vc).vc_bell_pitch = DEFAULT_BELL_PITCH as u32;
                }
            }
        }
        CSI_RSB_BELL_DURATION => {
            if (unsafe { (*vc).vc_npar }) >= 1 {
                unsafe {
                    (*vc).vc_bell_duration = (if *(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize) < 2000 {
                        msecs_to_jiffies(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize),
                        )
                    } else {
                        0u64
                    }) as u32;
                }
            } else {
                unsafe {
                    (*vc).vc_bell_duration = DEFAULT_BELL_DURATION as u32;
                }
            }
        }
        CSI_RSB_BRING_CONSOLE_TO_FRONT => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) }) >= 1
                && vc_cons_allocated(
                    unsafe {
                        (*(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize))
                            .wrapping_sub(1)
                    },
                ) != 0 {
                set_console(
                    unsafe {
                        (*(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize))
                            .wrapping_sub(1) as i32
                    },
                );
            }
        }
        CSI_RSB_UNBLANK => {
            poke_blanked_console();
        }
        CSI_RSB_VESA_OFF_INTERVAL => {
            let mut __v2: u32;
            let __UNIQUE_ID_x__579: u32 = unsafe {
                *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize)
            };
            let __UNIQUE_ID_y__580: u32 = 60;
            if __types_ok!(__UNIQUE_ID_x__579, __UNIQUE_ID_y__580) == 0 {
                unsafe { __compiletime_assert_581() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v2 = if __UNIQUE_ID_x__579 < __UNIQUE_ID_y__580 {
                __UNIQUE_ID_x__579
            } else {
                __UNIQUE_ID_y__580
            };
            unsafe {
                vesa_off_interval = __v2.wrapping_mul(60).wrapping_mul(HZ as u32) as i32;
            }
        }
        CSI_RSB_BRING_PREV_CONSOLE_TO_FRONT => {
            set_console(unsafe { last_console });
        }
        CSI_RSB_CURSOR_BLINK_INTERVAL => {
            if (unsafe { (*vc).vc_npar }) >= 1
                && (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) })
                    >= 50
                && (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) })
                    <= ((USHRT_MAX as i32) as u32) {
                unsafe {
                    (*vc).vc_cur_blink_ms = *(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize) as u16;
                }
            } else {
                unsafe {
                    (*vc).vc_cur_blink_ms = DEFAULT_CURSOR_BLINK_MS as u16;
                }
            }
        }
        _ => {}
    }
}

// console_lock is held
fn csi_at(vc: *mut vc_data, mut nr: u32) {
    let mut __v0: u32;
    let __UNIQUE_ID_v__582: u32 = nr;
    let __UNIQUE_ID_l__583: i32 = 1;
    let __UNIQUE_ID_h__584: u32 = unsafe { (*vc).vc_cols.wrapping_sub((*vc).state.x) };
    if statically_true!((__UNIQUE_ID_l__583 as u32) > __UNIQUE_ID_h__584) {
        unsafe { __compiletime_assert_585() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if __types_ok3!(__UNIQUE_ID_v__582, __UNIQUE_ID_l__583, __UNIQUE_ID_h__584) == 0 {
        unsafe { __compiletime_assert_586() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_v__582 >= __UNIQUE_ID_h__584 {
        __UNIQUE_ID_h__584
    } else if __UNIQUE_ID_v__582 <= (__UNIQUE_ID_l__583 as u32) {
        __UNIQUE_ID_l__583 as u32
    } else {
        __UNIQUE_ID_v__582
    };
    nr = __v0;
    insert_char(vc, nr);
}

// console_lock is held
fn csi_L(vc: *mut vc_data) {
    let mut __v0: u32;
    let __UNIQUE_ID_v__587: u32 = unsafe {
        *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize)
    };
    let __UNIQUE_ID_l__588: i32 = 1;
    let __UNIQUE_ID_h__589: u32 = unsafe { (*vc).vc_rows.wrapping_sub((*vc).state.y) };
    if statically_true!((__UNIQUE_ID_l__588 as u32) > __UNIQUE_ID_h__589) {
        unsafe { __compiletime_assert_590() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if __types_ok3!(__UNIQUE_ID_v__587, __UNIQUE_ID_l__588, __UNIQUE_ID_h__589) == 0 {
        unsafe { __compiletime_assert_591() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_v__587 >= __UNIQUE_ID_h__589 {
        __UNIQUE_ID_h__589
    } else if __UNIQUE_ID_v__587 <= (__UNIQUE_ID_l__588 as u32) {
        __UNIQUE_ID_l__588 as u32
    } else {
        __UNIQUE_ID_v__587
    };
    let nr: u32 = __v0;
    unsafe { con_scroll(vc, (*vc).state.y, (*vc).vc_bottom, SM_DOWN, nr) };
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

// console_lock is held
fn csi_P(vc: *mut vc_data) {
    let mut __v0: u32;
    let __UNIQUE_ID_v__592: u32 = unsafe {
        *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize)
    };
    let __UNIQUE_ID_l__593: i32 = 1;
    let __UNIQUE_ID_h__594: u32 = unsafe { (*vc).vc_cols.wrapping_sub((*vc).state.x) };
    if statically_true!((__UNIQUE_ID_l__593 as u32) > __UNIQUE_ID_h__594) {
        unsafe { __compiletime_assert_595() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if __types_ok3!(__UNIQUE_ID_v__592, __UNIQUE_ID_l__593, __UNIQUE_ID_h__594) == 0 {
        unsafe { __compiletime_assert_596() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_v__592 >= __UNIQUE_ID_h__594 {
        __UNIQUE_ID_h__594
    } else if __UNIQUE_ID_v__592 <= (__UNIQUE_ID_l__593 as u32) {
        __UNIQUE_ID_l__593 as u32
    } else {
        __UNIQUE_ID_v__592
    };
    let nr: u32 = __v0;
    delete_char(vc, nr);
}

// console_lock is held
fn csi_M(vc: *mut vc_data) {
    let mut __v0: u32;
    let __UNIQUE_ID_v__597: u32 = unsafe {
        *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize)
    };
    let __UNIQUE_ID_l__598: i32 = 1;
    let __UNIQUE_ID_h__599: u32 = unsafe { (*vc).vc_rows.wrapping_sub((*vc).state.y) };
    if statically_true!((__UNIQUE_ID_l__598 as u32) > __UNIQUE_ID_h__599) {
        unsafe { __compiletime_assert_600() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if __types_ok3!(__UNIQUE_ID_v__597, __UNIQUE_ID_l__598, __UNIQUE_ID_h__599) == 0 {
        unsafe { __compiletime_assert_601() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_v__597 >= __UNIQUE_ID_h__599 {
        __UNIQUE_ID_h__599
    } else if __UNIQUE_ID_v__597 <= (__UNIQUE_ID_l__598 as u32) {
        __UNIQUE_ID_l__598 as u32
    } else {
        __UNIQUE_ID_v__597
    };
    let nr: u32 = __v0;
    unsafe { con_scroll(vc, (*vc).state.y, (*vc).vc_bottom, SM_UP, nr) };
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

/// console_lock is held (except via vc_init->reset_terminal
fn save_cur(vc: *mut vc_data) {
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!((*vc).saved_state) as *mut (),
            core::ptr::addr_of_mut!((*vc).state) as *const (),
            core::mem::size_of::<vc_state>() as u64,
        )
    };
}

/// console_lock is held
fn restore_cur(vc: *mut vc_data) {
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!((*vc).state) as *mut (),
            core::ptr::addr_of_mut!((*vc).saved_state) as *const (),
            core::mem::size_of::<vc_state>() as u64,
        )
    };
    unsafe { gotoxy(vc, (*vc).state.x as i32, (*vc).state.y as i32) };
    unsafe {
        (*vc).vc_translate = set_translate(
            *(*vc).state.Gx_charset
                .as_mut_ptr()
                .wrapping_offset(
                    ((*vc).state.__slate_bits_0.__get_charset() as i32) as isize,
                ) as u32,
            vc,
        );
    }
    update_attr(vc);
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

// enum vc_ctl_state - control characters state of a vt
//
// @ESnormal:		initial state, no control characters parsed
// @ESesc:		ESC parsed
// @ESsquare:		CSI parsed -- modifiers/parameters/ctrl chars expected
// @ESgetpars:		CSI parsed -- parameters/ctrl chars expected
// @ESgetsubpars:	CSI m parsed -- subparameters expected
// @ESfunckey:		CSI [ parsed
// @EShash:		ESC # parsed
// @ESsetG0:		ESC ( parsed
// @ESsetG1:		ESC ) parsed
// @ESpercent:		ESC % parsed
// @EScsiignore:	CSI [0x20-0x3f] parsed
// @ESnonstd:		OSC parsed
// @ESpalette:		OSC P parsed
// @ESosc:		OSC [0-9] parsed
// @ESANSI_first:	first state for ignoring ansi control sequences
// @ESapc:		ESC _ parsed
// @ESpm:		ESC ^ parsed
// @ESdcs:		ESC P parsed
// @ESANSI_last:	last state for ignoring ansi control sequences
/// console_lock is held (except via vc_init())
fn reset_terminal(vc: *mut vc_data, do_clear: i32) {
    let mut i: u32 = 0;
    unsafe {
        (*vc).vc_top = 0;
        (*vc).vc_bottom = (*vc).vc_rows;
        (*vc).vc_state = ESnormal;
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_priv(EPecma) };
    unsafe {
        (*vc).vc_translate = set_translate(LAT1_MAP, vc);
        *(*vc).state.Gx_charset.as_mut_ptr().wrapping_offset(0 as isize) = LAT1_MAP
            as u8;
        *(*vc).state.Gx_charset.as_mut_ptr().wrapping_offset(1 as isize) = GRAF_MAP
            as u8;
    }
    unsafe { (*vc).state.__slate_bits_0.__set_charset(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_report_mouse(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_bracketed_paste(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_utf(default_utf8 as u8) };
    unsafe {
        (*vc).vc_utf_count = 0;
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_toggle_meta(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_decscnm(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_decom(0u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_decawm(1u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_deccm(global_cursor_default as u32) };
    unsafe { (*vc).__slate_bits_0.__set_vc_decim(0u32) };
    if !::slate_support::opaque_is_null(unsafe { (*vc).vc_saved_screen }) {
        unsafe { kfree((*vc).vc_saved_screen as *const ()) };
        unsafe {
            (*vc).vc_saved_screen = core::ptr::null_mut::<u16>();
        }
        vc_uniscr_free(unsafe { (*vc).vc_saved_uni_lines });
        unsafe {
            (*vc).vc_saved_uni_lines = core::ptr::null_mut::<*mut u32>();
            (*vc).vc_saved_rows = 0;
            (*vc).vc_saved_cols = 0;
        }
    }
    unsafe { vt_reset_keyboard((*vc).vc_num as u32) };
    unsafe {
        (*vc).vc_cursor_type = cur_default as u32;
        (*vc).vc_complement_mask = (*vc).vc_s_complement_mask;
    }
    default_attr(vc);
    update_attr(vc);
    bitmap_zero(unsafe { (*vc).vc_tab_stop.as_mut_ptr() }, VC_TABSTOPS_COUNT);
    i = 0;
    while i < VC_TABSTOPS_COUNT {
        set_bit(i as i64, unsafe { (*vc).vc_tab_stop.as_mut_ptr() });
        i = i.wrapping_add(8);
    }
    unsafe {
        (*vc).vc_bell_pitch = DEFAULT_BELL_PITCH as u32;
        (*vc).vc_bell_duration = DEFAULT_BELL_DURATION as u32;
        (*vc).vc_cur_blink_ms = DEFAULT_CURSOR_BLINK_MS as u16;
    }
    gotoxy(vc, 0i32, 0i32);
    save_cur(vc);
    if do_clear != 0 {
        csi_J(vc, CSI_J_VISIBLE);
    }
}

fn vc_setGx(vc: *mut vc_data, which: u32, c: u8) {
    let charset: *mut u8 = unsafe {
        (*vc).state.Gx_charset.as_mut_ptr().wrapping_offset(which as isize)
    };
    match c as i32 {
        48 => {
            unsafe {
                *charset = GRAF_MAP as u8;
            }
        }
        66 => {
            unsafe {
                *charset = LAT1_MAP as u8;
            }
        }
        85 => {
            unsafe {
                *charset = IBMPC_MAP as u8;
            }
        }
        75 => {
            unsafe {
                *charset = USER_MAP as u8;
            }
        }
        _ => {}
    }
    if (unsafe { (*vc).state.__slate_bits_0.__get_charset() }) == which {
        unsafe {
            (*vc).vc_translate = set_translate(*charset as u32, vc);
        }
    }
}

fn ansi_control_string(state: u32) -> bool {
    state >= ESANSI_first && state <= ESANSI_last
}

// Handle ascii characters in control sequences and change states accordingly.
// E.g. ESC sets the state of vc to ESesc.
//
// Returns: true if @c handled.
fn handle_ascii(tty: *mut tty_struct, vc: *mut vc_data, c: u8) -> bool {
    match c as i32 {
        0 => {
            return true;
        }
        7 => {
            if ansi_control_string(unsafe { (*vc).vc_state }) {
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
            } else {
                if (unsafe { (*vc).vc_bell_duration }) != 0 {
                    unsafe { kd_mksound((*vc).vc_bell_pitch, (*vc).vc_bell_duration) };
                }
            }
            return true;
        }
        8 => {
            bs(vc);
            return true;
        }
        9 => {
            unsafe {
                (*vc).vc_pos = (*vc).vc_pos.wrapping_sub(((*vc).state.x << 1i32) as u64);
            }
            let mut __v0: u32;
            let __UNIQUE_ID_x__602: u32 = unsafe { (*vc).vc_cols.wrapping_sub(1) };
            let __UNIQUE_ID_y__603: u32 = VC_TABSTOPS_COUNT;
            if __types_ok!(__UNIQUE_ID_x__602, __UNIQUE_ID_y__603) == 0 {
                unsafe { __compiletime_assert_604() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = if __UNIQUE_ID_x__602 < __UNIQUE_ID_y__603 {
                __UNIQUE_ID_x__602
            } else {
                __UNIQUE_ID_y__603
            };
            unsafe {
                (*vc).state.x = find_next_bit(
                    (*vc).vc_tab_stop.as_mut_ptr() as *const u64,
                    __v0 as u64,
                    (*vc).state.x.wrapping_add(1) as u64,
                ) as u32;
            }
            if (unsafe { (*vc).state.x }) >= VC_TABSTOPS_COUNT {
                unsafe {
                    (*vc).state.x = (*vc).vc_cols.wrapping_sub(1);
                }
            }
            unsafe {
                (*vc).vc_pos = (*vc).vc_pos.wrapping_add(((*vc).state.x << 1i32) as u64);
            }
            notify_write(vc, b'\t' as u32);
            return true;
        }
        10..=12 => {
            lf(vc);
            if is_kbd!(vc, lnm) == 0 {
                return true;
            }
            cr(vc);
            return true;
        }
        13 => {
            cr(vc);
            return true;
        }
        14 => {
            unsafe { (*vc).state.__slate_bits_0.__set_charset(1u32) };
            unsafe {
                (*vc).vc_translate = set_translate(
                    *(*vc).state.Gx_charset.as_mut_ptr().wrapping_offset(1 as isize)
                        as u32,
                    vc,
                );
            }
            unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(1u32) };
            return true;
        }
        15 => {
            unsafe { (*vc).state.__slate_bits_0.__set_charset(0u32) };
            unsafe {
                (*vc).vc_translate = set_translate(
                    *(*vc).state.Gx_charset.as_mut_ptr().wrapping_offset(0 as isize)
                        as u32,
                    vc,
                );
            }
            unsafe { (*vc).__slate_bits_0.__set_vc_disp_ctrl(0u32) };
            return true;
        }
        24 | 26 => {
            unsafe {
                (*vc).vc_state = ESnormal;
            }
            return true;
        }
        27 => {
            unsafe {
                (*vc).vc_state = ESesc;
            }
            return true;
        }
        127 => {
            del(vc);
            return true;
        }
        155 => {
            unsafe {
                (*vc).vc_state = ESsquare;
            }
            return true;
        }
        _ => {}
    }
    false
}

/// Handle a character (@c) following an ESC (when @vc is in the ESesc state).
/// E.g. previous ESC with @c == '[' here yields the ESsquare state (that is:
/// CSI).
fn handle_esc(tty: *mut tty_struct, vc: *mut vc_data, c: u8) {
    unsafe {
        (*vc).vc_state = ESnormal;
    }
    match c as i32 {
        91 => {
            unsafe {
                (*vc).vc_state = ESsquare;
            }
        }
        93 => {
            unsafe {
                (*vc).vc_state = ESnonstd;
            }
        }
        95 => {
            unsafe {
                (*vc).vc_state = ESapc;
            }
        }
        94 => {
            unsafe {
                (*vc).vc_state = ESpm;
            }
        }
        37 => {
            unsafe {
                (*vc).vc_state = ESpercent;
            }
        }
        69 => {
            cr(vc);
            lf(vc);
        }
        77 => {
            ri(vc);
        }
        68 => {
            lf(vc);
        }
        72 => {
            if (unsafe { (*vc).state.x }) < VC_TABSTOPS_COUNT {
                unsafe { set_bit((*vc).state.x as i64, (*vc).vc_tab_stop.as_mut_ptr()) };
            }
        }
        80 => {
            unsafe {
                (*vc).vc_state = ESdcs;
            }
        }
        90 => {
            respond_ID(tty);
        }
        55 => {
            save_cur(vc);
        }
        56 => {
            restore_cur(vc);
        }
        40 => {
            unsafe {
                (*vc).vc_state = ESsetG0;
            }
        }
        41 => {
            unsafe {
                (*vc).vc_state = ESsetG1;
            }
        }
        35 => {
            unsafe {
                (*vc).vc_state = EShash;
            }
        }
        99 => {
            reset_terminal(vc, 1i32);
        }
        62 => {
            clr_kbd!(vc, kbdapplic); // Numeric keypad
        }
        61 => {
            set_kbd!(vc, kbdapplic); // Appl. keypad
        }
        _ => {}
    }
}

/// Handle special DEC control sequences ("ESC [ ? parameters char"). Parameters
/// are in @vc->vc_par and the char is in @c here.
fn csi_DEC(tty: *mut tty_struct, vc: *mut vc_data, c: u8) {
    match c as i32 {
        104 => {
            csi_DEC_hl(vc, true);
        }
        108 => {
            csi_DEC_hl(vc, false);
        }
        99 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) != 0 {
                unsafe {
                    (*vc).vc_cursor_type = CUR_MAKE!(
                        *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize),
                        *(*vc).vc_par.as_mut_ptr().wrapping_offset(2 as isize)
                    );
                }
            } else {
                unsafe {
                    (*vc).vc_cursor_type = cur_default as u32;
                }
            }
        }
        109 => {
            unsafe { clear_selection() };
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) != 0 {
                unsafe {
                    (*vc).vc_complement_mask = (*(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(0 as isize) << 8i32
                        | *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize)) as u16;
                }
            } else {
                unsafe {
                    (*vc).vc_complement_mask = (*vc).vc_s_complement_mask;
                }
            }
        }
        110 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 5 {
                status_report(tty);
            } else {
                if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) })
                    == 6 {
                    cursor_report(vc, tty);
                }
            }
        }
        _ => {}
    }
}

/// Handle Control Sequence Introducer control characters. That is
/// "ESC [ parameters char". Parameters are in @vc->vc_par and the char is in
/// @c here.
fn csi_ECMA(tty: *mut tty_struct, vc: *mut vc_data, c: u8) {
    match c as i32 {
        71 | 96 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) != 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_sub(1);
                }
            }
            unsafe {
                gotoxy(
                    vc,
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) as i32,
                    (*vc).state.y as i32,
                )
            };
        }
        65 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            unsafe {
                gotoxy(
                    vc,
                    (*vc).state.x as i32,
                    (*vc).state.y
                        .wrapping_sub(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        ) as i32,
                )
            };
        }
        66 | 101 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            unsafe {
                gotoxy(
                    vc,
                    (*vc).state.x as i32,
                    (*vc).state.y
                        .wrapping_add(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        ) as i32,
                )
            };
        }
        67 | 97 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            unsafe {
                gotoxy(
                    vc,
                    (*vc).state.x
                        .wrapping_add(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        ) as i32,
                    (*vc).state.y as i32,
                )
            };
        }
        68 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            unsafe {
                gotoxy(
                    vc,
                    (*vc).state.x
                        .wrapping_sub(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        ) as i32,
                    (*vc).state.y as i32,
                )
            };
        }
        69 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            gotoxy(
                vc,
                0i32,
                unsafe {
                    (*vc).state.y
                        .wrapping_add(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        ) as i32
                },
            );
        }
        70 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            gotoxy(
                vc,
                0i32,
                unsafe {
                    (*vc).state.y
                        .wrapping_sub(
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize),
                        ) as i32
                },
            );
        }
        100 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) != 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_sub(1);
                }
            }
            unsafe {
                gotoxay(
                    vc,
                    (*vc).state.x as i32,
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) as i32,
                )
            };
        }
        72 | 102 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) != 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_sub(1);
                }
            }
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) }) != 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(1 as isize))
                        .wrapping_sub(1);
                }
            }
            unsafe {
                gotoxay(
                    vc,
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) as i32,
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) as i32,
                )
            };
        }
        74 => {
            csi_J(vc, unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) });
        }
        75 => {
            csi_K(vc);
        }
        76 => {
            csi_L(vc);
        }
        77 => {
            csi_M(vc);
        }
        80 => {
            csi_P(vc);
        }
        99 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                respond_ID(tty);
            }
        }
        103 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0
                && (unsafe { (*vc).state.x }) < VC_TABSTOPS_COUNT {
                unsafe { set_bit((*vc).state.x as i64, (*vc).vc_tab_stop.as_mut_ptr()) };
            } else {
                if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) })
                    == 3 {
                    bitmap_zero(
                        unsafe { (*vc).vc_tab_stop.as_mut_ptr() },
                        VC_TABSTOPS_COUNT,
                    );
                }
            }
        }
        104 => {
            csi_hl(vc, true);
        }
        108 => {
            csi_hl(vc, false);
        }
        109 => {
            csi_m(vc);
        }
        110 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 5 {
                status_report(tty);
            } else {
                if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) })
                    == 6 {
                    cursor_report(vc, tty);
                }
            }
        }
        113 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) < 4 {
                unsafe {
                    vt_set_led_state(
                        (*vc).vc_num as u32,
                        (if *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) < 3 {
                            *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize)
                        } else {
                            4u32
                        }) as i32,
                    )
                };
            } // DECLL - but only 3 leds
            // map 0,1,2,3 to 0,1,2,4
        }
        114 => {
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_add(1);
                }
            }
            if (unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) }) == 0 {
                unsafe {
                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize) = (*vc).vc_rows;
                }
            }
            // Minimum allowed region is 2 lines
            if unsafe {
                *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize)
                    < *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize)
                    && *(*vc).vc_par.as_mut_ptr().wrapping_offset(1 as isize)
                        <= (*vc).vc_rows
            } {
                unsafe {
                    (*vc).vc_top = (*(*vc).vc_par
                            .as_mut_ptr()
                            .wrapping_offset(0 as isize))
                        .wrapping_sub(1);
                    (*vc).vc_bottom = *(*vc).vc_par
                        .as_mut_ptr()
                        .wrapping_offset(1 as isize);
                }
                gotoxay(vc, 0i32, 0i32);
            }
        }
        115 => {
            save_cur(vc);
        }
        117 => {
            restore_cur(vc);
        }
        88 => {
            csi_X(vc);
        }
        64 => {
            csi_at(
                vc,
                unsafe { *(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize) },
            );
        }
        93 => {
            csi_RSB(vc);
        }
        _ => {}
    }
}

fn vc_reset_params(vc: *mut vc_data) {
    unsafe {
        memset(
            (*vc).vc_par.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u32; 16]>() as u64,
        )
    };
    unsafe {
        (*vc).vc_npar = 0;
    }
}

/// console_lock is held
fn do_con_trol(tty: *mut tty_struct, vc: *mut vc_data, c: u8) {
    // Control characters can be used in the _middle_
    // of an escape sequence, aside from ANSI control strings.
    if ansi_control_string(unsafe { (*vc).vc_state })
        && (c as i32) >= (ASCII_IGNORE_FIRST as i32)
        && (c as i32) <= (ASCII_IGNORE_LAST as i32) {
        return;
    }
    if handle_ascii(tty, vc, c) {
        return;
    }
    let mut __t0: i64 = unsafe {
        match (*vc).vc_state {
            ESesc => 0,
            ESnonstd => 1,
            ESpalette => 2,
            ESsquare => 3,
            ESgetpars => 4,
            ESgetsubpars => 5,
            EScsiignore => 6,
            ESpercent => 7,
            ESfunckey => 8,
            EShash => 9,
            ESsetG0 => 10,
            ESsetG1 => 11,
            ESapc => 12,
            ESosc => 13,
            ESpm => 14,
            ESdcs => 15,
            _ => 16,
        }
    };
    loop {
        match __t0 {
            0 => {
                handle_esc(tty, vc, c); // ESC
                return;
            }
            1 => {
                match c as i32 {
                    80 => {
                        vc_reset_params(vc); // palette escape sequence
                        unsafe {
                            (*vc).vc_state = ESpalette;
                        }
                        return;
                    }
                    82 => {
                        reset_palette(vc); // reset palette
                    }
                    48..=57 => {
                        unsafe {
                            (*vc).vc_state = ESosc;
                        }
                        return;
                    }
                    _ => {}
                } // ESC ] aka OSC
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                return;
            }
            2 => {
                if isxdigit!(c) {
                    let __v1: u32 = unsafe { hex_to_bin(c) as u32 };
                    let __v2: u32 = unsafe { (*vc).vc_npar };
                    unsafe {
                        (*vc).vc_npar = __v2.wrapping_add(1);
                        *(*vc).vc_par.as_mut_ptr().wrapping_offset(__v2 as isize) = __v1;
                    }
                    if (unsafe { (*vc).vc_npar }) == 7 {
                        let mut i: i32 = unsafe {
                            (*(*vc).vc_par.as_mut_ptr().wrapping_offset(0 as isize))
                                .wrapping_mul(3) as i32
                        };
                        let mut j: i32 = 1;
                        let __v3: i32 = j;
                        j = __v3.wrapping_add(1);
                        unsafe {
                            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(i as isize) = 16u32
                                .wrapping_mul(
                                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(__v3 as isize),
                                ) as u8;
                        }
                        let __v4: i32 = j;
                        j = __v4.wrapping_add(1);
                        let __v5: i32 = i;
                        i = __v5.wrapping_add(1);
                        unsafe {
                            *(*vc).vc_palette
                                .as_mut_ptr()
                                .wrapping_offset(__v5 as isize) = (*(*vc).vc_palette
                                    .as_mut_ptr()
                                    .wrapping_offset(__v5 as isize) as u32)
                                .wrapping_add(
                                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(__v4 as isize),
                                ) as u8;
                        }
                        let __v6: i32 = j;
                        j = __v6.wrapping_add(1);
                        unsafe {
                            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(i as isize) = 16u32
                                .wrapping_mul(
                                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(__v6 as isize),
                                ) as u8;
                        }
                        let __v7: i32 = j;
                        j = __v7.wrapping_add(1);
                        let __v8: i32 = i;
                        i = __v8.wrapping_add(1);
                        unsafe {
                            *(*vc).vc_palette
                                .as_mut_ptr()
                                .wrapping_offset(__v8 as isize) = (*(*vc).vc_palette
                                    .as_mut_ptr()
                                    .wrapping_offset(__v8 as isize) as u32)
                                .wrapping_add(
                                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(__v7 as isize),
                                ) as u8;
                        }
                        let __v9: i32 = j;
                        j = __v9.wrapping_add(1);
                        unsafe {
                            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(i as isize) = 16u32
                                .wrapping_mul(
                                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(__v9 as isize),
                                ) as u8;
                            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(i as isize) = (*(*vc).vc_palette
                                    .as_mut_ptr()
                                    .wrapping_offset(i as isize) as u32)
                                .wrapping_add(
                                    *(*vc).vc_par.as_mut_ptr().wrapping_offset(j as isize),
                                ) as u8;
                        }
                        set_palette(vc);
                        unsafe {
                            (*vc).vc_state = ESnormal;
                        }
                    }
                } else {
                    unsafe {
                        (*vc).vc_state = ESnormal;
                    }
                } // ESC ] P aka OSC P
                return;
            }
            3 => {
                vc_reset_params(vc); // ESC [ aka CSI, parameters or modifiers expected
                unsafe {
                    (*vc).vc_state = ESgetpars;
                }
                match c as i32 {
                    91 => {
                        unsafe {
                            (*vc).vc_state = ESfunckey;
                        } // Function key
                        return;
                    }
                    63 => {
                        unsafe { (*vc).__slate_bits_0.__set_vc_priv(EPdec) };
                        return;
                    }
                    62 => {
                        unsafe { (*vc).__slate_bits_0.__set_vc_priv(EPgt) };
                        return;
                    }
                    61 => {
                        unsafe { (*vc).__slate_bits_0.__set_vc_priv(EPeq) };
                        return;
                    }
                    60 => {
                        unsafe { (*vc).__slate_bits_0.__set_vc_priv(EPlt) };
                        return;
                    }
                    _ => {}
                }
                unsafe { (*vc).__slate_bits_0.__set_vc_priv(EPecma) };
                __t0 = 4;
                continue;
            }
            4 => {
                '__slate_break_11: {
                    match c as i32 {
                        58 => {
                            if (unsafe {
                                *(*vc).vc_par
                                    .as_mut_ptr()
                                    .wrapping_offset((*vc).vc_npar as isize)
                            }) == CSI_m_FG_COLOR
                                || (unsafe {
                                    *(*vc).vc_par
                                        .as_mut_ptr()
                                        .wrapping_offset((*vc).vc_npar as isize)
                                }) == CSI_m_BG_COLOR
                                || (unsafe {
                                    *(*vc).vc_par
                                        .as_mut_ptr()
                                        .wrapping_offset((*vc).vc_npar as isize)
                                }) == CSI_m_UNDERLINE_COLOR {
                                unsafe {
                                    (*vc).vc_state = ESgetsubpars;
                                }
                            } else {
                                break '__slate_break_11;
                            } // ITU-T T.416 color subparameters
                            if (unsafe { (*vc).vc_npar })
                                < (NPAR.wrapping_sub(1) as u32) {
                                unsafe {
                                    (*vc).vc_npar = (*vc).vc_npar.wrapping_add(1);
                                }
                                return;
                            }
                        }
                        59 => {
                            if (unsafe { (*vc).vc_npar })
                                < (NPAR.wrapping_sub(1) as u32) {
                                unsafe {
                                    (*vc).vc_npar = (*vc).vc_npar.wrapping_add(1);
                                }
                                return;
                            }
                        }
                        48..=57 => {
                            unsafe {
                                *(*vc).vc_par
                                    .as_mut_ptr()
                                    .wrapping_offset((*vc).vc_npar as isize) = (*(*vc).vc_par
                                        .as_mut_ptr()
                                        .wrapping_offset((*vc).vc_npar as isize))
                                    .wrapping_mul(10);
                                *(*vc).vc_par
                                    .as_mut_ptr()
                                    .wrapping_offset((*vc).vc_npar as isize) = (*(*vc).vc_par
                                        .as_mut_ptr()
                                        .wrapping_offset((*vc).vc_npar as isize))
                                    .wrapping_add((c as i32).wrapping_sub(b'0' as i32) as u32);
                            }
                            return;
                        }
                        _ => {}
                    }
                } // ESC [ aka CSI, parameters expected
                if (c as i32) >= (ASCII_CSI_IGNORE_FIRST as i32)
                    && (c as i32) <= (ASCII_CSI_IGNORE_LAST as i32) {
                    unsafe {
                        (*vc).vc_state = EScsiignore;
                    }
                    return;
                }
                // parameters done, handle the control char @c
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                match unsafe { (*vc).__slate_bits_0.__get_vc_priv() as i32 } {
                    1 => {
                        csi_DEC(tty, vc, c);
                        return;
                    }
                    0 => {
                        csi_ECMA(tty, vc, c);
                        return;
                    }
                    _ => {
                        return;
                    }
                }
                __t0 = 5;
                continue;
            }
            5 => {
                match c as i32 {
                    58 | 59 => {
                        if (unsafe { (*vc).vc_npar }) < (NPAR.wrapping_sub(1) as u32) {
                            unsafe {
                                (*vc).vc_npar = (*vc).vc_npar.wrapping_add(1);
                            }
                            return;
                        }
                    }
                    48..=57 => {
                        unsafe {
                            *(*vc).vc_par
                                .as_mut_ptr()
                                .wrapping_offset((*vc).vc_npar as isize) = (*(*vc).vc_par
                                    .as_mut_ptr()
                                    .wrapping_offset((*vc).vc_npar as isize))
                                .wrapping_mul(10);
                            *(*vc).vc_par
                                .as_mut_ptr()
                                .wrapping_offset((*vc).vc_npar as isize) = (*(*vc).vc_par
                                    .as_mut_ptr()
                                    .wrapping_offset((*vc).vc_npar as isize))
                                .wrapping_add((c as i32).wrapping_sub(b'0' as i32) as u32);
                        }
                        return;
                    }
                    _ => {}
                } // ESC [ 38/48/58, subparameters expected
                if (c as i32) >= (ASCII_CSI_IGNORE_FIRST as i32)
                    && (c as i32) <= (ASCII_CSI_IGNORE_LAST as i32) {
                    unsafe {
                        (*vc).vc_state = EScsiignore;
                    }
                    return;
                }
                // parameters done, handle the control char @c
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                match unsafe { (*vc).__slate_bits_0.__get_vc_priv() as i32 } {
                    1 => {
                        csi_DEC(tty, vc, c);
                        return;
                    }
                    0 => {
                        csi_ECMA(tty, vc, c);
                        return;
                    }
                    _ => {
                        return;
                    }
                }
                __t0 = 6;
                continue;
            }
            6 => {
                if (c as i32) >= (ASCII_CSI_IGNORE_FIRST as i32)
                    && (c as i32) <= (ASCII_CSI_IGNORE_LAST as i32) {
                    return;
                }
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                return;
            }
            7 => {
                unsafe {
                    (*vc).vc_state = ESnormal;
                } // ESC %
                match c as i32 {
                    64 => {
                        unsafe {
                            (*vc).__slate_bits_0.__set_vc_utf(0u8)
                        }; // defined in ISO 2022
                        return;
                    }
                    56 | 71 => {
                        unsafe {
                            (*vc).__slate_bits_0.__set_vc_utf(1u8)
                        }; // prelim official escape code
                        // retained for compatibility
                        return;
                    }
                    _ => {}
                }
                return;
            }
            8 => {
                unsafe {
                    (*vc).vc_state = ESnormal;
                } // ESC [ [ aka CSI [
                return;
            }
            9 => {
                unsafe {
                    (*vc).vc_state = ESnormal;
                } // ESC #
                if (c as i32) == (b'8' as i32) {
                    // DEC screen alignment test. kludge :-)
                    unsafe {
                        (*vc).vc_video_erase_char = (((*vc).vc_video_erase_char as i32)
                            & 0xff00 | (b'E' as i32)) as u16;
                    }
                    csi_J(vc, CSI_J_VISIBLE);
                    unsafe {
                        (*vc).vc_video_erase_char = (((*vc).vc_video_erase_char as i32)
                            & 0xff00 | (b' ' as i32)) as u16;
                    }
                    if con_should_update(vc as *const vc_data) {
                        do_update_region(
                            vc,
                            unsafe { (*vc).vc_origin },
                            ((unsafe { (*vc).vc_screenbuf_size }) / 2) as i32,
                        );
                    }
                }
                return;
            }
            10 => {
                vc_setGx(vc, 0u32, c); // ESC (
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                return;
            }
            11 => {
                vc_setGx(vc, 1u32, c); // ESC )
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                return;
            }
            12 => {
                return; // ESC _
            }
            13 => {
                return; // ESC ] [0-9] aka OSC [0-9]
            }
            14 => {
                return; // ESC ^
            }
            15 => {
                return; // ESC P
            }
            16 => {
                unsafe {
                    (*vc).vc_state = ESnormal;
                }
                break;
            }
            _ => {
                break;
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vc_draw_region {
    from: u64,
    to: u64,
    x: i32,
}

impl vc_draw_region {
    const ZERO: Self = Self {
        from: 0u64,
        to: 0u64,
        x: 0i32,
    };
}

fn con_flush(vc: *mut vc_data, draw: &mut vc_draw_region) {
    if (*draw).x < 0 {
        return;
    }
    unsafe {
        (*(*vc).vc_sw).con_putcs
            .unwrap()(
            vc,
            ((*draw).from as *mut u16) as *const u16,
            (((*draw).to as *mut u16).offset_from(((*draw).from as *mut u16) as *mut u16)
                as i64) as u32,
            (*vc).state.y,
            (*draw).x as u32,
        )
    };
    (*draw).x = -1;
}

fn vc_translate_ascii(vc: *const vc_data, mut c: i32) -> i32 {
    if IS_ENABLED__2!() != 0 {
        if (unsafe { (*vc).__slate_bits_0.__get_vc_toggle_meta() as i32 }) != 0 {
            c |= 0x80;
        }
        return unsafe { *(*vc).vc_translate.wrapping_offset(c as isize) as i32 };
    }
    c
}

/// vc_sanitize_unicode - Replace invalid Unicode code points with ``U+FFFD``
/// @c: the received code point
fn vc_sanitize_unicode(c: i32) -> i32 {
    if c >= 0xd800 && c <= 0xdfff {
        return 0xfffd;
    }
    c
}

/// vc_translate_unicode - Combine UTF-8 into Unicode in &vc_data.vc_utf_char
/// @vc: virtual console
/// @c: UTF-8 byte to translate
/// @rescan: set to true iff @c wasn't consumed here and needs to be re-processed
///
/// * &vc_data.vc_utf_char is the being-constructed Unicode code point.
/// * &vc_data.vc_utf_count is the number of continuation bytes still expected to
///   arrive.
/// * &vc_data.vc_npar is the number of continuation bytes arrived so far.
///
/// Return:
/// * %-1 - Input OK so far, @c consumed, further bytes expected.
/// * %0xFFFD - Possibility 1: input invalid, @c may have been consumed (see
///             desc. of @rescan). Possibility 2: input OK, @c consumed,
///             ``U+FFFD`` is the resulting code point. ``U+FFFD`` is valid,
///             ``REPLACEMENT CHARACTER``.
/// * otherwise - Input OK, @c consumed, resulting code point returned.
fn vc_translate_unicode(vc: *mut vc_data, mut c: i32, rescan: &mut bool) -> i32 {
    // Continuation byte received
    '__slate_break_0: {
        '__slate_break_1: {
            if c & 0xc0 == 0x80 {
                // Unexpected continuation byte?
                if (unsafe { (*vc).vc_utf_count }) == 0 {
                    break '__slate_break_0;
                }
                unsafe {
                    (*vc).vc_utf_char = (*vc).vc_utf_char << 6i32 | c & 0x3f;
                    (*vc).vc_npar = (*vc).vc_npar.wrapping_add(1);
                }
                let __v2: u8 = unsafe {
                    ((*vc).vc_utf_count as i32).wrapping_sub(1) as u8
                };
                unsafe {
                    (*vc).vc_utf_count = __v2;
                }
                if __v2 != 0 {
                    break '__slate_break_1;
                }
                // Got a whole character
                c = unsafe { (*vc).vc_utf_char };
                // Reject overlong sequences
                if (c as u32)
                    <= utf8_length_changes.0[unsafe {
                        (*vc).vc_npar.wrapping_sub(1) as usize
                    }]
                    || (c as u32)
                        > utf8_length_changes.0[unsafe { (*vc).vc_npar as usize }] {
                    break '__slate_break_0;
                }
                return vc_sanitize_unicode(c);
            }
            // Single ASCII byte or first byte of a sequence received
            if (unsafe { (*vc).vc_utf_count }) != 0 {
                // A continuation byte was expected
                *rescan = true;
                unsafe {
                    (*vc).vc_utf_count = 0;
                }
                break '__slate_break_0;
            }
            // Nothing to do if an ASCII byte was received
            if c <= 0x7f {
                return c;
            }
            // First byte of a multibyte sequence received
            unsafe {
                (*vc).vc_npar = 0;
            }
            if c & 0xe0 == 0xc0 {
                unsafe {
                    (*vc).vc_utf_count = 1;
                    (*vc).vc_utf_char = c & 0x1f;
                }
            } else {
                if c & 0xf0 == 0xe0 {
                    unsafe {
                        (*vc).vc_utf_count = 2;
                        (*vc).vc_utf_char = c & 0x0f;
                    }
                } else {
                    if c & 0xf8 == 0xf0 {
                        unsafe {
                            (*vc).vc_utf_count = 3;
                            (*vc).vc_utf_char = c & 0x07;
                        }
                    } else {
                        break '__slate_break_0;
                    }
                }
            }
        }
        return -1;
    }
    0xfffd
}

static utf8_length_changes: __SlateAlign16<[u32; 4]> = __SlateAlign16(
    [0x7fu32, 0x7ffu32, 0xffffu32, 0x10ffffu32],
);

fn vc_translate(vc: *mut vc_data, c: &mut i32, rescan: &mut bool) -> i32 {
    // Do no translation at all in control states
    if (unsafe { (*vc).vc_state }) != ESnormal {
        return *c;
    }
    if (unsafe { (*vc).__slate_bits_0.__get_vc_utf() as i32 }) != 0
        && (unsafe { (*vc).__slate_bits_0.__get_vc_disp_ctrl() as i32 }) == 0 {
        let __v0: i32 = vc_translate_unicode(vc, *c, rescan);
        *c = __v0;
        return __v0;
    }
    // no utf or alternate charset mode
    vc_translate_ascii(vc as *const vc_data, *c)
}

fn vc_invert_attr(vc: *const vc_data) -> u8 {
    if (unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 }) == 0 {
        return ((unsafe { (*vc).vc_attr as i32 }) ^ 0x08) as u8;
    }
    if (unsafe { (*vc).vc_hi_font_mask as i32 }) == 0x100 {
        return ((unsafe { (*vc).vc_attr as i32 }) & 0x11
            | ((unsafe { (*vc).vc_attr as i32 }) & 0xe0) >> 4i32
            | ((unsafe { (*vc).vc_attr as i32 }) & 0x0e) << 4i32) as u8;
    }
    ((unsafe { (*vc).vc_attr as i32 }) & 0x88
        | ((unsafe { (*vc).vc_attr as i32 }) & 0x70) >> 4i32
        | ((unsafe { (*vc).vc_attr as i32 }) & 0x07) << 4i32) as u8
}

fn vc_is_control(vc: *mut vc_data, tc: i32, c: i32) -> bool {
    // A bitmap for codes <32. A bit of 1 indicates that the code
    // corresponding to that bit number invokes some special action (such
    // as cursor movement) and should not be displayed as a glyph unless
    // the disp_ctrl mode is explicitly enabled.
    // Cannot be overridden by disp_ctrl
    if (unsafe { (*vc).vc_state }) != ESnormal {
        return true;
    }
    if tc == 0 {
        return true;
    }
    // If the original code was a control character we only allow a glyph
    // to be displayed if the code is not normally used (such as for cursor
    // movement) or if the disp_ctrl mode has been explicitly enabled.
    // Certain characters (as given by the CTRL_ALWAYS bitmap) are always
    // displayed as control characters, as the console would be pretty
    // useless without them; to display an arbitrary font position use the
    // direct-to-font zone in UTF-8 mode.
    if (c as u64) < BITS_PER_TYPE__2!() {
        if (unsafe { (*vc).__slate_bits_0.__get_vc_disp_ctrl() as i32 }) != 0 {
            return (unsafe { CTRL_ALWAYS as u64 }) & BIT!(c) != 0;
        } else {
            return (unsafe { (*vc).__slate_bits_0.__get_vc_utf() as i32 }) != 0
                || (unsafe { CTRL_ACTION as u64 }) & BIT!(c) != 0;
        }
    }
    if c == (ASCII_DEL as i32)
        && (unsafe { (*vc).__slate_bits_0.__get_vc_disp_ctrl() as i32 }) == 0 {
        return true;
    }
    if c == (ASCII_EXT_CSI as i32) {
        return true;
    }
    false
}

static CTRL_ACTION: u32 = (1u64 << (ASCII_NULL as i32)
    | (((core::mem::size_of::<__SlateRecord_vt_c_3046>() as i32) as u64)
        .wrapping_add(
            ((1i32 as u64)
                    << 8u64
                        .wrapping_mul(core::mem::size_of::<u64>() as u64)
                        .wrapping_sub(1u64)
                        .wrapping_sub((((-1i32 as u64) < (1i32 as u64)) as i32) as u64))
                .wrapping_sub(1u64)
                .wrapping_add(
                    (1i32 as u64)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u64>() as u64)
                            .wrapping_sub(1u64)
                            .wrapping_sub(
                                (((-1i32 as u64) < (1i32 as u64)) as i32) as u64,
                            ),
                ) << (ASCII_BELL as i32)
                & ((1i32 as u64)
                        << 8u64
                            .wrapping_mul(core::mem::size_of::<u64>() as u64)
                            .wrapping_sub(1u64)
                            .wrapping_sub(
                                (((-1i32 as u64) < (1i32 as u64)) as i32) as u64,
                            ))
                    .wrapping_sub(1u64)
                    .wrapping_add(
                        (1i32 as u64)
                            << 8u64
                                .wrapping_mul(core::mem::size_of::<u64>() as u64)
                                .wrapping_sub(1u64)
                                .wrapping_sub(
                                    (((-1i32 as u64) < (1i32 as u64)) as i32) as u64,
                                ),
                    )
                    >> (core::mem::size_of::<u64>() as u64)
                        .wrapping_mul(8u64)
                        .wrapping_sub(1u64)
                        .wrapping_sub(ASCII_SHIFTIN as u64),
        ) as u64) | 1u64 << (ASCII_CANCEL as i32) | 1u64 << (ASCII_SUBSTITUTE as i32)
    | 1u64 << (ASCII_ESCAPE as i32)) as u32;

static CTRL_ALWAYS: u32 = (1u64 << (ASCII_NULL as i32) | 1u64 << (ASCII_BACKSPACE as i32)
    | 1u64 << (ASCII_LINEFEED as i32) | 1u64 << (ASCII_SHIFTIN as i32)
    | 1u64 << (ASCII_SHIFTOUT as i32) | 1u64 << (ASCII_CAR_RET as i32)
    | 1u64 << (ASCII_FORMFEED as i32) | 1u64 << (ASCII_ESCAPE as i32)) as u32;

fn vc_con_rewind(vc: *mut vc_data) {
    if (unsafe { (*vc).state.x }) != 0
        && (unsafe { (*vc).__slate_bits_0.__get_vc_need_wrap() as i32 }) == 0 {
        unsafe {
            (*vc).vc_pos = (*vc).vc_pos.wrapping_sub(2);
            (*vc).state.x = (*vc).state.x.wrapping_sub(1);
        }
    }
    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(0u32) };
}

fn vc_process_ucs(vc: *mut vc_data, c: &mut i32, tc: &mut i32) -> i32 {
    let mut prev_c: u32 = 0;
    let curr_c: u32 = *c as u32;
    let w: u32 = unsafe { ucs_get_width(curr_c) };
    if likely!(w == 1) != 0 {
        return 1;
    }
    if w == 2 {
        // The Unicode screen memory is allocated only when
        // required. This is one such case as we need to remember
        // which displayed characters are double-width.
        vc_uniscr_check(vc);
        return 2;
    }
    // From here curr_c is known to be zero-width.
    if (unsafe { ucs_get_width(vc_uniscr_getc(vc, -2i32)) }) == 2 {
        // Let's merge this zero-width code point with the preceding
        // double-width code point by replacing the existing
        // zero-width space padding. To do so we rewind one column
        // and pretend this has a width of 1.
        // We give the legacy display the same initial space padding.
        vc_con_rewind(vc);
        *tc = b' ' as i32;
        return 1;
    }
    // From here the preceding character, if any, must be single-width.
    prev_c = vc_uniscr_getc(vc, -1i32);
    if curr_c == (UCS_VS16 as u32) && prev_c != 0 {
        // VS16 (U+FE0F) is special. It typically turns the preceding
        // single-width character into a double-width one. Let it
        // have a width of 1 effectively making the combination with
        // the preceding character double-width.
        *tc = b' ' as i32;
        return 1;
    }
    // try recomposition
    prev_c = unsafe { ucs_recompose(prev_c, curr_c) };
    if prev_c != 0 {
        vc_con_rewind(vc);
        let __v0: i32 = prev_c as i32;
        *c = __v0;
        *tc = __v0;
        return 1;
    }
    // Otherwise zero-width code points are ignored.
    0
}

fn vc_get_glyph(vc: *mut vc_data, mut tc: i32) -> i32 {
    let glyph: i32 = unsafe { conv_uni_to_pc(vc, tc as i64) };
    let charmask: u16 = (if (unsafe { (*vc).vc_hi_font_mask }) != 0 {
        0x1ffi32
    } else {
        0xffi32
    }) as u16;
    if glyph & !(charmask as i32) == 0 {
        return glyph;
    }
    if glyph == -1 {
        return -1;
    } // nothing to display
    // Glyph not found
    if ((unsafe { (*vc).__slate_bits_0.__get_vc_utf() as i32 }) == 0
        || (unsafe { (*vc).__slate_bits_0.__get_vc_disp_ctrl() as i32 }) != 0
        || tc < 128) && tc & !(charmask as i32) == 0 {
        // In legacy mode use the glyph we get by a 1:1 mapping.
        // This would make absolutely no sense with Unicode in mind, but do this for
        // ASCII characters since a font may lack Unicode mapping info and we don't
        // want to end up with having question marks only.
        return tc;
    }
    // The Unicode screen memory is allocated only when required.
    // This is one such case: we're about to "cheat" with the displayed
    // character meaning the simple screen buffer won't hold the original
    // information, whereas the Unicode screen buffer always does.
    vc_uniscr_check(vc);
    // Try getting a simpler fallback character.
    tc = unsafe { ucs_get_fallback(tc as u32) as i32 };
    if tc != 0 {
        return vc_get_glyph(vc, tc);
    }
    // Display U+FFFD (Unicode Replacement Character).
    unsafe { conv_uni_to_pc(vc, UCS_REPLACEMENT as i64) }
}

fn vc_con_write_normal(
    vc: *mut vc_data,
    mut tc: i32,
    mut c: i32,
    draw: &mut vc_draw_region,
) -> i32 {
    let mut next_c: i32 = 0;
    let mut vc_attr: u8 = unsafe { (*vc).vc_attr };
    let himask: u16 = unsafe { (*vc).vc_hi_font_mask };
    let mut width: u8 = 1;
    let mut inverse: bool = false;
    '__slate_break_0: {
        if (unsafe { (*vc).__slate_bits_0.__get_vc_utf() as i32 }) != 0
            && (unsafe { (*vc).__slate_bits_0.__get_vc_disp_ctrl() as i32 }) == 0 {
            width = vc_process_ucs(vc, &mut c, &mut tc) as u8;
            if width == 0 {
                break '__slate_break_0;
            }
        }
        // Now try to find out how to display it
        tc = vc_get_glyph(vc, tc);
        if tc == -1 {
            return -1;
        } // nothing to display
        if tc < 0 {
            inverse = true;
            tc = unsafe { conv_uni_to_pc(vc, b'?' as i64) };
            if tc < 0 {
                tc = b'?' as i32;
            }
            vc_attr = vc_invert_attr(vc as *const vc_data);
            con_flush(vc, draw);
        }
        next_c = c;
        loop {
            if (unsafe { (*vc).__slate_bits_0.__get_vc_need_wrap() as i32 }) != 0
                || (unsafe { (*vc).__slate_bits_0.__get_vc_decim() as i32 }) != 0 {
                con_flush(vc, draw);
            }
            if (unsafe { (*vc).__slate_bits_0.__get_vc_need_wrap() as i32 }) != 0 {
                cr(vc);
                lf(vc);
            }
            if (unsafe { (*vc).__slate_bits_0.__get_vc_decim() as i32 }) != 0 {
                insert_char(vc, 1u32);
            }
            vc_uniscr_putc(vc, next_c as u32);
            if himask != 0 {
                tc = (if tc & 0x100 != 0 { himask as i32 } else { 0 }) | tc & 0xff;
            }
            tc |= (vc_attr as i32) << 8i32 & !(himask as i32);
            unsafe {
                scr_writew__2!(tc, (*vc).vc_pos as *mut u16);
            }
            if con_should_update(vc as *const vc_data) && (*draw).x < 0 {
                (*draw).x = unsafe { (*vc).state.x as i32 };
                (*draw).from = unsafe { (*vc).vc_pos };
            }
            if unsafe { (*vc).state.x == (*vc).vc_cols.wrapping_sub(1) } {
                unsafe {
                    (*vc).__slate_bits_0
                        .__set_vc_need_wrap((*vc).__slate_bits_0.__get_vc_decawm())
                };
                (*draw).to = unsafe { (*vc).vc_pos.wrapping_add(2) };
            } else {
                unsafe {
                    (*vc).state.x = (*vc).state.x.wrapping_add(1);
                }
                let __v1: u64 = unsafe { (*vc).vc_pos.wrapping_add(2) };
                unsafe {
                    (*vc).vc_pos = __v1;
                }
                (*draw).to = __v1;
            }
            let __v2: u8 = (width as i32).wrapping_sub(1) as u8;
            width = __v2;
            if __v2 == 0 {
                break;
            }
            // A space is printed in the second column
            tc = unsafe { conv_uni_to_pc(vc, b' ' as i64) };
            if tc < 0 {
                tc = b' ' as i32;
            }
            // Store a zero-width space in the Unicode screen given that
            // the previous code point is semantically double width.
            next_c = UCS_ZWS;
        }
    }
    notify_write(vc, c as u32);
    if inverse {
        con_flush(vc, draw);
    }
    0
}

/// acquires console_lock
fn do_con_write(tty: *mut tty_struct, mut buf: *const u8, mut count: i32) -> i32 {
    let mut draw: vc_draw_region = vc_draw_region {
        x: -1,
        ..vc_draw_region::ZERO
    };
    let mut c: i32 = 0;
    let mut tc: i32 = 0;
    let mut n: i32 = 0;
    let mut currcons: u32 = 0;
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    let mut param: vt_notifier_param = vt_notifier_param::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(param) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut rescan: bool = false;
    if in_interrupt!() != 0 {
        return count;
    }
    let mut __UNIQUE_ID_guard_605: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_605) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    currcons = unsafe { (*vc).vc_num as u32 };
    if vc_cons_allocated(currcons) == 0 {
        // could this happen?
        let __ret_do_once: bool = true;
        let mut __v1: i64;
        let __ret_cond: bool = __ret_do_once;
        let mut __ret_once: bool = false;
        if unlikely!(__ret_cond) != 0 && unlikely!(!unsafe { __already_done }) != 0 {
            unsafe {
                __already_done = true;
            }
            __ret_once = true;
        }
        __v1 = __ret_once as i64;
        if __v1 != 0 {
            printk_index_wrap!(
                c"\x014con_write: tty %d not allocated\n".as_ptr() as *mut u8,
                currcons.wrapping_add(1)
            );
        }
        __ret_do_once as i64;
        return 0;
    }
    // undraw cursor first
    if con_is_fg(vc as *const vc_data) {
        hide_cursor(vc);
    }
    param.vc = vc;
    '__slate_break_3: while !unsafe { (*tty).flow.stopped } && count != 0 {
        let orig: u8 = unsafe { *buf };
        buf = buf.wrapping_offset(1 as isize);
        n = n.wrapping_add(1);
        count = count.wrapping_sub(1);
        loop {
            c = orig as i32;
            rescan = false;
            tc = vc_translate(vc, &mut c, &mut rescan);
            if tc == -1 {
                continue '__slate_break_3;
            }
            param.c = tc as u32;
            if (unsafe {
                atomic_notifier_call_chain(
                    core::ptr::addr_of_mut!(vt_notifier_list),
                    VT_PREWRITE as u64,
                    core::ptr::addr_of_mut!(param) as *mut (),
                )
            }) == NOTIFY_STOP {
                continue '__slate_break_3;
            }
            if vc_is_control(vc, tc, c) {
                con_flush(vc, &mut draw);
                do_con_trol(tty, vc, orig);
                continue '__slate_break_3;
            }
            if vc_con_write_normal(vc, tc, c, &mut draw) < 0 {
                continue '__slate_break_3;
            }
            if !rescan {
                break;
            }
        }
    }
    con_flush(vc, &mut draw);
    notify_update(vc);
    n
}

#[unsafe(link_section = ".data..once")]
static mut __already_done: bool = unsafe { core::mem::zeroed() };

/// This is the console switching callback.
///
/// Doing console switching in a process context allows
/// us to do the switches asynchronously (needed when we want
/// to switch due to a keyboard interrupt).  Synchronization
/// with other console code and prevention of re-entrancy is
/// ensured with console_lock.
#[unsafe(link_section = ".text.slate_distinct.vt.console_callback")]
extern "C" fn console_callback(ignored: *mut work_struct) {
    let mut __UNIQUE_ID_guard_606: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_606) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if (unsafe { want_console }) >= 0 {
        if (unsafe { want_console != fg_console })
            && vc_cons_allocated(unsafe { want_console as u32 }) != 0 {
            hide_cursor(unsafe { vc_cons.0[fg_console as usize].d });
            unsafe { change_console(vc_cons.0[want_console as usize].d) };
            // we only changed when the console had already
            // been allocated - a new console is not created
            // in an interrupt routine
        }
        unsafe {
            want_console = -1;
        }
    }
    if (unsafe { do_poke_blanked_console }) != 0 {
        // do not unblank for a LED change
        unsafe {
            do_poke_blanked_console = 0;
        }
        poke_blanked_console();
    }
    if (unsafe { scrollback_delta }) != 0 {
        let vc: *mut vc_data = unsafe { vc_cons.0[fg_console as usize].d };
        unsafe { clear_selection() };
        if (unsafe { (*vc).vc_mode as i32 }) == KD_TEXT
            && (unsafe { (*(*vc).vc_sw).con_scrolldelta }) != None {
            unsafe { (*(*vc).vc_sw).con_scrolldelta.unwrap()(vc, scrollback_delta) };
        }
        unsafe {
            scrollback_delta = 0;
        }
    }
    if (unsafe { blank_timer_expired }) != 0 {
        do_blank_screen(0i32);
        unsafe {
            blank_timer_expired = 0;
        }
    }
    notify_update(unsafe { vc_cons.0[fg_console as usize].d });
}

#[unsafe(no_mangle)]
extern "C" fn set_console(nr: i32) -> i32 {
    let vc: *mut vc_data = unsafe { vc_cons.0[fg_console as usize].d };
    if vc_cons_allocated(nr as u32) == 0 || unsafe { vt_dont_switch }
        || (unsafe { (*vc).vt_mode.mode as i32 }) == VT_AUTO
            && (unsafe { (*vc).vc_mode as i32 }) == KD_GRAPHICS {
        // Console switch will fail in console_callback() or
        // change_console() so there is no point scheduling
        // the callback
        //
        // Existing set_console() users don't check the return
        // value so this shouldn't break anything
        return EINVAL.wrapping_neg();
    }
    unsafe {
        want_console = nr;
    }
    schedule_console_callback();
    0
}

#[unsafe(no_mangle)]
static mut console_driver: *mut tty_driver = unsafe { core::mem::zeroed() };

/// vt_kmsg_redirect() - sets/gets the kernel message console
/// @new: the new virtual terminal number or -1 if the console should stay
/// 	unchanged
///
/// By default, the kernel messages are always printed on the current virtual
/// console. However, the user may modify that default with the
/// %TIOCL_SETKMSGREDIRECT ioctl call.
///
/// This function sets the kernel message console to be @new. It returns the old
/// virtual console number. The virtual terminal number %0 (both as parameter and
/// return value) means no redirection (i.e. always printed on the currently
/// active console).
///
/// The parameter -1 means that only the current console is returned, but the
/// value is not modified. You may use the macro vt_get_kmsg_redirect() in that
/// case to make the code more understandable.
///
/// When the kernel is compiled without %CONFIG_VT_CONSOLE, this function ignores
/// the parameter and always returns %0.
#[unsafe(no_mangle)]
extern "C" fn vt_kmsg_redirect(new: i32) -> i32 {
    if new != -1 {
        let mut __v0: i32;
        let __ai_ptr: *mut i32 = core::ptr::addr_of_mut!(kmsg_con);
        kcsan_mb!();
        instrument_atomic_read_write(
            __ai_ptr as *const (),
            core::mem::size_of::<i32>() as u64,
        );
        let mut __v1: i32;
        let mut __ret: i32 = new;
        match (const { core::mem::size_of::<i32>() }) as u64 {
            1 => {
                unsafe {
                    core::arch::asm!(
                        "xchgb {0:l}, ({1:r})",
                        inlateout(reg) __ret => __ret,
                        in(reg) __ai_ptr,
                        options(nostack, att_syntax),
                    );
                }
            }
            2 => {
                unsafe {
                    core::arch::asm!(
                        "xchgw {0:x}, ({1:r})",
                        inlateout(reg) __ret => __ret,
                        in(reg) __ai_ptr,
                        options(nostack, att_syntax),
                    );
                }
            }
            4 => {
                unsafe {
                    core::arch::asm!(
                        "xchgl {0:e}, ({1:r})",
                        inlateout(reg) __ret => __ret,
                        in(reg) __ai_ptr,
                        options(nostack, att_syntax),
                    );
                }
            }
            8 => {
                unsafe {
                    core::arch::asm!(
                        "xchgq {0:r}, ({1:r})",
                        inlateout(reg) __ret => __ret,
                        in(reg) __ai_ptr,
                        options(nostack, att_syntax),
                    );
                }
            }
            _ => {
                unsafe { __xchg_wrong_size() };
            }
        }
        __v1 = __ret;
        __v0 = __v1;
        return __v0;
    } else {
        return unsafe { kmsg_con };
    }
}

static mut kmsg_con: i32 = unsafe { core::mem::zeroed() };

// 	Console on virtual terminal
//
// The console must be locked when we get here.
#[unsafe(link_section = ".text.slate_distinct.vt.vt_console_print")]
extern "C" fn vt_console_print(co: *mut console, mut b: *const u8, mut count: u32) {
    let mut vc: *mut vc_data = unsafe { vc_cons.0[fg_console as usize].d };
    let mut c: u8 = 0;
    let mut start: *const u16 = core::ptr::null();
    let mut start_x: u16 = 0;
    let mut cnt: u16 = 0;
    let mut kmsg_console: i32 = 0;
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "607: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 607b - ., 3; .popsection\n# {0}",
                const 607i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_vt_console_print_1,
                sym __slate_asm_string_vt_console_print_2,
                const 3460i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "608: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 608b - ., 4; .popsection\n# {0}",
                const 608i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // this protects against concurrent oops only
    if spin_trylock(core::ptr::addr_of_mut!(printing_lock)) == 0 {
        return;
    }
    kmsg_console = vt_get_kmsg_redirect!();
    if kmsg_console != 0 && vc_cons_allocated(kmsg_console.wrapping_sub(1) as u32) != 0 {
        vc = unsafe { vc_cons.0[kmsg_console.wrapping_sub(1) as usize].d };
    }
    if vc_cons_allocated(unsafe { fg_console as u32 }) == 0 {
        // impossible
        //
        // printk("vt_console_print: tty %d not allocated ??\n", currcons+1);
    } else {
        if (unsafe { (*vc).vc_mode as i32 }) == KD_TEXT {
            // undraw cursor first
            if con_is_fg(vc as *const vc_data) {
                hide_cursor(vc);
            }
            start = unsafe { ((*vc).vc_pos as *mut u16) as *const u16 };
            start_x = unsafe { (*vc).state.x as u16 };
            cnt = 0;
            loop {
                let __v5: u32 = count;
                count = __v5.wrapping_sub(1);
                if __v5 == 0 {
                    break;
                }
                let __v3: *const u8 = b;
                b = __v3.wrapping_offset(1 as isize);
                c = unsafe { *__v3 };
                if (c as i32) == (ASCII_LINEFEED as i32)
                    || (c as i32) == (ASCII_CAR_RET as i32)
                    || (c as i32) == (ASCII_BACKSPACE as i32)
                    || (unsafe { (*vc).__slate_bits_0.__get_vc_need_wrap() as i32 })
                        != 0 {
                    if cnt != 0 && con_is_visible(vc as *const vc_data) {
                        unsafe {
                            (*(*vc).vc_sw).con_putcs
                                .unwrap()(
                                vc,
                                start,
                                cnt as u32,
                                (*vc).state.y,
                                start_x as u32,
                            )
                        };
                    }
                    cnt = 0;
                    if (c as i32) == (ASCII_BACKSPACE as i32) {
                        bs(vc);
                        start = unsafe { ((*vc).vc_pos as *mut u16) as *const u16 };
                        start_x = unsafe { (*vc).state.x as u16 };
                        continue;
                    }
                    if (c as i32) != (ASCII_CAR_RET as i32) {
                        lf(vc);
                    }
                    cr(vc);
                    start = unsafe { ((*vc).vc_pos as *mut u16) as *const u16 };
                    start_x = unsafe { (*vc).state.x as u16 };
                    if (c as i32) == (ASCII_LINEFEED as i32)
                        || (c as i32) == (ASCII_CAR_RET as i32) {
                        continue;
                    }
                }
                vc_uniscr_putc(vc, c as u32);
                unsafe {
                    scr_writew__2!(
                        (((*vc).vc_attr as i32) << 8i32).wrapping_add(c as i32),
                        (*vc).vc_pos as *mut u16
                    );
                }
                notify_write(vc, c as u32);
                cnt = (cnt as i32).wrapping_add(1) as u16;
                if unsafe { (*vc).state.x == (*vc).vc_cols.wrapping_sub(1) } {
                    unsafe { (*vc).__slate_bits_0.__set_vc_need_wrap(1u32) };
                } else {
                    unsafe {
                        (*vc).vc_pos = (*vc).vc_pos.wrapping_add(2);
                        (*vc).state.x = (*vc).state.x.wrapping_add(1);
                    }
                }
            }
            if cnt != 0 && con_is_visible(vc as *const vc_data) {
                unsafe {
                    (*(*vc).vc_sw).con_putcs
                        .unwrap()(vc, start, cnt as u32, (*vc).state.y, start_x as u32)
                };
            }
            set_cursor(vc);
            notify_update(vc);
        }
    }
    spin_unlock(core::ptr::addr_of_mut!(printing_lock));
}

static mut printing_lock: spinlock = spinlock {
    __slate_anon_0: {
        let mut __t0: __SlateRecord_spinlock_types_h_18 = unsafe { core::mem::zeroed() };
        __t0.rlock = raw_spinlock {
            raw_lock: qspinlock {
                __slate_anon_0: {
                    let mut __t1: __SlateRecord_qspinlock_types_h_15 = unsafe {
                        core::mem::zeroed()
                    };
                    __t1.val = __SlateRecord_types_h_188 {
                        counter: 0i32,
                    };
                    __t1
                },
            },
        };
        __t0
    },
};

#[unsafe(link_section = ".text.slate_distinct.vt.vt_console_device")]
extern "C" fn vt_console_device(c: *mut console, index: *mut i32) -> *mut tty_driver {
    unsafe {
        *index = if (*c).index != 0 {
            ((*c).index as i32).wrapping_sub(1)
        } else {
            fg_console
        };
    }
    unsafe { console_driver }
}

#[unsafe(link_section = ".text.slate_distinct.vt.vt_console_setup")]
extern "C" fn vt_console_setup(co: *mut console, options: *mut u8) -> i32 {
    if (unsafe { (*co).index as i32 }) >= MAX_NR_CONSOLES {
        EINVAL.wrapping_neg()
    } else {
        0
    }
}

static mut vt_console_driver: console = {
    let mut __t0: console = unsafe { core::mem::zeroed() };
    __t0.name = *b"tty\0\0\0\0\0\0\0\0\0\0\0\0\0";
    __t0.write = Some(vt_console_print);
    __t0.device = Some(vt_console_device);
    __t0.unblank = Some(unblank_screen);
    __t0.setup = Some(vt_console_setup);
    __t0.flags = CON_PRINTBUFFER as i16;
    __t0.index = -1i16;
    __t0
};

// Handling of Linux-specific VC ioctls
// Generally a bit racy with respect to console_lock();.
//
// There are some functions which don't need it.
//
// There are some functions which can sleep for arbitrary periods
// (paste_selection) but we don't need the lock there anyway.
//
// set_selection_user has locking, and definitely needs it
#[unsafe(no_mangle)]
extern "C" fn tioclinux(tty: *mut tty_struct, arg: u64) -> i32 {
    let mut r#type: u8 = 0;
    let mut data: u8 = 0;
    let p: *mut u8 = arg as *mut u8;
    let param_aligned32: *mut () = (arg as *mut u32).wrapping_offset(1 as isize)
        as *mut ();
    let param: *mut () = unsafe {
        ((arg as *mut ()) as *const u8).wrapping_offset(1 as isize) as *mut ()
    };
    let mut lines: i32 = 0;
    let mut ret: i32 = 0;
    if (unsafe { (*(*get_current()).signal).tty }) != tty
        && !unsafe { capable(CAP_SYS_ADMIN) } {
        return EPERM.wrapping_neg();
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u8 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        let __t1: u32;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 1u64,
                inlateout("ax") p as u64 => __t0,
                lateout("dx") __t1,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
        __val_gu = __t1 as u8;
    }
    instrument_get_user__2!(__val_gu);
    r#type = __val_gu as u8;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = 0;
    match r#type as i32 {
        2 => {
            return unsafe { set_selection_user(param as *const tiocl_selection, tty) };
        }
        3 => {
            if !unsafe { capable(CAP_SYS_ADMIN) } {
                return EPERM.wrapping_neg();
            }
            return unsafe { paste_selection(tty) };
        }
        4 => {
            {
                let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
                let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(scope) as *mut _;
                let __slate_cleanup_4 = ::slate_support::Guard(
                    &mut || class_console_lock_destructor(
                        __slate_cleanup_ptr_4 as *mut _,
                    ),
                );
                while !::slate_support::opaque_is_null(
                    class_console_lock_lock_ptr(&scope),
                ) || !__is_cond_ptr!() {
                    if false {
                        break;
                    } else {
                        unblank_screen();
                    }
                    break;
                }
            }
        }
        5 => {
            if !unsafe { capable(CAP_SYS_ADMIN) } {
                return EPERM.wrapping_neg();
            }
            return unsafe { sel_loadlut(param_aligned32 as *mut u32) };
        }
        6 => {
            data = unsafe { vt_get_shift_state() as u8 };
            // Make it possible to react to Shift+Mousebutton. Note that
            // 'shift_state' is an undocumented kernel-internal variable;
            // programs not closely related to the kernel should not use
            // this.
            let mut __v7: i64;
            might_fault();
            let mut __v8: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u8 = 0;
            let mut __x: u8 = data;
            let __ptr: *mut u8 = p;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t2: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 1u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t2,
                        in("ax") (__val_pu as u8) as u32,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t2 as i32;
            }
            instrument_put_user__3!(__x, __ptr);
            __v8 = __ret_pu as i64;
            __v7 = __v8;
            return __v7 as i32;
        }
        7 => {
            {
                let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
                let __slate_cleanup_ptr_9 = core::ptr::addr_of_mut!(scope) as *mut _;
                let __slate_cleanup_9 = ::slate_support::Guard(
                    &mut || class_console_lock_destructor(
                        __slate_cleanup_ptr_9 as *mut _,
                    ),
                );
                while !::slate_support::opaque_is_null(
                    class_console_lock_lock_ptr(&scope),
                ) || !__is_cond_ptr!() {
                    if false {
                        break;
                    } else {
                        data = mouse_reporting() as u8;
                    }
                    break;
                }
            } // May be overkill
            let mut __v11: i64;
            might_fault();
            let mut __v12: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u8 = 0;
            let mut __x: u8 = data;
            let __ptr: *mut u8 = p;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t3: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 1u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t3,
                        in("ax") (__val_pu as u8) as u32,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t3 as i32;
            }
            instrument_put_user__3!(__x, __ptr);
            __v12 = __ret_pu as i64;
            __v11 = __v12;
            return __v11 as i32;
        }
        10 => {
            return set_vesa_blanking(param as *mut u8);
        }
        17 => {
            data = vt_get_kmsg_redirect!() as u8;
            let mut __v13: i64;
            might_fault();
            let mut __v14: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: u8 = 0;
            let mut __x: u8 = data;
            let __ptr: *mut u8 = p;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t4: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 1u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t4,
                        in("ax") (__val_pu as u8) as u32,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t4 as i32;
            }
            instrument_put_user__3!(__x, __ptr);
            __v14 = __ret_pu as i64;
            __v13 = __v14;
            return __v13 as i32;
        }
        11 => {
            if !unsafe { capable(CAP_SYS_ADMIN) } {
                return EPERM.wrapping_neg();
            }
            let mut __v15: i64;
            might_fault();
            let mut __v16: i64;
            let mut __ret_gu: i32 = 0;
            let mut __val_gu: u8 = 0;
            __chk_user_ptr!();
            {
                let __t5: u64;
                let __t6: u32;
                unsafe {
                    core::arch::asm!(
                        "call __get_user_{0}",
                        const 1u64,
                        inlateout("ax") p.wrapping_offset(1 as isize) as u64 => __t5,
                        lateout("dx") __t6,
                        options(att_syntax),
                    );
                }
                __ret_gu = __t5 as i32;
                __val_gu = __t6 as u8;
            }
            instrument_get_user__2!(__val_gu);
            data = __val_gu as u8;
            __v16 = __ret_gu as i64;
            __v15 = __v16;
            if __v15 != 0 {
                return EFAULT.wrapping_neg();
            }
            vt_kmsg_redirect(data as i32);
        }
        12 => {
            return unsafe { fg_console };
            // No locking needed as this is a transiently correct return
            // anyway if the caller hasn't disabled switching.
        }
        13 => {
            let mut __v19: i64;
            might_fault();
            let mut __v20: i64;
            let mut __ret_gu: i32 = 0;
            let mut __val_gu: u32 = 0;
            __chk_user_ptr!();
            {
                let __t7: u64;
                unsafe {
                    core::arch::asm!(
                        "call __get_user_{0}",
                        const 4u64,
                        inlateout("ax") (param_aligned32 as *mut i32) as u64 => __t7,
                        lateout("dx") __val_gu,
                        options(att_syntax),
                    );
                }
                __ret_gu = __t7 as i32;
            }
            instrument_get_user!(__val_gu);
            lines = __val_gu as i32;
            __v20 = __ret_gu as i64;
            __v19 = __v20;
            if __v19 != 0 {
                return EFAULT.wrapping_neg();
            }
            // Needs the console lock here. Note that lots of other calls
            // need fixing before the lock is actually useful!
            {
                let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
                let __slate_cleanup_ptr_23 = core::ptr::addr_of_mut!(scope) as *mut _;
                let __slate_cleanup_23 = ::slate_support::Guard(
                    &mut || class_console_lock_destructor(
                        __slate_cleanup_ptr_23 as *mut _,
                    ),
                );
                while !::slate_support::opaque_is_null(
                    class_console_lock_lock_ptr(&scope),
                ) || !__is_cond_ptr!() {
                    if false {
                        break;
                    } else {
                        scrollfront(unsafe { vc_cons.0[fg_console as usize].d }, lines);
                    }
                    break;
                }
            }
        }
        14 => {
            {
                let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
                let __slate_cleanup_ptr_25 = core::ptr::addr_of_mut!(scope) as *mut _;
                let __slate_cleanup_25 = ::slate_support::Guard(
                    &mut || class_console_lock_destructor(
                        __slate_cleanup_ptr_25 as *mut _,
                    ),
                );
                while !::slate_support::opaque_is_null(
                    class_console_lock_lock_ptr(&scope),
                ) || !__is_cond_ptr!() {
                    if false {
                        break;
                    } else {
                        unsafe {
                            ignore_poke = 1;
                        }
                        do_blank_screen(0i32);
                    }
                    break;
                }
            } // until explicitly unblanked, not only poked
        }
        15 => {
            return unsafe { console_blanked };
        }
        18 => {
            return get_bracketed_paste(tty);
        }
        _ => {
            return EINVAL.wrapping_neg();
        }
    }
    ret
}

// /dev/ttyN handling
#[unsafe(link_section = ".text.slate_distinct.vt.con_write")]
extern "C" fn con_write(tty: *mut tty_struct, buf: *const u8, count: u64) -> i64 {
    let mut retval: i32 = 0;
    retval = do_con_write(tty, buf, count as i32);
    con_flush_chars(tty);
    retval as i64
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_put_char")]
extern "C" fn con_put_char(tty: *mut tty_struct, mut ch: u8) -> i32 {
    do_con_write(tty, core::ptr::addr_of_mut!(ch) as *const u8, 1i32)
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_write_room")]
extern "C" fn con_write_room(tty: *mut tty_struct) -> u32 {
    if unsafe { (*tty).flow.stopped } {
        return 0;
    }
    return 32768; // No limit, really; we're not buffering
}

/// con_throttle and con_unthrottle are only used for
/// paste_selection(), which has to stuff in a large number of
/// characters...
#[unsafe(link_section = ".text.slate_distinct.vt.con_throttle")]
extern "C" fn con_throttle(tty: *mut tty_struct) {}

#[unsafe(link_section = ".text.slate_distinct.vt.con_unthrottle")]
extern "C" fn con_unthrottle(tty: *mut tty_struct) {
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    unsafe {
        wake_up_interruptible!(core::ptr::addr_of_mut!((*vc).paste_wait));
    }
}

/// Turn the Scroll-Lock LED on when the tty is stopped
#[unsafe(link_section = ".text.slate_distinct.vt.con_stop")]
extern "C" fn con_stop(tty: *mut tty_struct) {
    let mut console_num: i32 = 0;
    if ::slate_support::opaque_is_null(tty) {
        return;
    }
    console_num = unsafe { (*tty).index };
    if vc_cons_allocated(console_num as u32) == 0 {
        return;
    }
    unsafe { vt_kbd_con_stop(console_num as u32) };
}

/// Turn the Scroll-Lock LED off when the console is started
#[unsafe(link_section = ".text.slate_distinct.vt.con_start")]
extern "C" fn con_start(tty: *mut tty_struct) {
    let mut console_num: i32 = 0;
    if ::slate_support::opaque_is_null(tty) {
        return;
    }
    console_num = unsafe { (*tty).index };
    if vc_cons_allocated(console_num as u32) == 0 {
        return;
    }
    unsafe { vt_kbd_con_start(console_num as u32) };
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_flush_chars")]
extern "C" fn con_flush_chars(tty: *mut tty_struct) {
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    if in_interrupt!() != 0 {
        return;
    } // from flush_to_ldisc
    let mut __UNIQUE_ID_guard_613: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_613) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    set_cursor(vc);
}

/// Allocate the console screen memory.
#[unsafe(link_section = ".text.slate_distinct.vt.con_install")]
extern "C" fn con_install(driver: *mut tty_driver, tty: *mut tty_struct) -> i32 {
    let currcons: u32 = unsafe { (*tty).index as u32 };
    let mut vc: *mut vc_data = core::ptr::null_mut();
    let mut ret: i32 = 0;
    let mut __UNIQUE_ID_guard_614: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_614) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    ret = vc_allocate(currcons);
    if ret != 0 {
        return ret;
    }
    vc = unsafe { vc_cons.0[currcons as usize].d };
    // Still being freed
    if !::slate_support::opaque_is_null(unsafe { (*vc).port.tty }) {
        return ERESTARTSYS.wrapping_neg();
    }
    ret = unsafe { tty_port_install(core::ptr::addr_of_mut!((*vc).port), driver, tty) };
    if ret != 0 {
        return ret;
    }
    unsafe {
        (*tty).driver_data = vc as *mut ();
        (*vc).port.tty = tty;
    }
    tty_port_get(unsafe { core::ptr::addr_of_mut!((*vc).port) });
    if (unsafe { (*tty).winsize.ws_row }) == 0
        && (unsafe { (*tty).winsize.ws_col }) == 0 {
        unsafe {
            (*tty).winsize.ws_row = (*vc_cons.0[currcons as usize].d).vc_rows as u16;
            (*tty).winsize.ws_col = (*vc_cons.0[currcons as usize].d).vc_cols as u16;
        }
    }
    if (unsafe { (*vc).__slate_bits_0.__get_vc_utf() as i32 }) != 0 {
        unsafe {
            (*tty).termios.c_iflag |= IUTF8 as u32;
        }
    } else {
        unsafe {
            (*tty).termios.c_iflag &= !IUTF8 as u32;
        }
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_open")]
extern "C" fn con_open(tty: *mut tty_struct, filp: *mut file) -> i32 {
    // everything done in install
    0
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_close")]
extern "C" fn con_close(tty: *mut tty_struct, filp: *mut file) {
    // Nothing to do - we defer to shutdown
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_shutdown")]
extern "C" fn con_shutdown(tty: *mut tty_struct) {
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    if unlikely!(::slate_support::opaque_is_null(vc)) != 0 {
        unsafe {
            core::arch::asm!(
                "615: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 615b - ., 3; .popsection\n# {0}",
                const 615i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_con_shutdown_0,
                sym __slate_asm_string_con_shutdown_1,
                const 3792i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __UNIQUE_ID_guard_616: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_616) as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_2 as *mut _),
    );
    unsafe {
        (*vc).port.tty = core::ptr::null_mut::<tty_struct>();
    }
}

#[unsafe(link_section = ".text.slate_distinct.vt.con_cleanup")]
extern "C" fn con_cleanup(tty: *mut tty_struct) {
    let vc: *mut vc_data = unsafe { (*tty).driver_data as *mut vc_data };
    unsafe { tty_port_put(core::ptr::addr_of_mut!((*vc).port)) };
}

/// We can't deal with anything but the N_TTY ldisc,
/// because we can sleep in our write() routine.
#[unsafe(link_section = ".text.slate_distinct.vt.con_ldisc_ok")]
extern "C" fn con_ldisc_ok(tty: *mut tty_struct, ldisc: i32) -> i32 {
    if ldisc == N_TTY { 0 } else { EINVAL.wrapping_neg() }
}

/// white
static mut default_color: i32 = 7;

/// green (ASCII)
static mut default_italic_color: i32 = 2;

/// cyan (ASCII)
static mut default_underline_color: i32 = 3;

fn __check_color() -> *mut i32 {
    core::ptr::addr_of_mut!(default_color)
}

static __param_str_color: [u8; 9] = *b"vt.color\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_color: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_color) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_3817>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3817_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3817_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3817_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3817_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3817_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(default_color) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_617: [u8; 22] = *b"vt.parmtype=color:int\0";

fn __check_italic() -> *mut i32 {
    core::ptr::addr_of_mut!(default_italic_color)
}

static __param_str_italic: [u8; 10] = *b"vt.italic\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_italic: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_italic) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_3818>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3818_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3818_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3818_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3818_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3818_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(default_italic_color) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_618: [u8; 23] = *b"vt.parmtype=italic:int\0";

fn __check_underline() -> *mut i32 {
    core::ptr::addr_of_mut!(default_underline_color)
}

static __param_str_underline: [u8; 13] = *b"vt.underline\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_underline: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_underline) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_int);
        __t0.perm = (core::mem::size_of::<__SlateRecord_vt_c_3819>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3819_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3819_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3819_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3819_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3819_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(default_underline_color) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_619: [u8; 26] = *b"vt.parmtype=underline:int\0";

fn vc_init(vc: *mut vc_data, do_clear: i32) {
    let mut k: i32 = 0;
    set_origin(vc);
    unsafe {
        (*vc).vc_pos = (*vc).vc_origin;
    }
    unsafe { reset_vc(vc) };
    k = 0;
    for j in 0i32..16i32 {
        let __v0: i32 = k;
        k = __v0.wrapping_add(1);
        unsafe {
            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(__v0 as isize) = default_red.0[j
                as usize];
        }
        let __v1: i32 = k;
        k = __v1.wrapping_add(1);
        unsafe {
            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(__v1 as isize) = default_grn.0[j
                as usize];
        }
        let __v2: i32 = k;
        k = __v2.wrapping_add(1);
        unsafe {
            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(__v2 as isize) = default_blu.0[j
                as usize];
        }
    }
    unsafe {
        (*vc).vc_def_color = default_color as u8;
        (*vc).vc_ulcolor = default_underline_color as u8;
        (*vc).vc_itcolor = default_italic_color as u8;
        (*vc).vc_halfcolor = 0x08;
    } // grey
    unsafe {
        __init_waitqueue_head(
            core::ptr::addr_of_mut!((*vc).paste_wait),
            c"&vc->paste_wait".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key__3837),
        )
    };
    reset_terminal(vc, do_clear);
}

static mut __key__3837: lock_class_key = unsafe { core::mem::zeroed() };

// This routine initializes console interrupts, and does nothing
// else. If you want the screen to clear, call tty_write with
// the appropriate escape-sequence.
#[unsafe(link_section = ".init.text")]
extern "C" fn con_init() -> i32 {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_7: __SlateRecord_types_h_195 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_10: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_11: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut display_desc: *const u8 = core::ptr::null::<u8>();
    let mut vc: *mut vc_data = core::ptr::null_mut();
    let mut currcons: u32 = 0;
    unsafe { console_lock() };
    if ::slate_support::opaque_is_null(unsafe { conswitchp }) {
        unsafe {
            conswitchp = core::ptr::addr_of!(dummy_con);
        }
    }
    display_desc = unsafe { (*conswitchp).con_startup.unwrap()() };
    if ::slate_support::opaque_is_null(display_desc) {
        unsafe {
            fg_console = 0;
        }
        unsafe { console_unlock() };
        return 0;
    }
    for i in 0..MAX_NR_CON_DRIVER as u32 {
        let con_driver: *mut con_driver = unsafe {
            (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                .wrapping_offset(i as isize)
        };
        if ::slate_support::opaque_is_null(unsafe { (*con_driver).con }) {
            unsafe {
                (*con_driver).con = conswitchp;
                (*con_driver).desc = display_desc;
                (*con_driver).flag = CON_DRIVER_FLAG_INIT;
                (*con_driver).first = 0;
                (*con_driver).last = MAX_NR_CONSOLES.wrapping_sub(1);
            }
            break;
        }
    }
    for i in 0..MAX_NR_CONSOLES as u32 {
        unsafe {
            con_driver_map.0[i as usize] = conswitchp;
        }
    }
    if (unsafe { blankinterval }) != 0 {
        unsafe {
            blank_state = blank_normal_wait as i32;
        }
        unsafe {
            mod_timer(
                core::ptr::addr_of_mut!(console_timer),
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_add(blankinterval.wrapping_mul(HZ) as u64),
            )
        };
    }
    currcons = 0;
    while currcons < (MIN_NR_CONSOLES as u32) {
        let mut __v2: *mut vc_data;
        let __obj_size: u64 = size_mul(832u64, 1u64);
        let mut __v3: *mut ();
        let mut __v4: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = _kzalloc_noprof(
                __obj_size,
                ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32),
                unsafe {
                    *{
                        __slate_compound_5 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_5)
                    }
                },
            );
            alloc_tag_restore!();
        } else {
            _res = _kzalloc_noprof(
                __obj_size,
                ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32),
                unsafe {
                    *{
                        __slate_compound_6 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_6)
                    }
                },
            );
        }
        __v4 = _res;
        __v3 = __v4;
        __v2 = __v3 as *mut vc_data;
        vc = __v2;
        unsafe {
            vc_cons.0[currcons as usize].d = __v2;
        }
        __init_work(
            unsafe { core::ptr::addr_of_mut!(vc_cons.0[currcons as usize].SAK_work) },
            0i32,
        );
        unsafe {
            (*core::ptr::addr_of_mut!(vc_cons.0[currcons as usize].SAK_work)).data = *{
                __slate_compound_7 = __SlateRecord_types_h_195 {
                    counter: ((1u64 << (WORK_OFFQ_POOL_BITS as i32)).wrapping_sub(1)
                        << (WORK_OFFQ_POOL_SHIFT as i32)) as i64,
                };
                core::ptr::addr_of_mut!(__slate_compound_7)
            };
        }
        INIT_LIST_HEAD(
            unsafe {
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!(vc_cons.0[currcons
                    as usize].SAK_work)).entry)
            },
        );
        unsafe {
            (*core::ptr::addr_of_mut!(vc_cons.0[currcons as usize].SAK_work)).func = core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut work_struct)>>(
                vc_SAK as *const (),
            );
        }
        unsafe { tty_port_init(core::ptr::addr_of_mut!((*vc).port)) };
        visual_init(vc, currcons as i32, true);
        // Assuming vc->vc_{cols,rows,screenbuf_size} are sane here.
        let mut __v8: *mut ();
        let mut __v9: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                _kzalloc_noprof(
                    (*vc).vc_screenbuf_size as u64,
                    ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32),
                    *{
                        __slate_compound_10 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_10)
                    },
                )
            };
            alloc_tag_restore!();
        } else {
            _res = unsafe {
                _kzalloc_noprof(
                    (*vc).vc_screenbuf_size as u64,
                    ((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_NOWARN_BIT as i32)) as u32),
                    *{
                        __slate_compound_11 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_11)
                    },
                )
            };
        }
        __v9 = _res;
        __v8 = __v9;
        unsafe {
            (*vc).vc_screenbuf = __v8 as *mut u16;
        }
        vc_init(
            vc,
            (currcons != 0 || (unsafe { (*(*vc).vc_sw).con_save_screen }) == None) as i32,
        );
        currcons = currcons.wrapping_add(1);
    }
    unsafe {
        fg_console = 0;
    }
    currcons = 0;
    let __v13: *mut vc_data = unsafe { vc_cons.0[currcons as usize].d };
    vc = __v13;
    unsafe {
        master_display_fg = __v13;
    }
    set_origin(vc);
    save_screen(vc);
    unsafe { gotoxy(vc, (*vc).state.x as i32, (*vc).state.y as i32) };
    csi_J(vc, CSI_J_CURSOR_TO_END);
    update_screen!(vc);
    unsafe {
        printk__4!(
            c"\x016Console: %s %s %dx%d\n".as_ptr() as *mut u8,
            if ((*vc).__slate_bits_0.__get_vc_can_do_color() as i32) != 0 {
                c"colour".as_ptr() as *mut u8
            } else {
                c"mono".as_ptr() as *mut u8
            },
            display_desc,
            (*vc).vc_cols,
            (*vc).vc_rows
        );
    }
    unsafe { console_unlock() };
    unsafe { register_console(core::ptr::addr_of_mut!(vt_console_driver)) };
    0
}

static mut __key__3888: lock_class_key = lock_class_key::ZERO;

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_con_init_621: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(con_init),
    )
};

static con_ops: __SlateConst<tty_operations> = __SlateConst(
    unsafe {
        tty_operations {
            install: Some(con_install),
            open: Some(con_open),
            close: Some(con_close),
            shutdown: Some(con_shutdown),
            cleanup: Some(con_cleanup),
            write: Some(con_write),
            put_char: Some(con_put_char),
            flush_chars: Some(con_flush_chars),
            write_room: Some(con_write_room),
            ioctl: core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i32>>(
                vt_ioctl as *const (),
            ),
            compat_ioctl: core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut tty_struct, u32, u64) -> i64>>(
                vt_compat_ioctl as *const (),
            ),
            throttle: Some(con_throttle),
            unthrottle: Some(con_unthrottle),
            stop: Some(con_stop),
            start: Some(con_start),
            ldisc_ok: Some(con_ldisc_ok),
            resize: Some(vt_resize),
            ..tty_operations::ZERO
        }
    },
);

static mut vc0_cdev: cdev = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".text.slate_distinct.vt.show_tty_active")]
extern "C" fn show_tty_active(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    unsafe {
        sprintf(buf, c"tty%d\n".as_ptr() as *const u8, fg_console.wrapping_add(1)) as i64
    }
}

static mut dev_attr_active: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"active".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_vt_c_3944>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3944_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3944_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3944_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3944_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_3944_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_tty_active),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut vt_dev_attrs: __SlateAlign16<[*mut attribute; 2]> = __SlateAlign16(
    [
        unsafe { core::ptr::addr_of_mut!(dev_attr_active.attr) },
        core::ptr::null_mut::<attribute>(),
    ],
);

static vt_dev_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(vt_dev_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

static mut vt_dev_groups: __SlateAlign16<[*const attribute_group; 2]> = __SlateAlign16(
    [core::ptr::addr_of!(vt_dev_group.0), core::ptr::null::<attribute_group>()],
);

#[unsafe(no_mangle)]
#[unsafe(link_section = ".init.text")]
extern "C" fn vty_init(console_fops: *const file_operations) -> i32 {
    unsafe { cdev_init(core::ptr::addr_of_mut!(vc0_cdev), console_fops) };
    if (unsafe {
        cdev_add(core::ptr::addr_of_mut!(vc0_cdev), MKDEV!(TTY_MAJOR, 0i32) as u32, 1u32)
    }) != 0
        || (unsafe {
            register_chrdev_region(
                MKDEV!(TTY_MAJOR, 0i32) as u32,
                1u32,
                c"/dev/vc/0".as_ptr() as *const u8,
            )
        }) < 0 {
        unsafe { panic(c"Couldn't register /dev/tty0 driver\n".as_ptr() as *const u8) };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        tty0dev = device_create_with_groups(
            core::ptr::addr_of!(tty_class),
            core::ptr::null_mut::<device>(),
            MKDEV!(TTY_MAJOR, 0i32) as u32,
            core::ptr::null_mut::<()>(),
            core::ptr::addr_of_mut!(vt_dev_groups.0) as *mut *const attribute_group,
            c"tty0".as_ptr() as *const u8,
        );
    }
    if IS_ERR(unsafe { tty0dev as *const () }) {
        unsafe {
            tty0dev = core::ptr::null_mut::<device>();
        }
    }
    unsafe { vcs_init() };
    unsafe {
        console_driver = tty_alloc_driver!(
            MAX_NR_CONSOLES,
            (TTY_DRIVER_REAL_RAW as i32) | (TTY_DRIVER_RESET_TERMIOS as i32)
        );
    }
    if IS_ERR(unsafe { console_driver as *const () }) {
        unsafe { panic(c"Couldn't allocate console driver\n".as_ptr() as *const u8) };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        (*console_driver).name = c"tty".as_ptr() as *const u8;
        (*console_driver).name_base = 1;
        (*console_driver).major = TTY_MAJOR;
        (*console_driver).minor_start = 1;
        (*console_driver).r#type = TTY_DRIVER_TYPE_CONSOLE;
        (*console_driver).init_termios = tty_std_termios;
    }
    if (unsafe { default_utf8 }) != 0 {
        unsafe {
            (*console_driver).init_termios.c_iflag |= IUTF8 as u32;
        }
    }
    tty_set_operations(unsafe { console_driver }, core::ptr::addr_of!(con_ops.0));
    if (unsafe { tty_register_driver(console_driver) }) != 0 {
        unsafe { panic(c"Couldn't register console driver\n".as_ptr() as *const u8) };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe { kbd_init() };
    unsafe { console_map_init() };
    0
}

static vtconsole_class: __SlateConst<class> = __SlateConst(
    class {
        name: c"vtconsole".as_ptr() as *const u8,
        ..class::ZERO
    },
);

fn do_bind_con_driver(
    csw: *const consw,
    mut first: i32,
    mut last: i32,
    deflt: i32,
) -> i32 {
    let owner: *mut module = unsafe { (*csw).owner };
    let mut desc: *const u8 = core::ptr::null::<u8>();
    let mut con_driver: *mut con_driver = core::ptr::null_mut();
    let mut i: i32 = 0;
    let mut j: i32 = -1;
    let mut k: i32 = -1;
    let mut retval: i32 = ENODEV.wrapping_neg();
    if !unsafe { try_module_get(owner) } {
        return ENODEV.wrapping_neg();
    }
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "622: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 622b - ., 3; .popsection\n# {0}",
                const 622i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_do_bind_con_driver_1,
                sym __slate_asm_string_do_bind_con_driver_2,
                const 4003i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "623: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 623b - ., 4; .popsection\n# {0}",
                const 623i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // check if driver is registered
    i = 0;
    while i < MAX_NR_CON_DRIVER {
        con_driver = unsafe {
            (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                .wrapping_offset(i as isize)
        };
        if (unsafe { (*con_driver).con }) == csw {
            desc = unsafe { (*con_driver).desc };
            retval = 0;
            break;
        }
        i = i.wrapping_add(1);
    }
    if retval == 0 {
        if (unsafe { (*con_driver).flag }) & CON_DRIVER_FLAG_INIT == 0 {
            unsafe { (*csw).con_startup.unwrap()() };
            unsafe {
                (*con_driver).flag |= CON_DRIVER_FLAG_INIT;
            }
        }
        if deflt != 0 {
            if !::slate_support::opaque_is_null(unsafe { conswitchp }) {
                unsafe { module_put((*conswitchp).owner) };
            }
            unsafe { __module_get(owner) };
            unsafe {
                conswitchp = csw;
            }
        }
        let mut __v4: i32;
        let __UNIQUE_ID_x__624: i32 = first;
        let __UNIQUE_ID_y__625: i32 = unsafe { (*con_driver).first };
        if __types_ok__3!(__UNIQUE_ID_x__624, __UNIQUE_ID_y__625) == 0 {
            unsafe { __compiletime_assert_626() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v4 = if __UNIQUE_ID_x__624 > __UNIQUE_ID_y__625 {
            __UNIQUE_ID_x__624
        } else {
            __UNIQUE_ID_y__625
        };
        first = __v4;
        let mut __v5: i32;
        let __UNIQUE_ID_x__627: i32 = last;
        let __UNIQUE_ID_y__628: i32 = unsafe { (*con_driver).last };
        if __types_ok__3!(__UNIQUE_ID_x__627, __UNIQUE_ID_y__628) == 0 {
            unsafe { __compiletime_assert_629() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = if __UNIQUE_ID_x__627 < __UNIQUE_ID_y__628 {
            __UNIQUE_ID_x__627
        } else {
            __UNIQUE_ID_y__628
        };
        last = __v5;
        i = first;
        while i <= last {
            let mut old_was_color: i32 = 0;
            let vc: *mut vc_data = unsafe { vc_cons.0[i as usize].d };
            if !::slate_support::opaque_is_null(
                unsafe { con_driver_map.0[i as usize] },
            ) {
                unsafe { module_put((*con_driver_map.0[i as usize]).owner) };
            }
            unsafe { __module_get(owner) };
            unsafe {
                con_driver_map.0[i as usize] = csw;
            }
            if !(::slate_support::opaque_is_null(vc)
                || ::slate_support::opaque_is_null(unsafe { (*vc).vc_sw })) {
                j = i;
                if con_is_visible(vc as *const vc_data) {
                    k = i;
                    save_screen(vc);
                }
                old_was_color = unsafe {
                    (*vc).__slate_bits_0.__get_vc_can_do_color() as i32
                };
                unsafe { (*(*vc).vc_sw).con_deinit.unwrap()(vc) };
                unsafe {
                    (*vc).vc_origin = (*vc).vc_screenbuf as u64;
                }
                visual_init(vc, i, false);
                set_origin(vc);
                update_attr(vc);
                // If the console changed between mono <-> color, then
                // the attributes in the screenbuf will be wrong.  The
                // following resets all attributes to something sane.
                if old_was_color
                    != unsafe { (*vc).__slate_bits_0.__get_vc_can_do_color() as i32 } {
                    clear_buffer_attributes(vc);
                }
            }
            i = i.wrapping_add(1);
        }
        printk__2!(c"\x016Console: switching ".as_ptr() as *mut u8);
        if deflt == 0 {
            printk__3!(
                c"\x01cconsoles %d-%d ".as_ptr() as *mut u8,
                first.wrapping_add(1),
                last.wrapping_add(1)
            );
        }
        if j >= 0 {
            let mut vc: *mut vc_data = unsafe { vc_cons.0[j as usize].d };
            unsafe {
                printk__4!(
                    c"\x01cto %s %s %dx%d\n".as_ptr() as *mut u8,
                    if ((*vc).__slate_bits_0.__get_vc_can_do_color() as i32) != 0 {
                        c"colour".as_ptr() as *mut u8
                    } else {
                        c"mono".as_ptr() as *mut u8
                    },
                    desc,
                    (*vc).vc_cols,
                    (*vc).vc_rows
                );
            }
            if k >= 0 {
                vc = unsafe { vc_cons.0[k as usize].d };
                update_screen!(vc);
            }
        } else {
            printk!(c"\x01cto %s\n".as_ptr() as *mut u8, desc);
        }
        retval = 0;
    }
    unsafe { module_put(owner) };
    retval
}

fn vt_bind(con: *mut con_driver) -> i32 {
    0
}

fn vt_unbind(con: *mut con_driver) -> i32 {
    0
}

#[unsafe(link_section = ".text.slate_distinct.vt.store_bind")]
extern "C" fn store_bind(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *const u8,
    count: u64,
) -> i64 {
    let con: *mut con_driver = dev_get_drvdata(dev as *const device) as *mut con_driver;
    let bind: i32 = unsafe {
        simple_strtoul(buf, core::ptr::null_mut::<*mut u8>(), 0u32) as i32
    };
    let mut __UNIQUE_ID_guard_630: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_630) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if bind != 0 {
        vt_bind(con);
    } else {
        vt_unbind(con);
    }
    count as i64
}

#[unsafe(link_section = ".text.slate_distinct.vt.show_bind")]
extern "C" fn show_bind(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let con: *mut con_driver = dev_get_drvdata(dev as *const device) as *mut con_driver;
    let mut bind: i32 = 0;
    {
        let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_console_lock_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                bind = con_is_bound(unsafe { (*con).con });
            }
            break;
        }
    }
    unsafe { sysfs_emit(buf, c"%i\n".as_ptr() as *const u8, bind) as i64 }
}

#[unsafe(link_section = ".text.slate_distinct.vt.show_name")]
extern "C" fn show_name(
    dev: *mut device,
    attr: *mut device_attribute,
    buf: *mut u8,
) -> i64 {
    let con: *mut con_driver = dev_get_drvdata(dev as *const device) as *mut con_driver;
    unsafe {
        sysfs_emit(
            buf,
            c"%s %s\n".as_ptr() as *const u8,
            if (*con).flag & CON_DRIVER_FLAG_MODULE != 0 {
                c"(M)".as_ptr() as *mut u8
            } else {
                c"(S)".as_ptr() as *mut u8
            },
            (*con).desc,
        ) as i64
    }
}

static mut dev_attr_bind: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"bind".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_vt_c_4315>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4315_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4315_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4315_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4315_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4315_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32 | 0o0200i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_bind),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: Some(store_bind),
    },
};

static mut dev_attr_name: device_attribute = device_attribute {
    attr: {
        let mut __t0: attribute = unsafe { core::mem::zeroed() };
        __t0.name = c"name".as_ptr() as *const u8;
        __t0.mode = (core::mem::size_of::<__SlateRecord_vt_c_4316>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4316_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4316_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4316_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4316_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_vt_c_4316_6>() as i32)
            .wrapping_add(0o0400i32 | 0o0040i32 | 0o0004i32) as u16;
        __t0
    },
    __slate_anon_1: __SlateRecord_device_h_108 {
        show: Some(show_name),
    },
    __slate_anon_2: __SlateRecord_device_h_114 {
        store: None,
    },
};

static mut con_dev_attrs: __SlateAlign16<[*mut attribute; 3]> = __SlateAlign16(
    unsafe {
        [
            core::ptr::addr_of_mut!(dev_attr_bind.attr),
            core::ptr::addr_of_mut!(dev_attr_name.attr),
            core::ptr::null_mut::<attribute>(),
        ]
    },
);

static con_dev_group: __SlateConst<attribute_group> = __SlateConst(
    {
        let mut __t0: attribute_group = unsafe { core::mem::zeroed() };
        __t0.__slate_anon_4 = __SlateRecord_sysfs_h_118 {
            attrs: unsafe {
                core::ptr::addr_of_mut!(con_dev_attrs.0) as *mut *mut attribute
            },
        };
        __t0
    },
);

static mut con_dev_groups: __SlateAlign16<[*const attribute_group; 2]> = __SlateAlign16(
    [core::ptr::addr_of!(con_dev_group.0), core::ptr::null::<attribute_group>()],
);

fn vtconsole_init_device(con: *mut con_driver) -> i32 {
    unsafe {
        (*con).flag |= CON_DRIVER_FLAG_ATTR;
    }
    0
}

fn vtconsole_deinit_device(con: *mut con_driver) {
    unsafe {
        (*con).flag &= !CON_DRIVER_FLAG_ATTR;
    }
}

/// con_is_bound - checks if driver is bound to the console
/// @csw: console driver
///
/// RETURNS: zero if unbound, nonzero if bound
///
/// Drivers can call this and if zero, they should release
/// all resources allocated on &consw.con_startup()
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.con_is_bound")]
extern "C" fn con_is_bound(csw: *const consw) -> i32 {
    let mut bound: i32 = 0;
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "632: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 632b - ., 3; .popsection\n# {0}",
                const 632i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_con_is_bound_1,
                sym __slate_asm_string_con_is_bound_2,
                const 4350i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "633: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 633b - ., 4; .popsection\n# {0}",
                const 633i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    for i in 0..MAX_NR_CONSOLES {
        if (unsafe { con_driver_map.0[i as usize] }) == csw {
            bound = 1;
            break;
        }
    }
    bound
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_con_is_bound_634: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const consw) -> i32>, *mut ()>(
        Some(con_is_bound),
    )
};

/// con_is_visible - checks whether the current console is visible
/// @vc: virtual console
///
/// RETURNS: zero if not visible, nonzero if visible
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.con_is_visible")]
extern "C" fn con_is_visible(vc: *const vc_data) -> bool {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "635: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 635b - ., 3; .popsection\n# {0}",
                const 635i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_con_is_visible_1,
                sym __slate_asm_string_con_is_visible_2,
                const 4371i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "636: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 636b - ., 4; .popsection\n# {0}",
                const 636i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    (unsafe { *(*vc).vc_display_fg }) == (vc as *mut vc_data)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_con_is_visible_637: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const vc_data) -> bool>, *mut ()>(
        Some(con_is_visible),
    )
};

/// con_debug_enter - prepare the console for the kernel debugger
/// @vc: virtual console
///
/// Called when the console is taken over by the kernel debugger, this
/// function needs to save the current console state, then put the console
/// into a state suitable for the kernel debugger.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.con_debug_enter")]
extern "C" fn con_debug_enter(vc: *mut vc_data) {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_con_debug_enter_638: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut vc_data)>, *mut ()>(
        Some(con_debug_enter),
    )
};

/// con_debug_leave - restore console state
///
/// Restore the console state to what it was before the kernel debugger
/// was invoked.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.con_debug_leave")]
extern "C" fn con_debug_leave() {}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_con_debug_leave_639: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn()>, *mut ()>(
        Some(con_debug_leave),
    )
};

fn do_register_con_driver(csw: *const consw, first: i32, last: i32) -> i32 {
    let owner: *mut module = unsafe { (*csw).owner };
    let mut con_driver: *mut con_driver = core::ptr::null_mut();
    let mut desc: *const u8 = core::ptr::null();
    let mut retval: i32 = 0;
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "640: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 640b - ., 3; .popsection\n# {0}",
                const 640i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_do_register_con_driver_1,
                sym __slate_asm_string_do_register_con_driver_2,
                const 4436i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "641: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 641b - ., 4; .popsection\n# {0}",
                const 641i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if !unsafe { try_module_get(owner) } {
        return ENODEV.wrapping_neg();
    }
    '__slate_break_3: {
        for i in 0..MAX_NR_CON_DRIVER {
            con_driver = unsafe {
                (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                    .wrapping_offset(i as isize)
            };
            // already registered
            if (unsafe { (*con_driver).con }) == csw {
                retval = EBUSY.wrapping_neg();
                break '__slate_break_3;
            }
        }
        desc = unsafe { (*csw).con_startup.unwrap()() };
        if ::slate_support::opaque_is_null(desc) {
            retval = ENODEV.wrapping_neg();
        } else {
            retval = EINVAL.wrapping_neg();
            for i in 0..MAX_NR_CON_DRIVER {
                con_driver = unsafe {
                    (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                        .wrapping_offset(i as isize)
                };
                if ::slate_support::opaque_is_null(unsafe { (*con_driver).con })
                    && (unsafe { (*con_driver).flag }) & CON_DRIVER_FLAG_ZOMBIE == 0 {
                    unsafe {
                        (*con_driver).con = csw;
                        (*con_driver).desc = desc;
                        (*con_driver).node = i;
                        (*con_driver).flag = CON_DRIVER_FLAG_MODULE
                            | CON_DRIVER_FLAG_INIT;
                        (*con_driver).first = first;
                        (*con_driver).last = last;
                    }
                    retval = 0;
                    break;
                }
            }
            if retval == 0 {
                unsafe {
                    (*con_driver).dev = device_create_with_groups(
                        core::ptr::addr_of!(vtconsole_class.0),
                        core::ptr::null_mut::<device>(),
                        MKDEV!(0i32, (*con_driver).node) as u32,
                        con_driver as *mut (),
                        core::ptr::addr_of_mut!(con_dev_groups.0)
                            as *mut *const attribute_group,
                        c"vtcon%i".as_ptr() as *const u8,
                        (*con_driver).node,
                    );
                }
                if IS_ERR(unsafe { (*con_driver).dev as *const () }) {
                    unsafe {
                        printk__3!(
                            c"\x014Unable to create device for %s; errno = %ld\n"
                                .as_ptr() as *mut u8,
                            (*con_driver).desc,
                            PTR_ERR((*con_driver).dev as *const ())
                        );
                        (*con_driver).dev = core::ptr::null_mut::<device>();
                    }
                } else {
                    vtconsole_init_device(con_driver);
                }
            }
        }
    }
    unsafe { module_put(owner) };
    retval
}

/// do_unregister_con_driver - unregister console driver from console layer
/// @csw: console driver
///
/// DESCRIPTION: All drivers that registers to the console layer must
/// call this function upon exit, or if the console driver is in a state
/// where it won't be able to handle console services, such as the
/// framebuffer console without loaded framebuffer drivers.
///
/// The driver must unbind first prior to unregistration.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.do_unregister_con_driver")]
extern "C" fn do_unregister_con_driver(csw: *const consw) -> i32 {
    // cannot unregister a bound driver
    if con_is_bound(csw) != 0 {
        return EBUSY.wrapping_neg();
    }
    if csw == unsafe { conswitchp } {
        return EINVAL.wrapping_neg();
    }
    for i in 0..MAX_NR_CON_DRIVER {
        let con_driver: *mut con_driver = unsafe {
            (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                .wrapping_offset(i as isize)
        };
        if (unsafe { (*con_driver).con }) == csw {
            // Defer the removal of the sysfs entries since that
            // will acquire the kernfs s_active lock and we can't
            // acquire this lock while holding the console lock:
            // the unbind sysfs entry imposes already the opposite
            // order. Reset con already here to prevent any later
            // lookup to succeed and mark this slot as zombie, so
            // it won't get reused until we complete the removal
            // in the deferred work.
            unsafe {
                (*con_driver).con = core::ptr::null::<consw>();
                (*con_driver).flag = CON_DRIVER_FLAG_ZOMBIE;
            }
            schedule_work(core::ptr::addr_of_mut!(con_driver_unregister_work));
            return 0;
        }
    }
    ENODEV.wrapping_neg()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_do_unregister_con_driver_642: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const consw) -> i32>, *mut ()>(
        Some(do_unregister_con_driver),
    )
};

#[unsafe(link_section = ".text.slate_distinct.vt.con_driver_unregister_callback")]
extern "C" fn con_driver_unregister_callback(ignored: *mut work_struct) {
    let mut i: i32 = 0;
    let mut __UNIQUE_ID_guard_643: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_643) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    i = 0;
    while i < MAX_NR_CON_DRIVER {
        let con_driver: *mut con_driver = unsafe {
            (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                .wrapping_offset(i as isize)
        };
        if (unsafe { (*con_driver).flag }) & CON_DRIVER_FLAG_ZOMBIE != 0 {
            unsafe { console_unlock() };
            vtconsole_deinit_device(con_driver);
            unsafe {
                device_destroy(
                    core::ptr::addr_of!(vtconsole_class.0),
                    MKDEV!(0i32, (*con_driver).node) as u32,
                )
            };
            unsafe { console_lock() };
            let mut __v2: i64;
            let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
                unsafe { (*con_driver).con },
            ) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "644: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 644b - ., 3; .popsection\n# {0}",
                        const 644i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_con_driver_unregister_callback_3,
                        sym __slate_asm_string_con_driver_unregister_callback_4,
                        const 4565i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "645: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 645b - ., 4; .popsection\n# {0}",
                        const 645i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v2 = (__ret_warn_on != 0) as i64;
            if __v2 != 0 {
                unsafe {
                    (*con_driver).con = core::ptr::null::<consw>();
                }
            }
            unsafe {
                (*con_driver).desc = core::ptr::null::<u8>();
                (*con_driver).dev = core::ptr::null_mut::<device>();
                (*con_driver).node = 0;
            }
            let __ret_warn_on: i32 = ((unsafe { (*con_driver).flag })
                != CON_DRIVER_FLAG_ZOMBIE) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "646: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 646b - ., 3; .popsection\n# {0}",
                        const 646i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_con_driver_unregister_callback_5,
                        sym __slate_asm_string_con_driver_unregister_callback_6,
                        const 4570i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "647: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 647b - ., 4; .popsection\n# {0}",
                        const 647i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
            unsafe {
                (*con_driver).flag = 0;
                (*con_driver).first = 0;
                (*con_driver).last = 0;
            }
        }
        i = i.wrapping_add(1);
    }
}

/// If we support more console drivers, this function is used
/// when a driver wants to take over some existing consoles
/// and become default driver for newly opened ones.
///
/// do_take_over_console is basically a register followed by bind
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.do_take_over_console")]
extern "C" fn do_take_over_console(
    csw: *const consw,
    first: i32,
    last: i32,
    deflt: i32,
) -> i32 {
    let mut err: i32 = 0;
    err = do_register_con_driver(csw, first, last);
    // If we get an busy error we still want to bind the console driver
    // and return success, as we may have unbound the console driver
    // but not unregistered it.
    if err == EBUSY.wrapping_neg() {
        err = 0;
    }
    if err == 0 {
        do_bind_con_driver(csw, first, last, deflt);
    }
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_do_take_over_console_648: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const consw, i32, i32, i32) -> i32>, *mut ()>(
        Some(do_take_over_console),
    )
};

/// give_up_console is a wrapper to unregister_con_driver. It will only
/// work if driver is fully unbound.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.give_up_console")]
extern "C" fn give_up_console(csw: *const consw) {
    let mut __UNIQUE_ID_guard_649: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_649) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    do_unregister_con_driver(csw);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_give_up_console_650: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const consw)>, *mut ()>(
        Some(give_up_console),
    )
};

#[unsafe(link_section = ".init.text")]
extern "C" fn vtconsole_class_init() -> i32 {
    let mut i: i32 = 0;
    i = unsafe { class_register(core::ptr::addr_of!(vtconsole_class.0)) };
    if i != 0 {
        printk!(
            c"\x014Unable to create vt console class; errno = %d\n".as_ptr() as *mut u8,
            i
        );
    }
    // Add system drivers to sysfs
    i = 0;
    while i < MAX_NR_CON_DRIVER {
        let con: *mut con_driver = unsafe {
            (core::ptr::addr_of_mut!(registered_con_driver.0) as *mut con_driver)
                .wrapping_offset(i as isize)
        };
        if !::slate_support::opaque_is_null(unsafe { (*con).con })
            && ::slate_support::opaque_is_null(unsafe { (*con).dev }) {
            unsafe {
                (*con).dev = device_create_with_groups(
                    core::ptr::addr_of!(vtconsole_class.0),
                    core::ptr::null_mut::<device>(),
                    MKDEV!(0i32, (*con).node) as u32,
                    con as *mut (),
                    core::ptr::addr_of_mut!(con_dev_groups.0)
                        as *mut *const attribute_group,
                    c"vtcon%i".as_ptr() as *const u8,
                    (*con).node,
                );
            }
            if IS_ERR(unsafe { (*con).dev as *const () }) {
                unsafe {
                    printk__3!(
                        c"\x014Unable to create device for %s; errno = %ld\n".as_ptr()
                            as *mut u8,
                        (*con).desc,
                        PTR_ERR((*con).dev as *const ())
                    );
                    (*con).dev = core::ptr::null_mut::<device>();
                }
            } else {
                vtconsole_init_device(con);
            }
        }
        i = i.wrapping_add(1);
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_vtconsole_class_init_652: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(vtconsole_class_init),
    )
};

// Screen blanking
fn set_vesa_blanking(mode_user: *mut u8) -> i32 {
    let mut mode: u8 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u8 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        let __t1: u32;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 1u64,
                inlateout("ax") mode_user as u64 => __t0,
                lateout("dx") __t1,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
        __val_gu = __t1 as u8;
    }
    instrument_get_user__2!(__val_gu);
    mode = __val_gu as u8;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    let mut __UNIQUE_ID_guard_653: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_653) as *mut _;
    let __slate_cleanup_4 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_4 as *mut _),
    );
    unsafe {
        vesa_blank_mode = (if (mode as i32) <= (VESA_BLANK_MAX as i32) {
            mode as i32
        } else {
            VESA_NO_BLANKING!()
        }) as u32;
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.do_blank_screen")]
extern "C" fn do_blank_screen(entering_gfx: i32) {
    let vc: *mut vc_data = unsafe { vc_cons.0[fg_console as usize].d };
    let mut i: bool = false;
    might_sleep!();
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "654: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 654b - ., 3; .popsection\n# {0}",
                const 654i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_do_blank_screen_1,
                sym __slate_asm_string_do_blank_screen_2,
                const 4672i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "655: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 655b - ., 4; .popsection\n# {0}",
                const 655i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { console_blanked }) != 0 {
        if (unsafe { blank_state }) == (blank_vesa_wait as i32) {
            unsafe {
                blank_state = blank_off as i32;
            }
            unsafe {
                (*(*vc).vc_sw).con_blank
                    .unwrap()(vc, vesa_blank_mode.wrapping_add(1), false)
            };
        }
        return;
    }
    // entering graphics mode?
    if entering_gfx != 0 {
        hide_cursor(vc);
        save_screen(vc);
        unsafe {
            (*(*vc).vc_sw).con_blank.unwrap()(vc, VESA_VSYNC_SUSPEND!() as u32, true)
        };
        unsafe {
            console_blanked = fg_console.wrapping_add(1);
            blank_state = blank_off as i32;
        }
        set_origin(vc);
        return;
    }
    unsafe {
        blank_state = blank_off as i32;
    }
    // don't blank graphics
    if (unsafe { (*vc).vc_mode as i32 }) != KD_TEXT {
        unsafe {
            console_blanked = fg_console.wrapping_add(1);
        }
        return;
    }
    hide_cursor(vc);
    unsafe { timer_delete_sync(core::ptr::addr_of_mut!(console_timer)) };
    unsafe {
        blank_timer_expired = 0;
    }
    save_screen(vc);
    // In case we need to reset origin, blanking hook returns 1
    i = unsafe {
        (*(*vc).vc_sw).con_blank
            .unwrap()(
            vc,
            if vesa_off_interval != 0 {
                VESA_VSYNC_SUSPEND!() as u32
            } else {
                vesa_blank_mode.wrapping_add(1)
            },
            false,
        )
    };
    unsafe {
        console_blanked = fg_console.wrapping_add(1);
    }
    if i {
        set_origin(vc);
    }
    if (unsafe { console_blank_hook }) != None
        && (unsafe { console_blank_hook.unwrap()(1i32) }) != 0 {
        return;
    }
    if (unsafe { vesa_off_interval }) != 0 && (unsafe { vesa_blank_mode }) != 0 {
        unsafe {
            blank_state = blank_vesa_wait as i32;
        }
        unsafe {
            mod_timer(
                core::ptr::addr_of_mut!(console_timer),
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_add(vesa_off_interval as u64),
            )
        };
    }
    unsafe {
        vt_event_post(VT_EVENT_BLANK as u32, (*vc).vc_num as u32, (*vc).vc_num as u32)
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_do_blank_screen_656: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32)>, *mut ()>(
        Some(do_blank_screen),
    )
};

/// Called by timer as well as from vt_console_driver
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.do_unblank_screen")]
extern "C" fn do_unblank_screen(leaving_gfx: i32) {
    let mut vc: *mut vc_data = core::ptr::null_mut();
    // This should now always be called from a "sane" (read: can schedule)
    // context for the sake of the low level drivers, except in the special
    // case of oops_in_progress
    if (unsafe { oops_in_progress }) == 0 {
        might_sleep!();
    }
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "657: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 657b - ., 3; .popsection\n# {0}",
                const 657i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_do_unblank_screen_1,
                sym __slate_asm_string_do_unblank_screen_2,
                const 4738i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "658: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 658b - ., 4; .popsection\n# {0}",
                const 658i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        ignore_poke = 0;
    }
    if (unsafe { console_blanked }) == 0 {
        return;
    }
    if vc_cons_allocated(unsafe { fg_console as u32 }) == 0 {
        // impossible
        unsafe {
            printk!(
                c"\x014unblank_screen: tty %d not allocated ??\n".as_ptr() as *mut u8,
                fg_console.wrapping_add(1)
            );
        }
        return;
    }
    vc = unsafe { vc_cons.0[fg_console as usize].d };
    if (unsafe { (*vc).vc_mode as i32 }) != KD_TEXT {
        return;
    } // but leave console_blanked != 0
    if (unsafe { blankinterval }) != 0 {
        unsafe {
            mod_timer(
                core::ptr::addr_of_mut!(console_timer),
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_add(blankinterval.wrapping_mul(HZ) as u64),
            )
        };
        unsafe {
            blank_state = blank_normal_wait as i32;
        }
    }
    unsafe {
        console_blanked = 0;
    }
    if unsafe {
        (*(*vc).vc_sw).con_blank
            .unwrap()(vc, VESA_NO_BLANKING!() as u32, leaving_gfx != 0)
    } {
        update_screen!(vc);
    } // Low-level driver cannot restore -> do it ourselves
    if (unsafe { console_blank_hook }) != None {
        unsafe { console_blank_hook.unwrap()(0i32) };
    }
    set_palette(vc);
    set_cursor(vc);
    unsafe {
        vt_event_post(VT_EVENT_UNBLANK as u32, (*vc).vc_num as u32, (*vc).vc_num as u32)
    };
    notify_update(vc);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_do_unblank_screen_659: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(i32)>, *mut ()>(
        Some(do_unblank_screen),
    )
};

/// This is called by the outside world to cause a forced unblank, mostly for
/// oopses. Currently, I just call do_unblank_screen(0), but we could eventually
/// call it with 1 as an argument and so force a mode restore... that may kill
/// X or at least garbage the screen but would also make the Oops visible...
#[unsafe(link_section = ".text.slate_distinct.vt.unblank_screen")]
extern "C" fn unblank_screen() {
    do_unblank_screen(0i32);
}

/// We defer the timer blanking to work queue so it can take the console mutex
/// (console operations can still happen at irq time, but only from printk which
/// has the console mutex. Not perfect yet, but better than no locking
#[unsafe(link_section = ".text.slate_distinct.vt.blank_screen_t")]
extern "C" fn blank_screen_t(unused: *mut timer_list) {
    unsafe {
        blank_timer_expired = 1;
    }
    schedule_work(core::ptr::addr_of_mut!(console_work));
}

#[unsafe(no_mangle)]
extern "C" fn poke_blanked_console() {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "660: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 660b - ., 3; .popsection\n# {0}",
                const 660i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_poke_blanked_console_1,
                sym __slate_asm_string_poke_blanked_console_2,
                const 4795i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "661: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 661b - ., 4; .popsection\n# {0}",
                const 661i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // Add this so we quickly catch whoever might call us in a non
    // safe context. Nowadays, unblank_screen() isn't to be called in
    // atomic contexts and is allowed to schedule (with the special case
    // of oops_in_progress, but that isn't of any concern for this
    // function. --BenH.
    might_sleep!();
    // This isn't perfectly race free, but a race here would be mostly harmless,
    // at worst, we'll do a spurious blank and it's unlikely
    unsafe { timer_delete(core::ptr::addr_of_mut!(console_timer)) };
    unsafe {
        blank_timer_expired = 0;
    }
    if (unsafe { ignore_poke }) != 0
        || ::slate_support::opaque_is_null(unsafe { vc_cons.0[fg_console as usize].d })
        || (unsafe { (*vc_cons.0[fg_console as usize].d).vc_mode as i32 })
            == KD_GRAPHICS {
        return;
    }
    if (unsafe { console_blanked }) != 0 {
        unblank_screen();
    } else {
        if (unsafe { blankinterval }) != 0 {
            unsafe {
                mod_timer(
                    core::ptr::addr_of_mut!(console_timer),
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_add(blankinterval.wrapping_mul(HZ) as u64),
                )
            };
            unsafe {
                blank_state = blank_normal_wait as i32;
            }
        }
    }
}

// Palettes
fn set_palette(vc: *mut vc_data) {
    let __v0: bool = atomic_read(
        core::ptr::addr_of_mut!(ignore_console_lock_warning)
            as *const __SlateRecord_types_h_188,
    ) == 0 && (unsafe { is_console_locked() }) == 0;
    let __ret_warn_on: i32 = (__v0 && (unsafe { oops_in_progress }) == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "662: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 662b - ., 3; .popsection\n# {0}",
                const 662i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_set_palette_1,
                sym __slate_asm_string_set_palette_2,
                const 4827i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "663: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 663b - ., 4; .popsection\n# {0}",
                const 663i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if (unsafe { (*vc).vc_mode as i32 }) != KD_GRAPHICS
        && (unsafe { (*(*vc).vc_sw).con_set_palette }) != None {
        unsafe {
            (*(*vc).vc_sw).con_set_palette
                .unwrap()(vc, core::ptr::addr_of!(color_table.0) as *const u8)
        };
    }
}

// Load palette into the DAC registers. arg points to a colour
// map, 3 bytes per colour, 16 colours, range from 0 to 255.
#[unsafe(no_mangle)]
extern "C" fn con_set_cmap(arg: *mut u8) -> i32 {
    let mut k: i32 = 0;
    let mut colormap: __SlateAlign16<[u8; 48]> = __SlateAlign16([0u8; 48]);
    if copy_from_user(
        colormap.0.as_mut_ptr() as *mut (),
        arg as *const (),
        core::mem::size_of::<[u8; 48]>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    let mut __UNIQUE_ID_guard_664: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_664) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    k = 0;
    for i in 0i32..16i32 {
        let __v1: i32 = k;
        k = __v1.wrapping_add(1);
        unsafe {
            default_red.0[i as usize] = colormap.0[__v1 as usize];
        }
        let __v2: i32 = k;
        k = __v2.wrapping_add(1);
        unsafe {
            default_grn.0[i as usize] = colormap.0[__v2 as usize];
        }
        let __v3: i32 = k;
        k = __v3.wrapping_add(1);
        unsafe {
            default_blu.0[i as usize] = colormap.0[__v3 as usize];
        }
    }
    for i in 0..MAX_NR_CONSOLES {
        if vc_cons_allocated(i as u32) == 0 {
            continue;
        }
        k = 0;
        for j in 0i32..16i32 {
            let __v6: i32 = k;
            k = __v6.wrapping_add(1);
            unsafe {
                *(*vc_cons.0[i as usize].d).vc_palette
                    .as_mut_ptr()
                    .wrapping_offset(__v6 as isize) = default_red.0[j as usize];
            }
            let __v7: i32 = k;
            k = __v7.wrapping_add(1);
            unsafe {
                *(*vc_cons.0[i as usize].d).vc_palette
                    .as_mut_ptr()
                    .wrapping_offset(__v7 as isize) = default_grn.0[j as usize];
            }
            let __v8: i32 = k;
            k = __v8.wrapping_add(1);
            unsafe {
                *(*vc_cons.0[i as usize].d).vc_palette
                    .as_mut_ptr()
                    .wrapping_offset(__v8 as isize) = default_blu.0[j as usize];
            }
        }
        set_palette(unsafe { vc_cons.0[i as usize].d });
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn con_get_cmap(arg: *mut u8) -> i32 {
    let mut k: i32 = 0;
    let mut colormap: __SlateAlign16<[u8; 48]> = __SlateAlign16([0u8; 48]);
    {
        let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_console_lock_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                k = 0;
                for i in 0i32..16i32 {
                    let __v2: i32 = k;
                    k = __v2.wrapping_add(1);
                    colormap.0[__v2 as usize] = unsafe { default_red.0[i as usize] };
                    let __v3: i32 = k;
                    k = __v3.wrapping_add(1);
                    colormap.0[__v3 as usize] = unsafe { default_grn.0[i as usize] };
                    let __v4: i32 = k;
                    k = __v4.wrapping_add(1);
                    colormap.0[__v4 as usize] = unsafe { default_blu.0[i as usize] };
                }
            }
            break;
        }
    }
    if copy_to_user(
        arg as *mut (),
        colormap.0.as_mut_ptr() as *const (),
        core::mem::size_of::<[u8; 48]>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn reset_palette(vc: *mut vc_data) {
    let mut k: i32 = 0;
    k = 0;
    for j in 0i32..16i32 {
        let __v0: i32 = k;
        k = __v0.wrapping_add(1);
        unsafe {
            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(__v0 as isize) = default_red.0[j
                as usize];
        }
        let __v1: i32 = k;
        k = __v1.wrapping_add(1);
        unsafe {
            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(__v1 as isize) = default_grn.0[j
                as usize];
        }
        let __v2: i32 = k;
        k = __v2.wrapping_add(1);
        unsafe {
            *(*vc).vc_palette.as_mut_ptr().wrapping_offset(__v2 as isize) = default_blu.0[j
                as usize];
        }
    }
    set_palette(vc);
}

// Font switching
//
// Currently we only support fonts up to 128 pixels wide, at a maximum height
// of 128 pixels. Userspace fontdata may have to be stored with 32 bytes
// (shorts/ints, depending on width) reserved for each character which is
// kinda wasty, but this is done in order to maintain compatibility with the
// EGA/VGA fonts. It is up to the actual low-level console-driver convert data
// into its favorite format (maybe we should add a `fontoffset' field to the
// `display' structure so we won't have to convert the fontdata all the time.
// /Jes
fn con_font_get(vc: *mut vc_data, op: *mut console_font_op) -> i32 {
    let mut font: console_font = console_font::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(font) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut c: i32 = 0;
    let vpitch: u32 = if (unsafe { (*op).op }) == (KD_FONT_OP_GET_TALL as u32) {
        unsafe { (*op).height }
    } else {
        32
    };
    if vpitch > (max_font_height as u32) {
        return EINVAL.wrapping_neg();
    }
    let mut font_data: *mut () = core::ptr::null_mut::<()>();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(font_data) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kvfree(__slate_cleanup_ptr_0 as *mut _),
    );
    if !::slate_support::opaque_is_null(unsafe { (*op).data }) {
        let mut __v1: *mut ();
        let mut __v2: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                __kvmalloc_node_noprof(
                    512i32.wrapping_mul(64i32).wrapping_mul(128) as u64,
                    1u64,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                    -1i32,
                )
            };
            alloc_tag_restore!();
        } else {
            _res = unsafe {
                __kvmalloc_node_noprof(
                    512i32.wrapping_mul(64i32).wrapping_mul(128) as u64,
                    1u64,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                    -1i32,
                )
            };
        }
        __v2 = _res;
        __v1 = __v2;
        font_data = __v1;
        font.data = __v1 as *mut u8;
        if ::slate_support::opaque_is_null(font.data) {
            return ENOMEM.wrapping_neg();
        }
    } else {
        font.data = core::ptr::null_mut::<u8>();
    }
    {
        let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
        let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_3 = ::slate_support::Guard(
            &mut || class_console_lock_destructor(__slate_cleanup_ptr_3 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_console_lock_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                if (unsafe { (*vc).vc_mode as i32 }) != KD_TEXT {
                    return EINVAL.wrapping_neg();
                }
                if (unsafe { (*(*vc).vc_sw).con_font_get }) == None {
                    return ENOSYS.wrapping_neg();
                }
                let ret: i32 = unsafe {
                    (*(*vc).vc_sw).con_font_get
                        .unwrap()(vc, core::ptr::addr_of_mut!(font), vpitch)
                };
                if ret != 0 {
                    return ret;
                }
            }
            break;
        }
    }
    c = (font.width.wrapping_add(8).wrapping_sub(1) / 8)
        .wrapping_mul(vpitch)
        .wrapping_mul(font.charcount) as i32;
    if !::slate_support::opaque_is_null(unsafe { (*op).data })
        && font.charcount > unsafe { (*op).charcount } {
        return ENOSPC.wrapping_neg();
    }
    if font.width > unsafe { (*op).width } || font.height > unsafe { (*op).height } {
        return ENOSPC.wrapping_neg();
    }
    unsafe {
        (*op).height = font.height;
        (*op).width = font.width;
        (*op).charcount = font.charcount;
    }
    if !::slate_support::opaque_is_null(unsafe { (*op).data })
        && copy_to_user(
            unsafe { (*op).data as *mut () },
            font.data as *const (),
            c as u64,
        ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn con_font_set(vc: *mut vc_data, op: *const console_font_op) -> i32 {
    let mut font: console_font = console_font::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(font) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut size: i32 = 0;
    let vpitch: u32 = if (unsafe { (*op).op }) == (KD_FONT_OP_SET_TALL as u32) {
        unsafe { (*op).height }
    } else {
        32
    };
    if ::slate_support::opaque_is_null(unsafe { (*op).data }) {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*op).charcount }) > (max_font_glyphs as u32) {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*op).width }) <= 0
        || (unsafe { (*op).width }) > (max_font_width as u32)
        || (unsafe { (*op).height }) == 0
        || (unsafe { (*op).height }) > (max_font_height as u32) {
        return EINVAL.wrapping_neg();
    }
    if vpitch < unsafe { (*op).height } {
        return EINVAL.wrapping_neg();
    }
    size = ((unsafe { (*op).width.wrapping_add(8).wrapping_sub(1) }) / 8)
        .wrapping_mul(vpitch)
        .wrapping_mul(unsafe { (*op).charcount }) as i32;
    if size > max_font_size!() {
        return ENOSPC.wrapping_neg();
    }
    let mut font_data: *mut () = core::ptr::null_mut();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(font_data) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    let __v1: *mut u8 = unsafe {
        memdup_user((*op).data as *const (), size as u64) as *mut u8
    };
    font.data = __v1;
    font_data = __v1 as *mut ();
    if IS_ERR(font.data as *const ()) {
        return PTR_ERR(font.data as *const ()) as i32;
    }
    font.charcount = unsafe { (*op).charcount };
    font.width = unsafe { (*op).width };
    font.height = unsafe { (*op).height };
    let mut __UNIQUE_ID_guard_667: __SlateRecord_console_h_734 = class_console_lock_constructor();
    let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_667) as *mut _;
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || class_console_lock_destructor(__slate_cleanup_ptr_2 as *mut _),
    );
    if (unsafe { (*vc).vc_mode as i32 }) != KD_TEXT {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*(*vc).vc_sw).con_font_set }) == None {
        return ENOSYS.wrapping_neg();
    }
    // hide selection and cursor prior font changes
    hide_cursor(vc);
    unsafe {
        (*(*vc).vc_sw).con_font_set
            .unwrap()(
            vc,
            core::ptr::addr_of_mut!(font) as *const console_font,
            vpitch,
            (*op).flags,
        )
    }
}

fn con_font_default(vc: *mut vc_data, op: *mut console_font_op) -> i32 {
    let mut font: console_font = {
        let mut __t0: console_font = unsafe { core::mem::zeroed() };
        __t0.width = unsafe { (*op).width };
        __t0.height = unsafe { (*op).height };
        __t0
    };
    let mut name: __SlateAlign16<[u8; 32]> = __SlateAlign16([0u8; 32]);
    let mut s: *mut u8 = name.0.as_mut_ptr();
    if ::slate_support::opaque_is_null(unsafe { (*op).data }) {
        s = core::ptr::null_mut::<u8>();
    } else {
        if (unsafe {
            strncpy_from_user(
                name.0.as_mut_ptr(),
                (*op).data as *const u8,
                MAX_FONT_NAME.wrapping_sub(1) as i64,
            )
        }) < 0 {
            return EFAULT.wrapping_neg();
        } else {
            name.0[MAX_FONT_NAME.wrapping_sub(1) as usize] = 0;
        }
    }
    {
        let mut scope: __SlateRecord_console_h_734 = class_console_lock_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_console_lock_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_console_lock_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                if (unsafe { (*vc).vc_mode as i32 }) != KD_TEXT {
                    return EINVAL.wrapping_neg();
                }
                if (unsafe { (*(*vc).vc_sw).con_font_default }) == None {
                    return ENOSYS.wrapping_neg();
                }
                // hide selection and cursor prior font changes
                hide_cursor(vc);
                let ret: i32 = unsafe {
                    (*(*vc).vc_sw).con_font_default
                        .unwrap()(vc, core::ptr::addr_of_mut!(font), s as *const u8)
                };
                if ret != 0 {
                    return ret;
                }
            }
            break;
        }
    }
    unsafe {
        (*op).width = font.width;
        (*op).height = font.height;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn con_font_op(vc: *mut vc_data, op: *mut console_font_op) -> i32 {
    match unsafe { (*op).op } {
        0 | 4 => {
            return con_font_set(vc, op as *const console_font_op);
        }
        1 | 5 => {
            return con_font_get(vc, op);
        }
        2 => {
            return con_font_default(vc, op);
        }
        3 => {
            return EINVAL.wrapping_neg(); // was buggy and never really used
        }
        _ => {}
    }
    ENOSYS.wrapping_neg()
}

// Interface exported to selection and vcs.
/// used by selection
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.screen_glyph")]
extern "C" fn screen_glyph(vc: *const vc_data, offset: i32) -> u16 {
    let w: u16 = scr_readw!(screenpos(vc, offset as u32, 1i32 != 0i32));
    let mut c: u16 = ((w as i32) & 0xff) as u16;
    if (w as i32) & unsafe { (*vc).vc_hi_font_mask as i32 } != 0 {
        c = ((c as i32) | 0x100) as u16;
    }
    c
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_screen_glyph_669: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const vc_data, i32) -> u16>, *mut ()>(
        Some(screen_glyph),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.screen_glyph_unicode")]
extern "C" fn screen_glyph_unicode(vc: *const vc_data, n: i32) -> u32 {
    let uni_lines: *mut *mut u32 = unsafe { (*vc).vc_uni_lines };
    if !::slate_support::opaque_is_null(uni_lines) {
        return unsafe {
            *(*uni_lines.wrapping_offset(((n as u32) / (*vc).vc_cols) as isize))
                .wrapping_offset(((n as u32) % (*vc).vc_cols) as isize)
        };
    }
    unsafe { inverse_translate(vc, screen_glyph(vc, n.wrapping_mul(2)), true) as u32 }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_screen_glyph_unicode_670: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const vc_data, i32) -> u32>, *mut ()>(
        Some(screen_glyph_unicode),
    )
};

/// used by vcs - note the word offset
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.vt.screen_pos")]
extern "C" fn screen_pos(vc: *const vc_data, w_offset: i32, viewed: bool) -> *mut u16 {
    screenpos(vc, 2i32.wrapping_mul(w_offset) as u32, viewed)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_screen_pos_671: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const vc_data, i32, bool) -> *mut u16>, *mut ()>(
        Some(screen_pos),
    )
};

#[unsafe(no_mangle)]
extern "C" fn putconsxy(vc: *mut vc_data, xy: *mut u8) {
    hide_cursor(vc);
    unsafe {
        gotoxy(
            vc,
            *xy.wrapping_offset(0 as isize) as i32,
            *xy.wrapping_offset(1 as isize) as i32,
        )
    };
    set_cursor(vc);
}

#[unsafe(no_mangle)]
extern "C" fn vcs_scr_readw(vc: *const vc_data, org: *const u16) -> u16 {
    if (org as u64) == unsafe { (*vc).vc_pos }
        && (unsafe { softcursor_original }) != -1 {
        return unsafe { softcursor_original as u16 };
    }
    scr_readw!(org)
}

#[unsafe(no_mangle)]
extern "C" fn vcs_scr_writew(vc: *mut vc_data, val: u16, org: *mut u16) {
    scr_writew!(val, org);
    if (org as u64) == unsafe { (*vc).vc_pos } {
        unsafe {
            softcursor_original = -1;
        }
        add_softcursor(vc);
    }
}

#[unsafe(no_mangle)]
extern "C" fn vcs_scr_updated(vc: *mut vc_data) {
    notify_update(vc);
}

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_complement_pos_1: [u8; 1] = *b"\0";

static __slate_asm_string_complement_pos_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_con_driver_unregister_callback_3: [u8; 1] = *b"\0";

static __slate_asm_string_con_driver_unregister_callback_4: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_con_driver_unregister_callback_5: [u8; 1] = *b"\0";

static __slate_asm_string_con_driver_unregister_callback_6: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_con_is_bound_1: [u8; 1] = *b"\0";

static __slate_asm_string_con_is_bound_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_con_is_visible_1: [u8; 1] = *b"\0";

static __slate_asm_string_con_is_visible_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_con_shutdown_0: [u8; 1] = *b"\0";

static __slate_asm_string_con_shutdown_1: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_do_bind_con_driver_1: [u8; 1] = *b"\0";

static __slate_asm_string_do_bind_con_driver_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_do_blank_screen_1: [u8; 1] = *b"\0";

static __slate_asm_string_do_blank_screen_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_do_register_con_driver_1: [u8; 1] = *b"\0";

static __slate_asm_string_do_register_con_driver_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_do_unblank_screen_1: [u8; 1] = *b"\0";

static __slate_asm_string_do_unblank_screen_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_flush_scrollback_1: [u8; 1] = *b"\0";

static __slate_asm_string_flush_scrollback_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_invert_screen_1: [u8; 1] = *b"\0";

static __slate_asm_string_invert_screen_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_poke_blanked_console_1: [u8; 1] = *b"\0";

static __slate_asm_string_poke_blanked_console_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_redraw_screen_1: [u8; 1] = *b"\0";

static __slate_asm_string_redraw_screen_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_save_screen_1: [u8; 1] = *b"\0";

static __slate_asm_string_save_screen_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_set_origin_1: [u8; 1] = *b"\0";

static __slate_asm_string_set_origin_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_set_palette_1: [u8; 1] = *b"\0";

static __slate_asm_string_set_palette_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_update_region_1: [u8; 1] = *b"\0";

static __slate_asm_string_update_region_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_vc_allocate_1: [u8; 1] = *b"\0";

static __slate_asm_string_vc_allocate_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_vc_deallocate_1: [u8; 1] = *b"\0";

static __slate_asm_string_vc_deallocate_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_vc_do_resize_1: [u8; 1] = *b"\0";

static __slate_asm_string_vc_do_resize_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_vc_uniscr_check_1: [u8; 1] = *b"\0";

static __slate_asm_string_vc_uniscr_check_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_vc_uniscr_copy_line_1: [u8; 1] = *b"\0";

static __slate_asm_string_vc_uniscr_copy_line_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";

static __slate_asm_string_vt_console_print_1: [u8; 1] = *b"\0";

static __slate_asm_string_vt_console_print_2: [u8; 49] = *b"/home/takashi/c-corpus/linux/drivers/tty/vt/vt.c\0";
