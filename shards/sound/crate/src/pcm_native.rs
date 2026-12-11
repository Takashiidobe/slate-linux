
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
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Digital Audio (PCM) abstract layer
//! Copyright (c) by Jaroslav Kysela <perex@perex.cz>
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
//! array_index_mask_nospec() - generate a mask that is ~0UL when the
//! 	bounds check succeeds and 0 otherwise
//! @idx: array element index
//! @sz: number of elements in array
//!
//! Returns:
//!     0 - (@idx < @sz)
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
//! We do the locked ops that don't return the old value as
//! a mask operation on a byte.
//! Compile time versions of __arch_hweightN()
//! writeable
//! Operation not permitted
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
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! Used to create numbers.
//!
//! NOTE: _IOW means userland is writing and kernel is reading. _IOR
//! means userland is reading and kernel is writing.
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
//! Remapping spinlock architecture specific functions to the corresponding
//! queued spinlock functions.
//! A writer holds the lock
//! Convenience macros for the sake of set_current_state:
//! Instruction opcode for WRMSRNS supported in binutils >= 2.40
//! mutex_init - initialize the mutex
//! @mutex: the mutex to be initialized
//!
//! Initialize the mutex to unlocked state.
//!
//! It is not allowed to initialize an already locked mutex.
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
//! __MAX_NR_ZONES
//! percpu_counter batch for local add or sub
//! Desired design of maximum size and alignment (see RFC2553)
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
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
//! array_index_nospec - sanitize an array index after a bounds check
//!
//! For a code sequence like:
//!
//!     if (index < size) {
//!         index = array_index_nospec(index, size);
//!         val = array[index];
//!     }
//!
//! ...if the CPU speculates past the bounds check then
//! array_index_nospec() will clamp the index within the range of [0,
//! size).
//! Macro to mark a page protection value as UC-
//! MXCSR will be initialized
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
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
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
//! Generate SD flag indexes
//! See the comment in asm-generic/io.h about ioremap_np().
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! ***DANGEROUS*** don't add guard page
//! These are specified by iBCS2
//! The microseconds/nanosecond delay multiplicators are used to convert a
//! constant microseconds/nanoseconds value to a value which can be used by the
//! architectures specific implementation to transform it into loops.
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
// &a[0] degrades to a pointer: a different type from an array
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
// "pse" Page Size Extensions
// "tsc" Time Stamp Counter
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
// Prevent speculative execution past this barrier.
// Atomic operations are already serializing on x86
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
// No such file or directory
// Argument list too long
// Text file busy
// No space left on device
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
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
// @x: first value
// @y: second value
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
// used to decode ioctl numbers..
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
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// disable sas during sighandling
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// Same as rb_first(), but O(1)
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
// Implementation specific max size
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
// mprotect needs to preserve PAT and encryption bits when updating
// vm_page_prot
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
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
// Set the IDR flag and the IDR_FREE tag
// Generate SD flag bits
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
// The maximum constant udelay/ndelay value picked out of thin air to prevent
// too long constant udelays/ndelays.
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
const ACTION_ARG_IGNORE: i32 = 0i32;

/// @a is a power of 2 value
macro_rules! ALIGN__2 {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL__2!($x, $a)
    };
}

/// @a is a power of 2 value
macro_rules! ALIGN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x, $a)
    };
}

const BITS_PER_LONG: i32 = 64i32;

macro_rules! BIT_MASK {
    ($nr:expr) => {
        UL!() << ($nr) % 64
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

/// BUILD_BUG_ON_INVALID() permits the compiler to check the validity of the
/// expression but avoids the generation of any code, even if that expression
/// has side-effects.
macro_rules! BUILD_BUG_ON_INVALID {
    () => {
        core::mem::size_of::<i64>() as u64;
    };
}

const EAGAIN: i32 = 11i32;

const EALREADY: i32 = 114i32;

const EBADFD: i32 = 77i32;

const EBUSY: i32 = 16i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const ENODEV: i32 = 19i32;

const ENOIOCTLCMD: i32 = 515i32;

const ENOMEM: i32 = 12i32;

const ENOSYS: i32 = 38i32;

const ENOTTY: i32 = 25i32;

const ENXIO: i32 = 6i32;

const EOVERFLOW: i32 = 75i32;

const EPIPE: i32 = 32i32;

const EPOLLERR: u32 = 0x00000008i32 as u32;

const EPOLLIN: u32 = 0x00000001i32 as u32;

const EPOLLOUT: u32 = 0x00000004i32 as u32;

const EPOLLRDNORM: u32 = 0x00000040i32 as u32;

const EPOLLWRNORM: u32 = 0x00000100i32 as u32;

const ERESTARTSYS: i32 = 512i32;

const ESTRPIPE: i32 = 86i32;

const FDPUT_FPUT: i32 = 1i32;

const HZ: i32 = 1000i32;

macro_rules! INIT_VM_FLAG {
    () => {
        BIT!(VMA_MAYWRITE_BIT as i32)
    };
}

macro_rules! INIT_VM_FLAG__2 {
    () => {
        BIT!(VMA_DONTEXPAND_BIT as i32)
    };
}

macro_rules! INIT_VM_FLAG__3 {
    () => {
        BIT!(VMA_WRITE_BIT as i32)
    };
}

macro_rules! INIT_VM_FLAG__4 {
    () => {
        BIT!(VMA_DONTDUMP_BIT as i32)
    };
}

macro_rules! INIT_VM_FLAG__5 {
    () => {
        BIT!(VMA_READ_BIT as i32)
    };
}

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

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const LONG_MAX: i64 = (!0u64 >> 1i32) as i64;

macro_rules! MAJOR {
    ($dev:expr) => {
        (($dev) >> 20i32) as u32
    };
}

macro_rules! MASK_BIT {
    ($i:expr) => {
        1u32 << (($i) & 31)
    };
}

macro_rules! MASK_OFS {
    ($i:expr) => {
        ($i) >> 5i32
    };
}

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

const MAX_SCHEDULE_TIMEOUT: i64 = (!0u64 >> 1i32) as i64;

macro_rules! MINOR {
    ($dev:expr) => {
        (($dev) & (1u32 << 20i32).wrapping_sub(1)) as u32
    };
}

const MSEC_PER_SEC: i64 = 1000i64;

const NUM_VMA_FLAG_BITS: i32 = 64i32;

const O_NONBLOCK: i32 = 1i32 << 11i32;

/// to align the pointer to the (next) page boundary
macro_rules! PAGE_ALIGN {
    ($addr:expr) => {
        ALIGN!($addr, 1u64 << 12i32)
    };
}

const PAGE_SHIFT: i32 = 12i32;

macro_rules! PAGE_SIZE {
    () => {
        _AC!() << 12i32
    };
}

/// macro for simplified cast
macro_rules! PARAM_MASK_BIT {
    ($b:expr) => {
        1u32 << $b
    };
}

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

macro_rules! PCM_RUNTIME_CHECK {
    ($sub:expr) => {
        snd_BUG_ON!($sub.is_null() || unsafe { (*$sub).runtime.is_null() })
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const RWSEM_WRITER_LOCKED: u64 = 1u64 << 0i32;

const SINGLE_DEPTH_NESTING: i32 = 1i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const SNDRV_DEVICE_TYPE_PCM_CAPTURE: i32 = 24i32;

const SNDRV_DEVICE_TYPE_PCM_PLAYBACK: i32 = 16i32;

const SNDRV_MASK_SIZE: i32 = 64i32 / 32i32;

const SNDRV_PCM_ACCESS_MMAP_COMPLEX: i32 = 2i32;

const SNDRV_PCM_ACCESS_MMAP_INTERLEAVED: i32 = 0i32;

const SNDRV_PCM_ACCESS_MMAP_NONINTERLEAVED: i32 = 1i32;

const SNDRV_PCM_ACCESS_RW_INTERLEAVED: i32 = 3i32;

const SNDRV_PCM_ACCESS_RW_NONINTERLEAVED: i32 = 4i32;

const SNDRV_PCM_FORMAT_S32_LE: i32 = 10i32;

const SNDRV_PCM_HW_PARAMS_NO_PERIOD_WAKEUP: i32 = 1i32 << 2i32;

const SNDRV_PCM_HW_PARAM_ACCESS: i32 = 0i32;

const SNDRV_PCM_HW_PARAM_BUFFER_BYTES: i32 = 18i32;

const SNDRV_PCM_HW_PARAM_BUFFER_SIZE: i32 = 17i32;

const SNDRV_PCM_HW_PARAM_BUFFER_TIME: i32 = 16i32;

const SNDRV_PCM_HW_PARAM_CHANNELS: i32 = 10i32;

const SNDRV_PCM_HW_PARAM_FIRST_INTERVAL: i32 = 8i32;

const SNDRV_PCM_HW_PARAM_FIRST_MASK: i32 = 0i32;

const SNDRV_PCM_HW_PARAM_FORMAT: i32 = 1i32;

const SNDRV_PCM_HW_PARAM_FRAME_BITS: i32 = 9i32;

const SNDRV_PCM_HW_PARAM_LAST_INTERVAL: i32 = 19i32;

const SNDRV_PCM_HW_PARAM_LAST_MASK: i32 = 2i32;

const SNDRV_PCM_HW_PARAM_PERIODS: i32 = 15i32;

const SNDRV_PCM_HW_PARAM_PERIOD_BYTES: i32 = 14i32;

const SNDRV_PCM_HW_PARAM_PERIOD_SIZE: i32 = 13i32;

const SNDRV_PCM_HW_PARAM_PERIOD_TIME: i32 = 12i32;

const SNDRV_PCM_HW_PARAM_RATE: i32 = 11i32;

const SNDRV_PCM_HW_PARAM_SAMPLE_BITS: i32 = 8i32;

const SNDRV_PCM_HW_PARAM_SUBFORMAT: i32 = 2i32;

const SNDRV_PCM_INFO_COMPLEX: i32 = 0x00000400i32;

const SNDRV_PCM_INFO_DRAIN_TRIGGER: i32 = 0x40000000i32;

const SNDRV_PCM_INFO_EXPLICIT_SYNC: i32 = 0x10000000i32;

const SNDRV_PCM_INFO_FIFO_IN_FRAMES: u32 = 0x80000000u32;

const SNDRV_PCM_INFO_HAS_WALL_CLOCK: i32 = 0x01000000i32;

const SNDRV_PCM_INFO_INTERLEAVED: i32 = 0x00000100i32;

const SNDRV_PCM_INFO_MMAP_VALID: i32 = 0x00000002i32;

const SNDRV_PCM_INFO_MMAP: i32 = 0x00000001i32;

const SNDRV_PCM_INFO_NONINTERLEAVED: i32 = 0x00000200i32;

const SNDRV_PCM_INFO_NO_PERIOD_WAKEUP: i32 = 0x00800000i32;

const SNDRV_PCM_INFO_PAUSE: i32 = 0x00080000i32;

const SNDRV_PCM_INFO_RESUME: i32 = 0x00040000i32;

const SNDRV_PCM_INFO_SYNC_APPLPTR: i32 = 0x00000020i32;

const SNDRV_PCM_IOCTL1_CHANNEL_INFO: i32 = 2i32;

const SNDRV_PCM_IOCTL1_FIFO_SIZE: i32 = 4i32;

const SNDRV_PCM_IOCTL1_RESET: i32 = 0i32;

const SNDRV_PCM_IOCTL1_SYNC_ID: i32 = 5i32;

const SNDRV_PCM_RATE_CONTINUOUS: u32 = 1u32 << 30i32;

const SNDRV_PCM_RATE_KNOT: u32 = 1u32 << 31i32;

const SNDRV_PCM_STATE_DISCONNECTED: i32 = 8i32;

const SNDRV_PCM_STATE_DRAINING: i32 = 5i32;

const SNDRV_PCM_STATE_OPEN: i32 = 0i32;

const SNDRV_PCM_STATE_PAUSED: i32 = 6i32;

const SNDRV_PCM_STATE_PREPARED: i32 = 2i32;

const SNDRV_PCM_STATE_RUNNING: i32 = 3i32;

const SNDRV_PCM_STATE_SETUP: i32 = 1i32;

const SNDRV_PCM_STATE_SUSPENDED: i32 = 7i32;

const SNDRV_PCM_STATE_XRUN: i32 = 4i32;

const SNDRV_PCM_SUBFORMAT_MSBITS_MAX: i32 = 1i32;

const SNDRV_PCM_SUBFORMAT_STD: i32 = 0i32;

const SNDRV_PCM_SYNC_PTR_APPL: i32 = 1i32 << 1i32;

const SNDRV_PCM_SYNC_PTR_AVAIL_MIN: i32 = 1i32 << 2i32;

const SNDRV_PCM_SYNC_PTR_HWSYNC: i32 = 1i32 << 0i32;

const SNDRV_PCM_TRIGGER_DRAIN: i32 = 6i32;

const SNDRV_PCM_TRIGGER_PAUSE_PUSH: i32 = 2i32;

const SNDRV_PCM_TRIGGER_PAUSE_RELEASE: i32 = 3i32;

const SNDRV_PCM_TRIGGER_RESUME: i32 = 5i32;

const SNDRV_PCM_TRIGGER_START: i32 = 1i32;

const SNDRV_PCM_TRIGGER_STOP: i32 = 0i32;

const SNDRV_PCM_TRIGGER_SUSPEND: i32 = 4i32;

macro_rules! SNDRV_PCM_VERSION {
    () => {
        SNDRV_PROTOCOL_VERSION!(2i32, 0i32, 18i32)
    };
}

macro_rules! SNDRV_PROTOCOL_VERSION {
    ($major:expr, $minor:expr, $subminor:expr) => {
        ($major) << 16i32 | ($minor) << 8i32 | $subminor
    };
}

macro_rules! SOFTIRQ_DISABLE_OFFSET {
    () => {
        2u64.wrapping_mul(1u64 << 0i32.wrapping_add(8i32))
    };
}

macro_rules! S_ISCHR {
    ($m:expr) => {
        (($m) as i32) & 0o0170000 == 0o020000
    };
}

const TASK_INTERRUPTIBLE: i32 = 0x00000001i32;

const TASK_UNINTERRUPTIBLE: i32 = 0x00000002i32;

const TIF_NOTIFY_SIGNAL: i32 = 2i32;

const TIF_SIGPENDING: i32 = 1i32;

const UINT_MAX: u32 = !0u32;

const ULONG_MAX: u64 = !0u64;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! VM_BUG_ON_FOLIO {
    () => {
        VM_BUG_ON!();
    };
}

macro_rules! VM_BUG_ON {
    () => {
        BUILD_BUG_ON_INVALID!();
    };
}

macro_rules! VM_DONTDUMP {
    () => {
        INIT_VM_FLAG__4!()
    };
}

macro_rules! VM_DONTEXPAND {
    () => {
        INIT_VM_FLAG__2!()
    };
}

macro_rules! VM_MAYWRITE {
    () => {
        INIT_VM_FLAG!()
    };
}

macro_rules! VM_READ {
    () => {
        INIT_VM_FLAG__5!()
    };
}

macro_rules! VM_WARN_ON_ONCE {
    () => {
        BUILD_BUG_ON_INVALID!();
    };
}

macro_rules! VM_WRITE {
    () => {
        INIT_VM_FLAG__3!()
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _AC__3 {
    () => {
        __AC__3!()
    };
}

const _BITOPS_LONG_SHIFT: i32 = 6i32;

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC__3 {
    () => {
        0xffffffff80000000u64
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

macro_rules! __ALIGN_KERNEL__2 {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u32).wrapping_sub(1))
    };
}

macro_rules! __ALIGN_KERNEL {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u64).wrapping_sub(1))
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

macro_rules! __READ_ONCE {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i32) }
    };
}

macro_rules! __READ_ONCE__2 {
    ($x:expr) => {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!($x) as *const i64) }
    };
}

macro_rules! __START_KERNEL_map {
    () => {
        _AC__3!()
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

macro_rules! __WRITE_ONCE__2 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut i32, $val)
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

/// __acquire() - function to acquire context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that acquires the given context lock instance @x exclusively.
macro_rules! __acquire {
    () => {
        __acquire_ctx_lock!();
    };
}

macro_rules! __acquire_ctx_lock {
    () => {};
}

macro_rules! __assume_ctx_lock {
    ($var:expr) => {
        $var;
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
        if unsafe { __slate_intrinsic_1c5364fcd9da51fe($word) } {
            ((($word) as u64).trailing_zeros() as i32) as u64
        } else {
            variable__ffs(($word) as u64)
        }
    };
}

macro_rules! __is_cond_ptr__3 {
    () => {
        unsafe { class_pcm_stream_lock_irq_is_conditional }
    };
}

macro_rules! __is_cond_ptr {
    () => {
        unsafe { class_mutex_is_conditional }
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

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__5 {
    () => {
        core::mem::size_of::<__SlateRecord_pcm_native_c_231>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__7 {
    () => {
        core::mem::size_of::<__SlateRecord_pcm_native_c_231_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__13 {
    () => {
        core::mem::size_of::<__SlateRecord_pcm_native_c_237>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__32 {
    () => {
        core::mem::size_of::<__SlateRecord_pcm_native_c_232_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__73 {
    () => {
        core::mem::size_of::<__SlateRecord_pcm_native_c_237_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__86 {
    () => {
        core::mem::size_of::<__SlateRecord_pcm_native_c_232>() as i32
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word {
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
macro_rules! __native_word__3 {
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

macro_rules! __pa {
    ($x:expr) => {
        __phys_addr!(($x) as u64)
    };
}

macro_rules! __phys_addr {
    ($x:expr) => {
        __phys_addr_nodebug($x)
    };
}

/// __release() - function to release context lock exclusively
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x.
macro_rules! __release {
    () => {
        __release_ctx_lock!();
    };
}

macro_rules! __release_ctx_lock {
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
macro_rules! __sign_use__4 {
    ($ux:expr) => {
        if is_signed_type__4!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<i64>() as u64) < 4) as i32),
                )
        }
    };
}

macro_rules! __types_ok__4 {
    ($ux:expr, $uy:expr) => {
        __sign_use__4!($ux) & __sign_use__4!($uy)
    };
}

macro_rules! __uaccess_end {
    () => {
        clac();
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

macro_rules! access_ok__2 {
    ($addr:expr, $size:expr) => {
        likely!(__access_ok($addr, $size))
    };
}

macro_rules! alloc_tag_restore {
    () => {};
}

macro_rules! arch_atomic_fetch_sub {
    ($i:expr, $v:expr) => {
        arch_atomic_fetch_add($i.wrapping_neg(), $v)
    };
}

macro_rules! bitmap_size {
    ($nbits:expr) => {
        ALIGN__2!($nbits, 64i32) / 8
    };
}

/// Many architecture-specific non-atomic bitops contain inline asm code and due
/// to that the compiler can't optimize them to compile-time expressions or
/// constants. In contrary, generic_*() helpers are defined in pure C and
/// compilers optimize them just well.
/// Therefore, to make `unsigned long foo = 0; __set_bit(BAR, &foo)` effectively
/// equal to `unsigned long foo = BIT(BAR)`, pick the generic C alternative when
/// the arguments can be resolved at compile time. That expression itself is a
/// constant and doesn't bring any functional changes to the rest of cases.
/// The casts to `uintptr_t` are needed to mitigate `-Waddress` warnings when
/// passing a bitmap from .bss or .data (-> `!!addr` is always true).
macro_rules! bitop {
    ($nr:expr, $addr:expr) => {
        {
            let __v: i32 = if (unsafe {
                __slate_intrinsic_a39e427d3b6c2df4($nr)
                    && __slate_intrinsic_1cfe0293d0a2af8d((($addr) as u64) != 0)
            }) && (($addr) as u64) != 0
                && unsafe {
                    __slate_intrinsic_f217c4720f04f6db(*(($addr) as *const u64))
                } {
                const_test_bit(($nr) as u64, ($addr) as *const u64) as i32
            } else {
                _test_bit(($nr) as u64, ($addr) as *const u64) as i32
            };
            __v
        }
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

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__37 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__29!($type) as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__11 {
    ($ptr:expr) => {
        {
            let mut __v: *mut snd_pcm_substream;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__16!() as isize)) as *mut ())
                    as *mut snd_pcm_substream
            };
            __v
        }
    };
}

/// data_race - mark an expression as containing intentional data races
///
/// This data_race() macro is useful for situations in which data races
/// should be forgiven.  One example is diagnostic code that accesses
/// shared variables but is not a part of the core synchronization design.
/// For example, if accesses to a given variable are protected by a lock,
/// except for diagnostic code, then the accesses under the lock should
/// be plain C-language accesses and those in the diagnostic code should
/// use data_race().  This way, KCSAN will complain if buggy lockless
/// accesses to that variable are introduced, even if the buggy accesses
/// are protected by READ_ONCE() or WRITE_ONCE().
///
/// This macro *does not* affect normal code generation, but is a hint
/// to tooling that data races here are to be ignored.  If the access must
/// be atomic *and* KCSAN should ignore the access, use both data_race()
/// and READ_ONCE(), for example, data_race(READ_ONCE(x)).
macro_rules! data_race {
    ($expr:expr) => {
        {
            let mut __v: u32;
            __kcsan_disable_current();
            let __v2: u32 = $expr;
            __kcsan_enable_current();
            __v = __v2;
            __v
        }
    };
}

macro_rules! debug_normal_state_change {
    () => {};
}

macro_rules! dev_dbg {
    ($dev:expr, $fmt:expr, $__VA_ARGS____0:expr) => {
        dev_no_printk!(c"\x017".as_ptr() as *mut u8, $dev, $fmt, $__VA_ARGS____0);
    };
}

macro_rules! dev_dbg__2 {
    ($dev:expr, $fmt:expr) => {
        dev_no_printk__2!(c"\x017".as_ptr() as *mut u8, $dev, $fmt);
    };
}

/// Dummy dev_printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! dev_no_printk__2 {
    ($level:expr, $dev:expr, $fmt:expr) => {
        if 0i32 != 0i32 {
            unsafe {
                _dev_printk(
                    ($level) as *const u8,
                    ($dev) as *const device,
                    ($fmt) as *const u8,
                )
            };
        }
    };
}

/// Dummy dev_printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! dev_no_printk {
    ($level:expr, $dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        if 0i32 != 0i32 {
            unsafe {
                _dev_printk(
                    ($level) as *const u8,
                    ($dev) as *const device,
                    ($fmt) as *const u8,
                    $($__VA_ARGS__,)*
                )
            };
        }
    };
}

macro_rules! fd_file {
    ($f:expr) => {
        ($f.word & (!(1i32 | 2i32) as u64)) as *mut file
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

/// instrument_get_user() - add instrumentation to get_user()-like macros
/// @to: destination variable, may not be address-taken
///
/// get_user() and friends are fragile, so it may depend on the implementation
/// whether the instrumentation happens before or after the data is copied from
/// the userspace.
macro_rules! instrument_get_user__2 {
    ($to:expr) => {
        let mut __v: u64;
        let mut __tmp: u64 = ($to) as u64;
        kmsan_unpoison_memory(
            core::ptr::addr_of_mut!(__tmp) as *const (),
            core::mem::size_of::<u64>() as u64,
        );
        let __v2: u64 = __tmp;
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
macro_rules! instrument_put_user__4 {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<u64>() as u64,
            0u64,
        );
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
macro_rules! instrument_put_user__2 {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<u32>() as u64,
            0u64,
        );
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
            core::mem::size_of::<i64>() as u64,
            0u64,
        );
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
macro_rules! instrument_put_user {
    ($from:expr, $ptr:expr) => {
        kmsan_copy_to_user(
            ($ptr) as *mut (),
            core::ptr::addr_of_mut!($from) as *const (),
            core::mem::size_of::<i32>() as u64,
            0u64,
        );
    };
}

macro_rules! is_oss_stream {
    () => {
        0i32
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__4 {
    () => {
        (1i32.wrapping_neg() as i64) < (1i32 as i64)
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

macro_rules! kcsan_mb {
    () => {};
}

macro_rules! kcsan_release {
    () => {};
}

macro_rules! kcsan_rmb {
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

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__26 {
    ($ptr:expr, $type:ty) => {
        container_of__37!($ptr, $type)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__3 {
    ($ptr:expr) => {
        container_of__11!($ptr)
    };
}

/// list_entry_is_head - test if the entry points to the head of the list
/// @pos:	the type * to cursor
/// @head:	the head for your list.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry_is_head {
    ($pos:expr, $head:expr, $member:ident) => {
        list_is_head(
            unsafe { core::ptr::addr_of_mut!((*$pos).$member) as *const list_head },
            ($head) as *const list_head,
        )
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__2 {
    ($ptr:expr) => {
        unsafe { list_entry__3!((*$ptr).next) }
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__21 {
    ($ptr:expr, $type:ty) => {
        unsafe { list_entry__26!((*$ptr).next, $type) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__3 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__3!((*$pos).$member.next) }
    };
}

macro_rules! lockdep_assert_held_write {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

macro_rules! mutex_lock_nested {
    ($lock:expr) => {
        unsafe { mutex_lock($lock) };
    };
}

macro_rules! offsetof__29 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, link_list) as u64
    };
}

macro_rules! offsetof__16 {
    () => {
        core::mem::offset_of!(snd_pcm_substream, link_list) as u64
    };
}

/// page_folio - Converts from page to folio.
/// @p: The page.
///
/// Every page is part of a folio.  This function cannot be called on a
/// NULL pointer.
///
/// Context: No reference, nor lock is required on @page.  If the caller
/// does not hold a reference, this call may race with a folio split, so
/// it should re-check the folio still contains this page after gaining
/// a reference on the folio.
/// Return: The folio which contains this page.
macro_rules! page_folio {
    ($p:expr) => {
        _compound_head(($p) as *const page) as *mut folio
    };
}

macro_rules! page_ref_tracepoint_active {
    () => {
        0i32
    };
}

/// pause callbacks: pass boolean (to start pause or resume) as state argument
macro_rules! pause_pushed {
    ($state:expr) => {
        ($state) != 0
    };
}

macro_rules! pcm_dbg {
    ($pcm:expr, $fmt:expr) => {
        unsafe {
            dev_dbg__2!((*(*$pcm).card).dev, $fmt);
        }
    };
}

macro_rules! pcm_dbg__3 {
    ($pcm:expr, $fmt:expr, $__VA_ARGS____0:expr) => {
        unsafe {
            dev_dbg!((*(*$pcm).card).dev, $fmt, $__VA_ARGS____0);
        }
    };
}

macro_rules! pgprot_val {
    ($x:expr) => {
        $x.pgprot
    };
}

macro_rules! preempt_count_add {
    ($val:expr) => {
        __preempt_count_add(($val) as i32);
    };
}

macro_rules! raw_spin_lock {
    ($lock:expr) => {
        unsafe { _raw_spin_lock($lock) };
    };
}

macro_rules! raw_spin_lock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_lock_irq($lock) };
    };
}

macro_rules! raw_spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        $flags = unsafe { _raw_spin_lock_irqsave($lock) };
    };
}

macro_rules! raw_spin_lock_irqsave_nested {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        $flags = unsafe { _raw_spin_lock_irqsave($lock) };
    };
}

/// Always evaluate the 'subclass' argument to avoid that the compiler
/// warns about set-but-not-used variables when building with
/// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
macro_rules! raw_spin_lock_nested {
    ($lock:expr, $subclass:expr) => {
        $subclass;
        unsafe { _raw_spin_lock($lock) };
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

macro_rules! raw_spin_unlock_irq {
    ($lock:expr) => {
        unsafe { _raw_spin_unlock_irq($lock) };
    };
}

macro_rules! raw_spin_unlock_irqrestore {
    ($lock:expr, $flags:expr) => {
        typecheck!(u64);
        unsafe { _raw_spin_unlock_irqrestore($lock, $flags) };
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

macro_rules! snd_BUG_ON {
    ($condition:expr) => {
        {
            let mut __v: i64;
            let __ret_warn_on: i32 = !(!$condition) as i32;
            __v = !(!(__ret_warn_on != 0)) as i64;
            __v
        }
    };
}

macro_rules! snd_pcm_get_dma_buf {
    ($substream:expr) => {
        unsafe { (*(*$substream).runtime).dma_buffer_p }
    };
}

/// snd_pcm_stream_lock_irqsave - Lock the PCM stream
/// @substream: PCM substream
/// @flags: irq flags
///
/// This locks the PCM stream like snd_pcm_stream_lock() but with the local
/// IRQ (only when nonatomic is false).  In nonatomic case, this is identical
/// as snd_pcm_stream_lock().
macro_rules! snd_pcm_stream_lock_irqsave {
    ($substream:expr, $flags:expr) => {
        typecheck!(u64);
        $flags = _snd_pcm_stream_lock_irqsave($substream);
    };
}

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release!();
        __acquire!();
    };
}

macro_rules! spin_lock_irqsave_nested {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave_nested!(spinlock_check($lock), $flags);
        __release!();
        __acquire!();
    };
}

macro_rules! spin_lock_nested {
    ($lock:expr, $subclass:expr) => {
        raw_spin_lock_nested!(spinlock_check($lock), $subclass);
        __release!();
        __acquire!();
    };
}

macro_rules! static_branch_unlikely {
    ($x:expr) => {
        {
            let mut __v: i64;
            let mut branch: bool = false;
            branch = arch_static_branch__const1(
                unsafe { core::ptr::addr_of_mut!((*$x).key) },
                0i32 != 0i32,
            );
            __v = !(!branch) as i64;
            __v
        }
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

/// strscpy - Copy a C-string into a sized buffer
/// @dst: Where to copy the string to
/// @src: Where to copy the string from
/// @...: Size of destination buffer (optional)
///
/// Copy the source string @src, or as much of it as fits, into the
/// destination @dst buffer. The behavior is undefined if the string
/// buffers overlap. The destination @dst buffer is always NUL terminated,
/// unless it's zero-sized.
///
/// The size argument @... is only required when @dst is not an array, or
/// when the copy needs to be smaller than sizeof(@dst).
///
/// Preferred to strncpy() since it always returns a valid string, and
/// doesn't unnecessarily force the tail of the destination buffer to be
/// zero padded. If padding is desired please use strscpy_pad().
///
/// Returns the number of characters copied in @dst (not including the
/// trailing %NUL) or -E2BIG if @size is 0 or the copy from @src was
/// truncated.
macro_rules! strscpy__22 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                ($dst) as *mut u8,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__5!() as u64)
                    .wrapping_add(__must_be_cstr__7!() as u64),
            )
        };
    };
}

/// strscpy - Copy a C-string into a sized buffer
/// @dst: Where to copy the string to
/// @src: Where to copy the string from
/// @...: Size of destination buffer (optional)
///
/// Copy the source string @src, or as much of it as fits, into the
/// destination @dst buffer. The behavior is undefined if the string
/// buffers overlap. The destination @dst buffer is always NUL terminated,
/// unless it's zero-sized.
///
/// The size argument @... is only required when @dst is not an array, or
/// when the copy needs to be smaller than sizeof(@dst).
///
/// Preferred to strncpy() since it always returns a valid string, and
/// doesn't unnecessarily force the tail of the destination buffer to be
/// zero padded. If padding is desired please use strscpy_pad().
///
/// Returns the number of characters copied in @dst (not including the
/// trailing %NUL) or -E2BIG if @size is 0 or the copy from @src was
/// truncated.
macro_rules! strscpy__24 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                ($dst) as *mut u8,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__13!() as u64)
                    .wrapping_add(__must_be_cstr__73!() as u64),
            )
        };
    };
}

/// strscpy - Copy a C-string into a sized buffer
/// @dst: Where to copy the string to
/// @src: Where to copy the string from
/// @...: Size of destination buffer (optional)
///
/// Copy the source string @src, or as much of it as fits, into the
/// destination @dst buffer. The behavior is undefined if the string
/// buffers overlap. The destination @dst buffer is always NUL terminated,
/// unless it's zero-sized.
///
/// The size argument @... is only required when @dst is not an array, or
/// when the copy needs to be smaller than sizeof(@dst).
///
/// Preferred to strncpy() since it always returns a valid string, and
/// doesn't unnecessarily force the tail of the destination buffer to be
/// zero padded. If padding is desired please use strscpy_pad().
///
/// Returns the number of characters copied in @dst (not including the
/// trailing %NUL) or -E2BIG if @size is 0 or the copy from @src was
/// truncated.
macro_rules! strscpy__38 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                ($dst) as *mut u8,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__86!() as u64)
                    .wrapping_add(__must_be_cstr__32!() as u64),
            )
        };
    };
}

macro_rules! task_thread_info {
    ($task:expr) => {
        unsafe { core::ptr::addr_of_mut!((*$task).thread_info) }
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! trace_hw_interval_param_enabled {
    () => {
        0i32
    };
}

macro_rules! trace_hw_mask_param_enabled {
    () => {
        0i32
    };
}

macro_rules! trace_set_current_state {
    ($state_value:expr) => {
        if tracepoint_enabled!() != 0 {
            unsafe { __trace_set_current_state($state_value) };
        }
    };
}

macro_rules! tracepoint_enabled {
    () => {
        unsafe {
            static_branch_unlikely!(
                core::ptr::addr_of_mut!(__tracepoint_sched_set_state_tp.key)
            )
        }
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

/// virt_to_page(kaddr) returns a valid pointer if and only if
/// virt_addr_valid(kaddr) returns true.
macro_rules! virt_to_page {
    ($kaddr:expr) => {
        unsafe {
            (vmemmap_base as *mut page)
                .wrapping_offset((__pa!($kaddr) >> 12i32) as isize)
        }
    };
}

macro_rules! wake_up {
    ($x:expr) => {
        unsafe {
            __wake_up(
                $x,
                (0x00000001i32 | 0x00000002i32) as u32,
                1i32,
                core::ptr::null_mut::<()>(),
            )
        };
    };
}

unsafe extern "C" {
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut phys_base: u64;
    static mut page_offset_base: u64;
    static mut vmemmap_base: u64;
    static mut __invalid_size_argument_for_IOC: u32;
    static mut boot_cpu_data: cpuinfo_x86;
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut __tracepoint_sched_set_state_tp: tracepoint;
    static mut jiffies: u64;
    static mut sighand_cachep: *mut kmem_cache;
    static mut USER_PTR_MAX: u64;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static mut snd_major: i32;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn cachemode2protval(arg0: u32) -> u64;
    fn ____wrong_branch_error() -> bool;
    fn __xchg_wrong_size();
    fn __cmpxchg_wrong_size();
    fn __xadd_wrong_size();
    fn memdup_user(arg0: *const (), arg1: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn sized_strscpy(arg0: *mut u8, arg1: *const u8, arg2: u64) -> i64;
    fn __compiletime_assert_14();
    fn __compiletime_assert_15();
    fn __compiletime_assert_16();
    fn __compiletime_assert_19();
    fn __compiletime_assert_20();
    fn __local_bh_enable_ip(arg0: u64, arg1: u32);
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_trylock(arg0: *mut raw_spinlock) -> i32;
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn schedule_timeout(arg0: i64) -> i64;
    fn schedule();
    fn __trace_set_current_state(arg0: i32);
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_trylock(arg0: *mut mutex) -> i32;
    fn mutex_unlock(arg0: *mut mutex);
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn down_read(arg0: *mut rw_semaphore);
    fn down_write(arg0: *mut rw_semaphore);
    fn up_read(arg0: *mut rw_semaphore);
    fn up_write(arg0: *mut rw_semaphore);
    fn default_wake_function(
        arg0: *mut wait_queue_entry,
        arg1: u32,
        arg2: i32,
        arg3: *mut (),
    ) -> i32;
    fn add_wait_queue(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn remove_wait_queue(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn __wake_up(arg0: *mut wait_queue_head, arg1: u32, arg2: i32, arg3: *mut ()) -> i32;
    fn init_wait_entry(arg0: *mut wait_queue_entry, arg1: i32);
    fn prepare_to_wait(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    );
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn ktime_get_raw_ts64(arg0: *mut timespec64);
    fn ktime_get_ts64(arg0: *mut timespec64);
    fn ktime_get_real_ts64(arg0: *mut timespec64);
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn __compiletime_assert_191();
    fn __vma_start_write(arg0: *mut vm_area_struct, arg1: i32) -> i32;
    fn __get_user_bad() -> i32;
    fn __put_user_bad();
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn nonseekable_open(arg0: *mut inode, arg1: *mut file) -> i32;
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
    fn vm_iomap_memory(arg0: *mut vm_area_struct, arg1: u64, arg2: u64) -> i32;
    fn try_module_get(arg0: *mut module) -> bool;
    fn module_put(arg0: *mut module);
    fn fput(arg0: *mut file);
    fn fdget(arg0: u32) -> fd;
    fn _dev_printk(arg0: *const u8, arg1: *const device, arg2: *const u8, ...);
    fn put_device(arg0: *mut device);
    fn cpu_latency_qos_request_active(arg0: *mut pm_qos_request) -> bool;
    fn cpu_latency_qos_add_request(arg0: *mut pm_qos_request, arg1: i32);
    fn cpu_latency_qos_remove_request(arg0: *mut pm_qos_request);
    fn dma_can_mmap(arg0: *mut device) -> bool;
    fn snd_power_wait(arg0: *mut snd_card) -> i32;
    fn snd_lookup_minor_data(arg0: u32, arg1: i32) -> *mut ();
    fn snd_card_file_add(arg0: *mut snd_card, arg1: *mut file) -> i32;
    fn snd_card_file_remove(arg0: *mut snd_card, arg1: *mut file) -> i32;
    fn snd_fasync_helper(
        arg0: i32,
        arg1: *mut file,
        arg2: i32,
        arg3: *mut *mut snd_fasync,
    ) -> i32;
    fn snd_dma_buffer_mmap(arg0: *mut snd_dma_buffer, arg1: *mut vm_area_struct) -> i32;
    fn snd_dma_buffer_sync(arg0: *mut snd_dma_buffer, arg1: u32);
    fn snd_sgbuf_get_page(arg0: *mut snd_dma_buffer, arg1: u64) -> *mut page;
    fn snd_pcm_attach_substream(
        arg0: *mut snd_pcm,
        arg1: i32,
        arg2: *mut file,
        arg3: *mut *mut snd_pcm_substream,
    ) -> i32;
    fn snd_pcm_detach_substream(arg0: *mut snd_pcm_substream);
    fn snd_interval_refine(arg0: *mut snd_interval, arg1: *const snd_interval) -> i32;
    fn snd_interval_list(
        arg0: *mut snd_interval,
        arg1: u32,
        arg2: *const u32,
        arg3: u32,
    ) -> i32;
    fn snd_pcm_hw_constraint_mask64(
        arg0: *mut snd_pcm_runtime,
        arg1: i32,
        arg2: u64,
    ) -> i32;
    fn snd_pcm_hw_constraint_minmax(
        arg0: *mut snd_pcm_runtime,
        arg1: i32,
        arg2: u32,
        arg3: u32,
    ) -> i32;
    fn snd_pcm_hw_constraint_integer(arg0: *mut snd_pcm_runtime, arg1: i32) -> i32;
    fn snd_pcm_hw_constraint_list(
        arg0: *mut snd_pcm_runtime,
        arg1: u32,
        arg2: i32,
        arg3: *const snd_pcm_hw_constraint_list,
    ) -> i32;
    fn snd_pcm_hw_rule_add(
        arg0: *mut snd_pcm_runtime,
        arg1: u32,
        arg2: i32,
        arg3: Option<unsafe extern "C" fn(*mut snd_pcm_hw_params, *mut snd_pcm_hw_rule) -> i32>,
        arg4: *mut (),
        arg5: i32,
        ...
    ) -> i32;
    fn snd_pcm_format_linear(arg0: i32) -> i32;
    fn snd_pcm_format_width(arg0: i32) -> i32;
    fn snd_pcm_format_physical_width(arg0: i32) -> i32;
    fn snd_pcm_format_set_silence(arg0: i32, arg1: *mut (), arg2: u32) -> i32;
    fn snd_pcm_lib_ioctl(arg0: *mut snd_pcm_substream, arg1: u32, arg2: *mut ()) -> i32;
    fn __snd_pcm_lib_xfer(
        arg0: *mut snd_pcm_substream,
        arg1: *mut (),
        arg2: bool,
        arg3: u64,
        arg4: bool,
    ) -> i64;
    fn snd_pcm_lib_malloc_pages(arg0: *mut snd_pcm_substream, arg1: u64) -> i32;
    fn snd_pcm_lib_free_pages(arg0: *mut snd_pcm_substream) -> i32;
    fn snd_pcm_hw_param_first(
        arg0: *mut snd_pcm_substream,
        arg1: *mut snd_pcm_hw_params,
        arg2: i32,
        arg3: *mut i32,
    ) -> i32;
    fn snd_pcm_hw_param_last(
        arg0: *mut snd_pcm_substream,
        arg1: *mut snd_pcm_hw_params,
        arg2: i32,
        arg3: *mut i32,
    ) -> i32;
    fn synchronize_irq(arg0: u32);
    fn snd_timer_notify(arg0: *mut snd_timer, arg1: i32, arg2: *mut timespec64);
    fn snd_interval_mul(
        arg0: *const snd_interval,
        arg1: *const snd_interval,
        arg2: *mut snd_interval,
    );
    fn snd_interval_div(
        arg0: *const snd_interval,
        arg1: *const snd_interval,
        arg2: *mut snd_interval,
    );
    fn snd_interval_muldivk(
        arg0: *const snd_interval,
        arg1: *const snd_interval,
        arg2: u32,
        arg3: *mut snd_interval,
    );
    fn snd_interval_mulkdiv(
        arg0: *const snd_interval,
        arg1: u32,
        arg2: *const snd_interval,
        arg3: *mut snd_interval,
    );
    fn snd_pcm_hw_constraint_mask(
        arg0: *mut snd_pcm_runtime,
        arg1: i32,
        arg2: u32,
    ) -> i32;
    fn pcm_lib_apply_appl_ptr(arg0: *mut snd_pcm_substream, arg1: u64) -> i32;
    fn snd_pcm_update_state(
        arg0: *mut snd_pcm_substream,
        arg1: *mut snd_pcm_runtime,
    ) -> i32;
    fn snd_pcm_update_hw_ptr(arg0: *mut snd_pcm_substream) -> i32;
    fn snd_pcm_playback_silence(arg0: *mut snd_pcm_substream, arg1: u64);
    fn snd_pcm_timer_resolution_change(arg0: *mut snd_pcm_substream);
    fn __snd_pcm_xrun(arg0: *mut snd_pcm_substream);
    fn __compiletime_assert_554();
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
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_a39e427d3b6c2df4(arg0: i32) -> bool;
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

impl list_head {
    const ZERO: Self = Self {
        next: core::ptr::null_mut(),
        prev: core::ptr::null_mut(),
    };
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

fn kasan_check_read(p: *const (), size: u32) -> bool {
    true
}

fn kasan_check_write(p: *const (), size: u32) -> bool {
    true
}

fn kcsan_check_access(ptr: *const (), size: u64, r#type: i32) {}

fn __kcsan_enable_current() {}

fn __kcsan_disable_current() {}

// kcsan_check_read - check regular read access for races
//
// @ptr: address of access
// @size: size of access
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
#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __kernel_timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

impl __kernel_timespec {
    const ZERO: Self = Self {
        tv_sec: 0i64,
        tv_nsec: 0i64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
}

impl timespec64 {
    const ZERO: Self = Self {
        tv_sec: 0i64,
        tv_nsec: 0i64,
    };
}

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

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely!(overflow) != 0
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

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct leaf_0x0_0 {
    __slate_bits_0: __slate_bits::__SlateBits103U0,
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct leaf_0x1_0 {
    __slate_bits_0: __slate_bits::__SlateBits104U0,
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

fn kmsan_unpoison_memory(address: *const (), size: u64) {}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

#[inline(always)]
fn __phys_addr_nodebug(mut x: u64) -> u64 {
    let y: u64 = x.wrapping_sub(__START_KERNEL_map!());
    // use the carry flag to determine if x was < __START_KERNEL_map
    x = y
        .wrapping_add(
            if x > y {
                unsafe { phys_base }
            } else {
                __START_KERNEL_map!().wrapping_sub(unsafe { page_offset_base })
            },
        );
    x
}

#[repr(C)]
#[derive(Clone, Copy)]
struct range {
    start: u64,
    end: u64,
}

#[inline(always)]
fn const_test_bit(nr: u64, addr: *const u64) -> bool {
    let p: *const u64 = (addr as *const u64).wrapping_offset(BIT_WORD!(nr) as isize);
    let mask: u64 = BIT_MASK!(nr);
    let val: u64 = unsafe { *p };
    val & mask != 0
}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
}

// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
#[inline(always)]
fn __fls(mut word: u64) -> u64 {
    if unsafe { __slate_intrinsic_f217c4720f04f6db(word) } {
        return BITS_PER_LONG.wrapping_sub(1).wrapping_sub(word.leading_zeros() as i32)
            as u64;
    }
    unsafe {
        core::arch::asm!(
            "bsr {1:r},{0:r}",
            lateout(reg) word,
            in(reg) word,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    word
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_mod {}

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
                    "3: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 3b - ., 3; .popsection\n# {0}",
                    const 3i32,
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
                    "4: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 4b - ., 4; .popsection\n# {0}",
                    const 4i32,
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
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

#[inline(always)]
fn is_power_of_2(n: u64) -> bool {
    n.wrapping_sub(1) < n ^ n.wrapping_sub(1)
}

// ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
// @n: parameter
//
// constant-capable log of base 2 calculation
// - this can be used to initialise global variables from constant data, hence
// the massive ternary operator construction
//
// selects the appropriately-sized optimised version depending on sizeof(n)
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
union __SlateRecord_processor_h_111 {
    hw_cpu_type: u32,
    __slate_anon_1: __SlateRecord_processor_h_113,
    __slate_anon_2: __SlateRecord_processor_h_119,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_113 {
    __slate_bits_0: __slate_bits::__SlateBits151U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_processor_h_119 {
    __slate_bits_0: __slate_bits::__SlateBits152U0,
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
struct __SlateRecord_pgtable_types_h_295 {
    pgd: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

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
    __slate_bits_0: __slate_bits::__SlateBits130U0,
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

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
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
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
fn arch_static_branch__const1(key: *mut static_key, branch: bool) -> bool {
    let mut __slate_asm_target: bool = false;
    unsafe {
        core::arch::asm!(
            "1: jmp {2} # objtool NOPs this \n\t.pushsection __jump_table,  \"aw\" \n\t .balign 8 \n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n.long 1b - . \n\t.long {2} - . \n\t .quad  {0}+8 + {1} + 2 - . \n\t.popsection \n\t",
            sym __tracepoint_sched_set_state_tp,
            const 0u8,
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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits137U0,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__2!((*v).counter, i);
    }
}

#[inline(always)]
fn arch_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    unsafe {
        core::arch::asm!(
            "lock incl ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[inline(always)]
fn arch_atomic_dec(v: *mut __SlateRecord_types_h_188) {
    unsafe {
        core::arch::asm!(
            "lock decl ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

#[inline(always)]
fn arch_atomic_fetch_add(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    let mut __v0: i32;
    let mut __ret: i32 = i;
    match (const { core::mem::size_of::<i32>() }) as u64 {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddb {0:l}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddw {0:x}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddl {0:e}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock xaddq {0:r}, ({1:r})",
                    inlateout(reg) __ret => __ret,
                    in(reg) core::ptr::addr_of_mut!((*v).counter),
                    options(nostack, att_syntax),
                );
            }
        }
        _ => {
            unsafe { __xadd_wrong_size() };
        }
    }
    __v0 = __ret;
    __v0
}

#[inline(always)]
fn arch_atomic_try_cmpxchg(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    let mut __v0: i64;
    let mut success: bool = false;
    let _old: *mut i32 = old as *mut i32;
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
struct futex_private_hash {}

#[inline(always)]
fn arch_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    unsafe { __READ_ONCE__2!((*v).counter) }
}

#[inline(always)]
fn raw_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    arch_atomic_read(v)
}

#[inline(always)]
fn raw_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    arch_atomic_set(v, i);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

#[inline(always)]
fn raw_atomic_fetch_add_relaxed(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_add(i, v)
}

#[inline(always)]
fn raw_atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_sub!(i, v)
}

#[inline(always)]
fn raw_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_inc(v);
}

#[inline(always)]
fn raw_atomic_dec(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_dec(v);
}

#[inline(always)]
fn raw_atomic_try_cmpxchg(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    arch_atomic_try_cmpxchg(v, old, new)
}

#[inline(always)]
fn raw_atomic_inc_unless_negative(v: *mut __SlateRecord_types_h_188) -> bool {
    let mut c: i32 = raw_atomic_read(v as *const __SlateRecord_types_h_188);
    loop {
        if unlikely!(c < 0) != 0 {
            return false;
        }
        if {
            let __t0 = c.wrapping_add(1);
            raw_atomic_try_cmpxchg(v, &mut c, __t0)
        } {
            break;
        }
    }
    true
}

#[inline(always)]
fn raw_atomic_dec_unless_positive(v: *mut __SlateRecord_types_h_188) -> bool {
    let mut c: i32 = raw_atomic_read(v as *const __SlateRecord_types_h_188);
    loop {
        if unlikely!(c > 0) != 0 {
            return false;
        }
        if {
            let __t0 = c.wrapping_sub(1);
            raw_atomic_try_cmpxchg(v, &mut c, __t0)
        } {
            break;
        }
    }
    true
}

#[inline(always)]
fn raw_atomic64_read(v: *const __SlateRecord_types_h_195) -> i64 {
    arch_atomic64_read(v)
}

#[inline(always)]
fn raw_atomic_long_read(v: *const __SlateRecord_types_h_195) -> i64 {
    raw_atomic64_read(v)
}

#[inline(always)]
fn atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_read(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[inline(always)]
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

#[inline(always)]
fn atomic_fetch_add_relaxed(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_fetch_add_relaxed(i, v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    kcsan_release!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_fetch_sub_release(i, v)
}

#[inline(always)]
fn atomic_inc(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc(v);
}

#[inline(always)]
fn atomic_dec(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec(v);
}

#[inline(always)]
fn atomic_inc_unless_negative(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc_unless_negative(v)
}

#[inline(always)]
fn atomic_dec_unless_positive(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec_unless_positive(v)
}

#[inline(always)]
fn atomic_long_read(v: *const __SlateRecord_types_h_195) -> i64 {
    instrument_atomic_read(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_195>() as u64,
    );
    raw_atomic_long_read(v)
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

fn memdup_array_user(src: *const (), n: u64, size: u64) -> *mut () {
    let mut nbytes: u64 = 0;
    if check_mul_overflow!(n, size, core::ptr::addr_of_mut!(nbytes)) {
        return ERR_PTR(EOVERFLOW.wrapping_neg() as i64);
    }
    unsafe { memdup_user(src, nbytes) }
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

fn might_fault() {}

fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_14() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_15() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).prev, list);
    }
}

fn __list_add_valid(
    new: *mut list_head,
    prev: *mut list_head,
    next: *mut list_head,
) -> bool {
    true
}

fn __list_del_entry_valid(entry: *mut list_head) -> bool {
    true
}

#[inline(always)]
fn __list_add(new: *mut list_head, prev: *mut list_head, next: *mut list_head) {
    if !__list_add_valid(new, prev, next) {
        return;
    }
    unsafe {
        (*next).prev = new;
        (*new).next = next;
        (*new).prev = prev;
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_16() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, new);
    }
}

#[inline(always)]
fn list_add(new: *mut list_head, head: *mut list_head) {
    __list_add(new, head, unsafe { (*head).next });
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_19() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, next);
    }
}

fn __list_del_entry(entry: *mut list_head) {
    if !__list_del_entry_valid(entry) {
        return;
    }
    unsafe { __list_del((*entry).prev, (*entry).next) };
}

fn list_move(list: *mut list_head, head: *mut list_head) {
    __list_del_entry(list);
    list_add(list, head);
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_20() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*head).next) as *const *mut list_head,
        )
    };
    (__v0 == (head as *mut list_head)) as i32
}

fn list_is_singular(head: *const list_head) -> i32 {
    (list_empty(head) == 0 && unsafe { (*head).next == (*head).prev }) as i32
}

// list_for_each	-	iterate over a list
// @pos:	the &struct list_head to use as a loop cursor.
// @head:	the head for your list.
// list_for_each_entry	-	iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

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
struct rseq {}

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
    __slate_bits_0: __slate_bits::__SlateBits102U0,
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
    __slate_bits_0: __slate_bits::__SlateBits138U0,
    pkru: u32,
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
struct codetag {
    flags: u32,
    lineno: u32,
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
}

// We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
#[inline(always)]
fn __preempt_count_add(val: i32) {
    let pao_ID__: i32 = if (unsafe { __slate_intrinsic_a39e427d3b6c2df4(val) })
        && (val == 1 || val == -1i32) {
        val
    } else {
        0
    };
    if false {
        let mut pao_tmp__: u64 = 0;
        pao_tmp__ = val as u64;
        pao_tmp__;
    }
    if pao_ID__ == 1 {
        unsafe {
            core::arch::asm!(
                "incq %gs:{0}(%rip)",
                sym __preempt_count,
                options(nostack, att_syntax),
            );
        }
    } else {
        if pao_ID__ == -1 {
            unsafe {
                core::arch::asm!(
                    "decq %gs:{0}(%rip)",
                    sym __preempt_count,
                    options(nostack, att_syntax),
                );
            }
        } else {
            let pto_val__: u64 = val as u64;
            if false {
                let mut pto_tmp__: u64 = 0;
                pto_tmp__ = val as u64;
                pto_tmp__;
            }
            unsafe {
                core::arch::asm!(
                    "addq {1:r}, %gs:{0}(%rip)",
                    sym __preempt_count,
                    in(reg) pto_val__,
                    options(nostack, att_syntax),
                );
            }
        }
    }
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
fn test_ti_thread_flag(ti: *mut thread_info, flag: i32) -> i32 {
    unsafe { test_bit!(flag, core::ptr::addr_of_mut!((*ti).flags)) }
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct optimistic_spin_queue {
    tail: __SlateRecord_types_h_188,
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
struct spinlock {
    __slate_anon_0: __SlateRecord_spinlock_types_h_18,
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
struct plist_head {
    node_list: list_head,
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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rb_node {
    __rb_parent_color: u64,
    rb_right: *mut rb_node,
    rb_left: *mut rb_node,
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct timer_list {
    entry: hlist_node,
    expires: u64,
    function: Option<unsafe extern "C" fn(*mut timer_list)>,
    flags: u32,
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
struct seccomp {
    mode: i32,
    filter_count: __SlateRecord_types_h_188,
    filter: *mut seccomp_filter,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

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
struct user_namespace {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
}

#[inline(always)]
fn __local_bh_disable_ip(ip: u64, cnt: u32) {
    preempt_count_add!(cnt);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

fn local_bh_disable() {
    let mut __v0: u64;
    let mut __here: u64 = 0;
    unsafe {
        core::arch::asm!(
            "lea 0(%rip), {0:r}",
            lateout(reg) __here,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __here;
    __local_bh_disable_ip(__v0, SOFTIRQ_DISABLE_OFFSET!() as u32);
}

fn local_bh_enable() {
    let mut __v0: u64;
    let mut __here: u64 = 0;
    unsafe {
        core::arch::asm!(
            "lea 0(%rip), {0:r}",
            lateout(reg) __here,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __here;
    unsafe { __local_bh_enable_ip(__v0, SOFTIRQ_DISABLE_OFFSET!() as u32) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tracepoint_func {
    func: *mut (),
    data: *mut (),
    prio: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tracepoint_ext {
    regfunc: Option<unsafe extern "C" fn() -> i32>,
    unregfunc: Option<unsafe extern "C" fn()>,
    __slate_bits_0: __slate_bits::__SlateBits243U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tracepoint {
    name: *const u8,
    key: static_key_false,
    static_call_key: *mut static_call_key,
    static_call_tramp: *mut (),
    iterator: *mut (),
    probestub: *mut (),
    funcs: *mut tracepoint_func,
    ext: *mut tracepoint_ext,
}

// If a tracepoint needs to be called from a header file, it is not
// recommended to call it directly, as tracepoints in header files
// may cause side-effects and bloat the kernel. Instead, use
// tracepoint_enabled() to test if the tracepoint is enabled, then if
// it is, call a wrapper function defined in a C file that will then
// call the tracepoint.
//
// For "trace_foo_bar()", you would need to create a wrapper function
// in a C file to call trace_foo_bar():
//   void do_trace_foo_bar(args) { trace_foo_bar(args); }
// Then in the header file, declare the tracepoint:
//   DECLARE_TRACEPOINT(foo_bar);
// And call your wrapper:
//   static inline void some_inlined_function() {
//            [..]
//            if (tracepoint_enabled(foo_bar))
//                    do_trace_foo_bar(args);
//            [..]
//   }
//
// Note: tracepoint_enabled(foo_bar) is equivalent to trace_foo_bar_enabled()
//   but is safe to have in headers, where trace_foo_bar_enabled() is not.
#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

#[inline(always)]
fn spinlock_check(lock: *mut spinlock) -> *mut raw_spinlock {
    unsafe { core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock) }
}

#[inline(always)]
fn spin_lock(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_trylock(lock: *mut spinlock) -> i32 {
    unsafe { raw_spin_trylock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock)) }
}

#[inline(always)]
fn spin_lock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
    }
}

#[inline(always)]
fn spin_unlock_irqrestore(lock: *mut spinlock, flags: u64) {
    unsafe {
        raw_spin_unlock_irqrestore!(
            core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock),
            flags
        );
    }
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
struct uprobe_xol_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_tlbflush_unmap_batch {
    cpumask: cpumask,
    unmapped_pages: bool,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimer_base {
    nextevt: u64,
    tqhead: timerqueue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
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
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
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
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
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
struct folio_queue {}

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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
    __slate_bits_0: __slate_bits::__SlateBits306U0,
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
struct kmem_cache {}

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
    __slate_bits_0: __slate_bits::__SlateBits74U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits74U1,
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
    __slate_bits_2: __slate_bits::__SlateBits74U2,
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
fn test_tsk_thread_flag(tsk: *mut task_struct, flag: i32) -> i32 {
    test_ti_thread_flag(task_thread_info!(tsk), flag)
}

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
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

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
struct key_type {}

fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

static class_mutex_is_conditional: bool = false;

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
struct __SlateRecord_mutex_h_253 {
    lock: *mut mutex,
}

#[inline(always)]
fn class_mutex_destructor(_T: *mut __SlateRecord_mutex_h_253) {
    unsafe { mutex_unlock((*_T).lock) };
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

#[inline(always)]
fn class_mutex_lock_ptr(_T: &__SlateRecord_mutex_h_253) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut mutex) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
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

#[inline(always)]
fn class_mutex_constructor(l: *mut mutex) -> __SlateRecord_mutex_h_253 {
    let mut _t: __SlateRecord_mutex_h_253 = __SlateRecord_mutex_h_253 {
        lock: l,
    };
    let _T: *mut __SlateRecord_mutex_h_253 = core::ptr::addr_of_mut!(_t);
    unsafe { mutex_lock((*_T).lock) };
    return _t;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
}

#[inline(always)]
fn __class_mutex_cleanup_ctx(_T: *mut *mut __SlateRecord_mutex_h_253) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
}

fn refcount_set(r: *mut refcount_struct, n: i32) {
    atomic_set(unsafe { core::ptr::addr_of_mut!((*r).refs) }, n);
}

fn __refcount_add(i: i32, r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    let old: i32 = atomic_fetch_add_relaxed(
        i,
        unsafe { core::ptr::addr_of_mut!((*r).refs) },
    );
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if unlikely!(!(old != 0)) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_UAF) };
    } else {
        if unlikely!(old < 0 || old.wrapping_add(i) < 0) != 0 {
            unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_OVF) };
        }
    }
}

fn __refcount_inc(r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    __refcount_add(1i32, r, oldp.as_deref_mut());
}

fn refcount_inc(r: *mut refcount_struct) {
    __refcount_inc(r, None);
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

fn __refcount_sub_and_test(
    i: i32,
    r: *mut refcount_struct,
    oldp: Option<&mut i32>,
) -> bool {
    let mut oldp = oldp;
    let old: i32 = atomic_fetch_sub_release(
        i,
        unsafe { core::ptr::addr_of_mut!((*r).refs) },
    );
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if old > 0 && old == i {
        kcsan_rmb!();
        kcsan_rmb!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        return true;
    }
    if unlikely!(old <= 0 || old.wrapping_sub(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_SUB_UAF) };
    }
    false
}

fn __refcount_dec_and_test(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_sub_and_test(1i32, r, oldp.as_deref_mut())
}

fn refcount_dec_and_test(r: *mut refcount_struct) -> bool {
    __refcount_dec_and_test(r, None)
}

fn __refcount_dec(r: *mut refcount_struct, oldp: Option<&mut i32>) {
    let mut oldp = oldp;
    let old: i32 = atomic_fetch_sub_release(
        1i32,
        unsafe { core::ptr::addr_of_mut!((*r).refs) },
    );
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if unlikely!(old <= 1) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_DEC_LEAK) };
    }
}

fn refcount_dec(r: *mut refcount_struct) {
    __refcount_dec(r, None);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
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
struct rw_semaphore {
    count: __SlateRecord_types_h_195,
    owner: __SlateRecord_types_h_195,
    osq: optimistic_spin_queue,
    wait_lock: raw_spinlock,
    first_waiter: *mut rwsem_waiter,
}

fn rwsem_assert_held_write_nolockdep(sem: *const rw_semaphore) {
    let __ret_warn_on: i32 = ((atomic_long_read(
        unsafe { core::ptr::addr_of!((*sem).count) },
    ) as u64) & RWSEM_WRITER_LOCKED == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "128: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 128b - ., 3; .popsection\n# {0}",
                const 128i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_rwsem_assert_held_write_nolockdep_0,
                sym __slate_asm_string_rwsem_assert_held_write_nolockdep_1,
                const 87i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "129: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 129b - ., 4; .popsection\n# {0}",
                const 129i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

fn rwsem_assert_held_write(sem: *const rw_semaphore) {
    if IS_ENABLED!() != 0 {
        lockdep_assert_held_write!(sem);
    } else {
        rwsem_assert_held_write_nolockdep(sem);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rwsem_h_259 {
    lock: *mut rw_semaphore,
}

#[inline(always)]
fn class_rwsem_read_destructor(_T: *mut __SlateRecord_rwsem_h_259) {
    unsafe { up_read((*_T).lock) };
}

#[inline(always)]
fn class_rwsem_read_constructor(l: *mut rw_semaphore) -> __SlateRecord_rwsem_h_259 {
    let mut _t: __SlateRecord_rwsem_h_259 = __SlateRecord_rwsem_h_259 {
        lock: l,
    };
    let _T: *mut __SlateRecord_rwsem_h_259 = core::ptr::addr_of_mut!(_t);
    unsafe { down_read((*_T).lock) };
    return _t;
}

#[inline(always)]
fn __class_rwsem_read_cleanup_ctx(_T: *mut *mut __SlateRecord_rwsem_h_259) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_rwsem_h_270 {
    lock: *mut rw_semaphore,
}

#[inline(always)]
fn class_rwsem_write_destructor(_T: *mut __SlateRecord_rwsem_h_270) {
    unsafe { up_write((*_T).lock) };
}

#[inline(always)]
fn class_rwsem_write_constructor(l: *mut rw_semaphore) -> __SlateRecord_rwsem_h_270 {
    let mut _t: __SlateRecord_rwsem_h_270 = __SlateRecord_rwsem_h_270 {
        lock: l,
    };
    let _T: *mut __SlateRecord_rwsem_h_270 = core::ptr::addr_of_mut!(_t);
    unsafe { down_write((*_T).lock) };
    return _t;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[inline(always)]
fn __class_rwsem_write_cleanup_ctx(_T: *mut *mut __SlateRecord_rwsem_h_270) {}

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

// wait_queue_entry::flags
#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_entry {
    flags: u32,
    private: *mut (),
    func: Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>,
    entry: list_head,
}

impl wait_queue_entry {
    const ZERO: Self = Self {
        flags: 0u32,
        private: core::ptr::null_mut(),
        func: None,
        entry: list_head::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

fn init_waitqueue_entry(wq_entry: *mut wait_queue_entry, p: *mut task_struct) {
    unsafe {
        (*wq_entry).flags = 0;
        (*wq_entry).private = p as *mut ();
        (*wq_entry).func = core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut wait_queue_entry, u32, i32, *mut ()) -> i32>>(
            default_wake_function as *const (),
        );
    }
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

fn _msecs_to_jiffies(m: u32) -> u64 {
    ((m as i64).wrapping_add(MSEC_PER_SEC / (HZ as i64)).wrapping_sub(1)
        / (MSEC_PER_SEC / (HZ as i64))) as u64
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

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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
struct blocking_notifier_head {
    rwsem: rw_semaphore,
    head: *mut notifier_block,
}

// Suits me
// Don't call further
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
struct arch_uprobe {
    __slate_anon_0: __SlateRecord_uprobes_h_31,
    ops: *const uprobe_xol_ops,
    __slate_anon_2: __SlateRecord_uprobes_h_38,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
struct io_uring_cmd {}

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
struct folio {
    __slate_anon_0: __SlateRecord_mm_types_h_406,
    __slate_anon_1: __SlateRecord_mm_types_h_451,
    __slate_anon_2: __SlateRecord_mm_types_h_483,
    __slate_anon_3: __SlateRecord_mm_types_h_497,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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
    __slate_bits_0: __slate_bits::__SlateBits447U0,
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

#[inline(always)]
fn vma_flags_clear_all(flags: *mut __SlateRecord_mm_types_h_869) {
    bitmap_zero(unsafe { (*flags).__vma_flags.as_mut_ptr() }, NUM_VMA_FLAG_BITS as u32);
}

#[inline(always)]
fn vma_flags_overwrite_word(flags: *mut __SlateRecord_mm_types_h_869, value: u64) {
    let bitmap: *mut u64 = unsafe { (*flags).__vma_flags.as_mut_ptr() };
    unsafe {
        *bitmap.wrapping_offset(0 as isize) = value;
    }
}

#[inline(always)]
fn vma_flags_set_word(flags: *mut __SlateRecord_mm_types_h_869, value: u64) {
    let bitmap: *mut u64 = unsafe { (*flags).__vma_flags.as_mut_ptr() };
    unsafe {
        *bitmap |= value;
    }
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
fn check_object_size(ptr: *const (), n: u64, to_user: bool) {}

fn copy_overflow(size: i32, count: u64) {
    if IS_ENABLED__2!() != 0 {
        unsafe { __copy_overflow(size, count) };
    }
}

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
                "180: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 180b - ., 3; .popsection\n# {0}",
                const 180i32,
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
                "181: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 181b - ., 4; .popsection\n# {0}",
                const 181i32,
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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

fn iter_iov(iter: *const iov_iter) -> *const iovec {
    if (unsafe { (*iter).iter_type as i32 }) == (ITER_UBUF as i32) {
        return unsafe { core::ptr::addr_of!((*iter).__slate_anon_4.__ubuf_iovec) };
    }
    unsafe { (*iter).__slate_anon_4.__slate_anon_1.__slate_anon_0.__iov }
}

fn iov_iter_type(i: *const iov_iter) -> u32 {
    unsafe { (*i).iter_type as u32 }
}

fn iter_is_ubuf(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_UBUF
}

#[repr(C)]
#[derive(Clone, Copy)]
struct module_param_attrs {}

fn iter_is_iovec(i: *const iov_iter) -> bool {
    iov_iter_type(i) == ITER_IOVEC
}

fn user_backed_iter(i: *const iov_iter) -> bool {
    iter_is_ubuf(i) || iter_is_iovec(i)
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

#[inline(always)]
fn compound_info_has_mask() -> bool {
    // Limit mask usage to HugeTLB vmemmap optimization (HVO) where it
    // makes a difference.
    //
    // The approach with mask would work in the wider set of conditions,
    // but it requires validating that struct pages are naturally aligned
    // for all orders up to the MAX_FOLIO_ORDER, which can be tricky.
    if IS_ENABLED__2!() == 0 {
        return false;
    }
    is_power_of_2(core::mem::size_of::<page>() as u64)
}

#[inline(always)]
fn _compound_head(page: *const page) -> u64 {
    let mut __v0: u64;
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_191() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*page).__slate_anon_1.__slate_anon_2.compound_info)
                as *const u64,
        )
    };
    let info: u64 = __v0;
    let mut mask: u64 = 0;
    if !compound_info_has_mask() {
        // Bit 0 encodes PageTail()
        if info & 1 != 0 {
            return info.wrapping_sub(1);
        }
        return page as u64;
    }
    // If compound_info_has_mask() is true the rest of the info encodes
    // the mask that converts the address of the tail page to the head page.
    //
    // No need to clear bit 0 in the mask as 'page' always has it clear.
    //
    // Let's do it in a branchless manner.
    // Non-tail: -1UL, Tail: 0
    mask = (info & 1).wrapping_sub(1);
    // Non-tail: -1UL, Tail: info
    mask |= info;
    (page as u64) & mask
}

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
#[inline(always)]
fn folio_test_slab(folio: *const folio) -> bool {
    data_race!(
        (unsafe { (*folio).__slate_anon_0.page.__slate_anon_2.page_type }) >> 24i32
    ) == PGTY_slab
}

#[inline(always)]
fn folio_test_large_kmalloc(folio: *const folio) -> bool {
    data_race!(
        (unsafe { (*folio).__slate_anon_0.page.__slate_anon_2.page_type }) >> 24i32
    ) == PGTY_large_kmalloc
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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
fn mmap_assert_write_locked(mm: *const mm_struct) {
    rwsem_assert_held_write(
        unsafe { core::ptr::addr_of!((*mm).__slate_anon_0.mmap_lock) },
    );
}

// VMA locks do not behave like most ordinary locks found in the kernel, so we
// cannot quite have full lockdep tracking in the way we would ideally prefer.
//
// Read locks act as shared locks which exclude an exclusive lock being
// taken. We therefore mark these accordingly on read lock acquire/release.
//
// Write locks are acquired exclusively per-VMA, but released in a shared
// fashion, that is upon vma_end_write_all(), we update the mmap's seqcount such
// that write lock is released.
//
// We therefore cannot track write locks per-VMA, nor do we try. Mitigating this
// is the fact that, of course, we do lockdep-track the mmap lock rwsem which
// must be held when taking a VMA write lock.
//
// We do, however, want to indicate that during either acquisition of a VMA
// write lock or detachment of a VMA that we require the lock held be exclusive,
// so we utilise lockdep to do so.
fn __vma_raw_mm_seqnum(vma: *mut vm_area_struct) -> u32 {
    let mm: *const mm_struct = unsafe { (*vma).vm_mm as *const mm_struct };
    // We must hold an exclusive write lock for this access to be valid.
    mmap_assert_write_locked(unsafe { (*vma).vm_mm as *const mm_struct });
    unsafe { (*mm).__slate_anon_0.mm_lock_seq.sequence }
}

fn __is_vma_write_locked(vma: *mut vm_area_struct) -> bool {
    // current task is holding mmap_write_lock, both vma->vm_lock_seq and
    // mm->mm_lock_seq can't be concurrently modified.
    (unsafe { (*vma).vm_lock_seq }) == __vma_raw_mm_seqnum(vma)
}

fn vma_start_write(vma: *mut vm_area_struct) {
    if __is_vma_write_locked(vma) {
        return;
    }
    unsafe { __vma_start_write(vma, TASK_UNINTERRUPTIBLE) };
}

#[inline(always)]
fn clac() {
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 9*32+20)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tclac\n775:\n.popsection\n",
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
}

#[inline(always)]
fn stac() {
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 9*32+20)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tstac\n775:\n.popsection\n",
            options(nostack, att_syntax),
        );
    }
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
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

fn __access_ok(ptr: *const (), size: u64) -> bool {
    if (unsafe { __slate_intrinsic_1cfe0293d0a2af8d(size <= PAGE_SIZE!()) })
        && size <= PAGE_SIZE!() {
        let mut __v0: u64;
        let mut __ret: u64 = 0;
        unsafe {
            core::arch::asm!(
                "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr_USER_PTR_MAX,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                lateout(reg) __ret,
                const 81985529216486895u64,
                const 8u64,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v0 = __ret;
        return (((ptr as u64) <= __v0) as i64) != 0;
    } else {
        let sum: u64 = size.wrapping_add(ptr as u64);
        let mut __v1: u64;
        let mut __ret: u64 = 0;
        unsafe {
            core::arch::asm!(
                "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr_USER_PTR_MAX,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                lateout(reg) __ret,
                const 81985529216486895u64,
                const 8u64,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v1 = __ret;
        return ((sum <= __v1) as i64) != 0 && sum >= (ptr as u64);
    }
}

#[inline(always)]
fn __clear_user(mut addr: *mut (), mut size: u64) -> u64 {
    might_fault();
    stac();
    // No memory constraint because it doesn't change any memory gcc
    // knows about.
    unsafe {
        core::arch::asm!(
            "1:\n\t# ALT: oldinstr\n771:\n\trep stosb\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte (((1 << 0) << 16) | ((12*32+11)))\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tcall rep_stos_alternative\n775:\n.popsection\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 3 \n .popsection\n",
            inlateout("cx") size => size,
            inlateout("di") addr => addr,
            in("ax") 0i32,
            options(att_syntax),
        );
    }
    clac();
    size
}

#[inline(always)]
fn clear_user(to: *mut (), n: u64) -> u64 {
    if __access_ok(to as *const (), n) {
        return __clear_user(to, n);
    }
    n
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

// This is the smallest unsigned integer type that can fit a value
// (up to 'long long')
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
// eval x once
// eval ptr once
#[repr(C)]
#[derive(Clone, Copy)]
struct __large_struct {
    buf: [u64; 100],
}

// Tell gcc we read from memory instead of writing: this is because
// we do not write to any memory gcc knows about, so there are no
// aliasing issues.
#[inline(always)]
fn user_access_begin(ptr: *const (), len: u64) -> bool {
    if unlikely!(!(access_ok__2!(ptr, len) != 0)) != 0 {
        return false;
    }
    stac();
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\t\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte (20*32+ 2)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tlfence\n775:\n.popsection\n",
            options(nostack, att_syntax),
        );
    }
    true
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

// Wrap the architecture implementation so that @label can be outside of a
// cleanup() scope. A regular C goto works correctly, but ASM goto does
// not. Clang rejects such an attempt, but GCC silently emits buggy code.
//
// Some architectures use internal local labels already, but this extra
// indirection here is harmless because the compiler optimizes it out
// completely in any case. This construct just ensures that the ASM GOTO
// target is always in the local scope. The C goto 'label' works correctly
// when leaving a cleanup() scope.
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
union __SlateRecord_pm_qos_h_109 {
    pnode: plist_node,
    flr: pm_qos_flags_request,
    freq: freq_qos_request,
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
union __SlateRecord_vmalloc_h_53 {
    next: *mut vm_struct,
    llnode: llist_node,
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
struct proc_dir_entry {}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_shutdown_f_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_fasync {}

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
struct task_cputime_atomic {
    utime: __SlateRecord_types_h_195,
    stime: __SlateRecord_types_h_195,
    sum_exec_runtime: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_597 {
    status: snd_pcm_mmap_status,
    reserved: [u8; 64],
}

impl __SlateRecord_asound_h_597 {
    const ZERO: Self = Self {
        reserved: [0u8; 64],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_601 {
    control: snd_pcm_mmap_control,
    reserved: [u8; 64],
}

impl __SlateRecord_asound_h_601 {
    const ZERO: Self = Self {
        reserved: [0u8; 64],
    };
}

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
    __slate_bits_0: __slate_bits::__SlateBits309U0,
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
union __SlateRecord_asound_h_1164 {
    integer: __SlateRecord_asound_h_1165,
    integer64: __SlateRecord_asound_h_1170,
    enumerated: __SlateRecord_asound_h_1175,
    reserved: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_asound_h_1165 {
    min: i64,
    max: i64,
    step: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_asound_h_1170 {
    min: i64,
    max: i64,
    step: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_asound_h_1175 {
    items: u32,
    item: u32,
    name: [u8; 64],
    names_ptr: u64,
    names_length: u32,
}

// group exit in progress
fn task_sigpending(p: *mut task_struct) -> i32 {
    unlikely__2!(test_tsk_thread_flag(p, TIF_SIGPENDING)) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_1190 {
    integer: __SlateRecord_asound_h_1191,
    integer64: __SlateRecord_asound_h_1195,
    enumerated: __SlateRecord_asound_h_1199,
    bytes: __SlateRecord_asound_h_1203,
    iec958: snd_aes_iec958,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_1191 {
    value: [i64; 128],
    value_ptr: *mut i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_1195 {
    value: [i64; 64],
    value_ptr: *mut i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_1199 {
    item: [u32; 128],
    item_ptr: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_asound_h_1203 {
    data: [u8; 512],
    data_ptr: *mut u8,
}

fn signal_pending(p: *mut task_struct) -> i32 {
    // TIF_NOTIFY_SIGNAL isn't really a signal, but it requires the same
    // behavior in terms of ensuring that we break out of wait loops
    // so that notify signal callbacks can be processed.
    if unlikely__2!(test_tsk_thread_flag(p, TIF_NOTIFY_SIGNAL)) != 0 {
        return 1;
    }
    task_sigpending(p)
}

fn task_rlimit(task: *const task_struct, limit: u32) -> u64 {
    let mut __v0: u64;
    if !(__native_word__2!()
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
union __SlateRecord_control_h_78 {
    c: Option<unsafe extern "C" fn(*mut snd_kcontrol, i32, u32, *mut u32) -> i32>,
    p: *const u32,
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
union __SlateRecord_info_h_65 {
    text: snd_info_entry_text,
    ops: *const snd_info_entry_ops,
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
struct __SlateRecord_pcm_native_c_231 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_native_c_231_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_native_c_232 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_native_c_232_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_native_c_237 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_native_c_237_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct path {
    mnt: *mut vfsmount,
    dentry: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_native_c_2511 {}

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
union __SlateRecord_pcm_native_c_3222 {
    status: snd_pcm_mmap_status32,
    reserved: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_pcm_native_c_3226 {
    control: snd_pcm_mmap_control32,
    reserved: [u8; 64],
}

fn mnt_idmap(mnt: &vfsmount) -> *mut mnt_idmap {
    // Pairs with smp_store_release() in do_idmap_mount().
    let mut __v0: *mut mnt_idmap;
    if !(__native_word__3!()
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
    __slate_bits_0: __slate_bits::__SlateBits604U0,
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
struct __SlateRecord_slab_h_532 {}

// no-op
#[inline(always)]
fn __free_kfree(p: *mut ()) {
    let _T: *mut () = unsafe { *(p as *mut *mut ()) };
    if !IS_ERR_OR_NULL(_T as *const ()) {
        unsafe { kfree(_T as *const ()) };
    }
}

const _PAGE_CACHE_MODE_UC_MINUS: u32 = 2;

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const REFCOUNT_ADD_OVF: u32 = 1;

const REFCOUNT_ADD_UAF: u32 = 2;

const REFCOUNT_SUB_UAF: u32 = 3;

const REFCOUNT_DEC_LEAK: u32 = 4;

const VM_FAULT_SIGBUS: u32 = 2;

const ITER_UBUF: u32 = 0;

const ITER_IOVEC: u32 = 1;

const PGTY_slab: u32 = 245;

const PGTY_large_kmalloc: u32 = 248;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const VMA_READ_BIT: u32 = 0;

const VMA_WRITE_BIT: u32 = 1;

const VMA_MAYWRITE_BIT: u32 = 5;

const VMA_DONTEXPAND_BIT: u32 = 18;

const VMA_DONTDUMP_BIT: u32 = 26;

const SNDRV_PCM_STREAM_PLAYBACK: u32 = 0;

const SNDRV_PCM_STREAM_CAPTURE: u32 = 1;

const SNDRV_PCM_TSTAMP_NONE: u32 = 0;

const SNDRV_PCM_TSTAMP_ENABLE: u32 = 1;

const SNDRV_PCM_TSTAMP_LAST: u32 = 1;

const SNDRV_PCM_AUDIO_TSTAMP_TYPE_COMPAT: u32 = 0;

const SNDRV_PCM_AUDIO_TSTAMP_TYPE_DEFAULT: u32 = 1;

const SNDRV_PCM_AUDIO_TSTAMP_TYPE_LINK: u32 = 2;

const SNDRV_PCM_TSTAMP_TYPE_LAST: u32 = 2;

const SNDRV_TIMER_EVENT_MSTART: u32 = 12;

const SNDRV_TIMER_EVENT_MSTOP: u32 = 13;

const SNDRV_TIMER_EVENT_MCONTINUE: u32 = 14;

const SNDRV_TIMER_EVENT_MPAUSE: u32 = 15;

const SNDRV_TIMER_EVENT_MSUSPEND: u32 = 17;

const SNDRV_TIMER_EVENT_MRESUME: u32 = 18;

const SNDRV_DMA_SYNC_CPU: u32 = 0;

const SNDRV_DMA_SYNC_DEVICE: u32 = 1;

const SNDRV_PCM_IOCTL_HW_REFINE32: u32 = 3260825872;

const SNDRV_PCM_IOCTL_HW_PARAMS32: u32 = 3260825873;

const SNDRV_PCM_IOCTL_SW_PARAMS32: u32 = 3228057875;

const SNDRV_PCM_IOCTL_STATUS_COMPAT32: u32 = 2154578208;

const SNDRV_PCM_IOCTL_STATUS_EXT_COMPAT32: u32 = 3228320036;

const SNDRV_PCM_IOCTL_DELAY32: u32 = 2147762465;

const SNDRV_PCM_IOCTL_CHANNEL_INFO32: u32 = 2148548914;

const SNDRV_PCM_IOCTL_REWIND32: u32 = 1074020678;

const SNDRV_PCM_IOCTL_FORWARD32: u32 = 1074020681;

const SNDRV_PCM_IOCTL_WRITEI_FRAMES32: u32 = 1074544976;

const SNDRV_PCM_IOCTL_READI_FRAMES32: u32 = 2148286801;

const SNDRV_PCM_IOCTL_WRITEN_FRAMES32: u32 = 1074544978;

const SNDRV_PCM_IOCTL_READN_FRAMES32: u32 = 2148286803;

const SNDRV_PCM_IOCTL_STATUS_COMPAT64: u32 = 2155888928;

const SNDRV_PCM_IOCTL_STATUS_EXT_COMPAT64: u32 = 3229630756;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits306U0 {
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
    pub struct __SlateBits74U0 {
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
    pub struct __SlateBits74U1 {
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
    pub struct __SlateBits309U0 {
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
    pub struct __SlateBits74U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits130U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits138U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits604U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits681U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits616U0 {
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
    pub struct __SlateBits137U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits447U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits151U0 {
        #[bits(24)]
        pub intel_native_model_id: u32,
        #[bits(8)]
        pub intel_type: u32,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits152U0 {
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
    pub struct __SlateBits103U0 {
        pub bytes: [u8; 16],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits104U0 {
        pub bytes: [u8; 16],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits102U0 {
        #[bits(1)]
        pub initialized: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits243U0 {
        #[bits(1)]
        pub faultable: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits732U0 {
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
    pub struct __SlateBits729U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits732U1 {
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
    pub struct __SlateBits732U2 {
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
    pub struct __SlateBits732U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits831U0 {
        #[bits(1)]
        pub indirect: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits804U0 {
        #[bits(1)]
        pub openmin: u32,
        #[bits(1)]
        pub openmax: u32,
        #[bits(1)]
        pub integer: u32,
        #[bits(1)]
        pub empty: u32,
        #[bits(4, access = na)]
        pub __slate_pad_4: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits858U0 {
        #[bits(4)]
        pub type_requested: u32,
        #[bits(1)]
        pub report_delay: u32,
        #[bits(3, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits859U0 {
        #[bits(1)]
        pub valid: u32,
        #[bits(4)]
        pub actual_type: u32,
        #[bits(1)]
        pub accuracy_report: u32,
        #[bits(2, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits866U0 {
        #[bits(1)]
        pub no_period_wakeup: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits866U1 {
        #[bits(1)]
        pub buffer_changed: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits857U0 {
        #[bits(1)]
        pub timer_running: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits857U1 {
        #[bits(1)]
        pub hw_opened: u32,
        #[bits(1)]
        pub managed_buffer_alloc: u32,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
}

impl __slate_bits::__SlateBits130U0 {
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

impl __slate_bits::__SlateBits137U0 {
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

impl __slate_bits::__SlateBits103U0 {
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

impl __slate_bits::__SlateBits104U0 {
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
// All kzalloc aliases for kmalloc_(obj|objs|flex).
fn _kmalloc_array_noprof(
    n: u64,
    size: u64,
    flags: u32,
    token: __SlateRecord_slab_h_532,
) -> *mut () {
    let mut bytes: u64 = 0;
    if unlikely!(check_mul_overflow!(n, size, core::ptr::addr_of_mut!(bytes))) != 0 {
        return core::ptr::null_mut::<()>();
    }
    _kmalloc_noprof(bytes, flags, token)
}

// kcalloc - allocate memory for an array. The memory is set to zero.
// @n: number of elements.
// @size: element size.
// @flags: the type of memory to allocate (see kmalloc).
fn _kzalloc_noprof(size: u64, flags: u32, token: __SlateRecord_slab_h_532) -> *mut () {
    _kmalloc_noprof(size, flags | __GFP_ZERO!(), token)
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

// Get bit address from inode->i_state to use with wait_var_event()
// infrastructre.
fn iminor(inode: *const inode) -> u32 {
    unsafe { MINOR!((*inode).i_rdev) }
}

fn imajor(inode: *const inode) -> u32 {
    unsafe { MAJOR!((*inode).i_rdev) }
}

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

fn file_inode(f: *const file) -> *mut inode {
    unsafe { (*f).f_inode }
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

fn compat_ptr(uptr: u32) -> *mut () {
    (uptr as u64) as *mut ()
}

fn __page_ref_mod(page: *mut page, v: i32) {}

fn page_ref_count(page: *const page) -> i32 {
    atomic_read(unsafe { core::ptr::addr_of!((*page)._refcount) })
}

fn folio_ref_count(folio: *const folio) -> i32 {
    page_ref_count(unsafe { core::ptr::addr_of!((*folio).__slate_anon_0.page) })
}

fn page_ref_inc(page: *mut page) {
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*page)._refcount) });
    if page_ref_tracepoint_active!() != 0 {
        __page_ref_mod(page, 1i32);
    }
}

fn folio_ref_inc(folio: *mut folio) {
    page_ref_inc(unsafe { core::ptr::addr_of_mut!((*folio).__slate_anon_0.page) });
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

// Bits set in the VMA until the stack is in its final location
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

impl vm_operations_struct {
    const ZERO: Self = Self {
        open: None,
        close: None,
        mapped: None,
        may_split: None,
        mremap: None,
        mprotect: None,
        fault: None,
        huge_fault: None,
        map_pages: None,
        pagesize: None,
        page_mkwrite: None,
        pfn_mkwrite: None,
        access: None,
        name: None,
        set_policy: None,
        get_policy: None,
    };
}

fn vm_flags_init(vma: *mut vm_area_struct, flags: u64) {
    VM_WARN_ON_ONCE!();
    vma_flags_clear_all(unsafe { core::ptr::addr_of_mut!((*vma).__slate_anon_3.flags) });
    vma_flags_overwrite_word(
        unsafe { core::ptr::addr_of_mut!((*vma).__slate_anon_3.flags) },
        flags,
    );
}

fn vm_flags_set(vma: *mut vm_area_struct, flags: u64) {
    vma_start_write(vma);
    vma_flags_set_word(
        unsafe { core::ptr::addr_of_mut!((*vma).__slate_anon_3.flags) },
        flags,
    );
}

fn __vm_flags_mod(vma: *mut vm_area_struct, set: u64, clear: u64) {
    vm_flags_init(vma, ((unsafe { (*vma).__slate_anon_3.vm_flags }) | set) & !clear);
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stream_lock: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stream_unlock: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stream_lock_irq: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stream_unlock_irq: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__snd_pcm_stream_lock_irqsave: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol__snd_pcm_stream_lock_irqsave_nested: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stream_unlock_irqrestore: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_hw_refine: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_set_state: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_get_state: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_runtime_buffer_set_silence: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stop: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_stop_xrun: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_suspend_all: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_release_substream: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_open_substream: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_kernel_ioctl: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_lib_default_mmap: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_lib_mmap_iomem: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_snd_pcm_mmap_data: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous",
    sym snd_pcm_stream_lock,
    sym snd_pcm_stream_unlock,
    sym snd_pcm_stream_lock_irq,
    sym snd_pcm_stream_unlock_irq,
    sym _snd_pcm_stream_lock_irqsave,
    sym _snd_pcm_stream_lock_irqsave_nested,
    sym snd_pcm_stream_unlock_irqrestore,
    sym snd_pcm_hw_refine,
    sym snd_pcm_set_state,
    sym snd_pcm_get_state,
    sym snd_pcm_runtime_buffer_set_silence,
    sym snd_pcm_stop,
    sym snd_pcm_stop_xrun,
    sym snd_pcm_suspend_all,
    sym snd_pcm_release_substream,
    sym snd_pcm_open_substream,
    sym snd_pcm_kernel_ioctl,
    sym snd_pcm_lib_default_mmap,
    sym snd_pcm_lib_mmap_iomem,
    sym snd_pcm_mmap_data,
    options(att_syntax),
);

fn vm_flags_mod(vma: *mut vm_area_struct, set: u64, clear: u64) {
    vma_start_write(vma);
    __vm_flags_mod(vma, set, clear);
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
    __slate_bits_0: __slate_bits::__SlateBits681U0,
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
    __slate_bits_0: __slate_bits::__SlateBits616U0,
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
fn folio_get(folio: *mut folio) {
    VM_BUG_ON_FOLIO!();
    folio_ref_inc(folio);
}

fn get_page(page: *mut page) {
    let folio: *mut folio = page_folio!(page);
    let mut __v0: i64;
    let __ret_warn_on: i32 = folio_test_slab(folio as *const folio) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "463: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 463b - ., 3; .popsection\n# {0}",
                const 463i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_page_1,
                sym __slate_asm_string_get_page_2,
                const 2128i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "464: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 464b - ., 4; .popsection\n# {0}",
                const 464i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    let mut __v3: i64;
    let __ret_warn_on: i32 = folio_test_large_kmalloc(folio as *const folio) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "465: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 465b - ., 3; .popsection\n# {0}",
                const 465i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_get_page_4,
                sym __slate_asm_string_get_page_5,
                const 2130i32,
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
    __v3 = (__ret_warn_on != 0) as i64;
    if __v3 != 0 {
        return;
    }
    folio_get(folio);
}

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
struct fd {
    word: u64,
}

fn fd_empty(f: fd) -> bool {
    unlikely!(!(f.word != 0)) != 0
}

fn fdput(fd: fd) {
    if unlikely__2!(fd.word & (FDPUT_FPUT as u64)) != 0 {
        unsafe { fput(fd_file!(fd)) };
    }
}

#[inline(always)]
fn class_fd_destructor(p: *mut fd) {
    let _T: fd = unsafe { *p };
    fdput(_T);
}

#[inline(always)]
fn class_fd_constructor(fd: i32) -> fd {
    let t: fd = unsafe { fdget(fd as u32) };
    return t;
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
    __slate_bits_0: __slate_bits::__SlateBits732U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits732U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits732U2,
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
    __slate_bits_3: __slate_bits::__SlateBits732U3,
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
    __slate_bits_0: __slate_bits::__SlateBits729U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_constraints {
    list: plist_head,
    target_value: i32,
    default_value: i32,
    no_constraint_value: i32,
    r#type: u32,
    notifiers: *mut blocking_notifier_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_request {
    node: plist_node,
    qos: *mut pm_qos_constraints,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_flags_request {
    node: list_head,
    flags: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pm_qos_flags {
    list: list_head,
    effective_flags: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct freq_constraints {
    min_freq: pm_qos_constraints,
    min_freq_notifiers: blocking_notifier_head,
    max_freq: pm_qos_constraints,
    max_freq_notifiers: blocking_notifier_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct freq_qos_request {
    r#type: u32,
    pnode: plist_node,
    qos: *mut freq_constraints,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos_request {
    r#type: u32,
    data: __SlateRecord_pm_qos_h_109,
    dev: *mut device,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {
    resume_latency: pm_qos_constraints,
    latency_tolerance: pm_qos_constraints,
    freq: freq_constraints,
    flags: pm_qos_flags,
    resume_latency_req: *mut dev_pm_qos_request,
    latency_tolerance_req: *mut dev_pm_qos_request,
    flags_req: *mut dev_pm_qos_request,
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
struct snd_refcount {
    count: __SlateRecord_types_h_188,
    waiter: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_card {
    number: i32,
    id: [u8; 16],
    driver: [u8; 16],
    shortname: [u8; 32],
    longname: [u8; 80],
    irq_descr: [u8; 32],
    mixername: [u8; 80],
    components: *mut u8,
    components_alloc_size: u32,
    module: *mut module,
    private_data: *mut (),
    private_free: Option<unsafe extern "C" fn(*mut snd_card)>,
    devices: list_head,
    ctl_dev: *mut device,
    last_numid: u32,
    controls_rwsem: rw_semaphore,
    controls_rwlock: rwlock,
    controls_count: i32,
    user_ctl_alloc_size: u64,
    controls: list_head,
    ctl_files: list_head,
    ctl_numids: xarray,
    ctl_hash: xarray,
    ctl_hash_collision: bool,
    proc_root: *mut snd_info_entry,
    proc_root_link: *mut proc_dir_entry,
    files_list: list_head,
    s_f_ops: *mut snd_shutdown_f_ops,
    files_lock: spinlock,
    shutdown: i32,
    release_completion: *mut completion,
    dev: *mut device,
    card_dev: device,
    dev_groups: [*const attribute_group; 4],
    registered: bool,
    managed: bool,
    releasing: bool,
    sync_irq: i32,
    remove_sleep: wait_queue_head,
    total_pcm_alloc_bytes: u64,
    memory_mutex: mutex,
    power_state: u32,
    power_sleep: wait_queue_head,
    power_ref: snd_refcount,
    private_data_area: [u8; 0],
}

fn snd_card_unref(card: *mut snd_card) {
    unsafe { put_device(core::ptr::addr_of_mut!((*card).card_dev)) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_aes_iec958 {
    status: [u8; 24],
    subcode: [u8; 147],
    pad: u8,
    dig_subframe: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_info {
    device: u32,
    subdevice: u32,
    stream: i32,
    card: i32,
    id: [u8; 64],
    name: [u8; 80],
    subname: [u8; 32],
    dev_class: i32,
    dev_subclass: i32,
    subdevices_count: u32,
    subdevices_avail: u32,
    pad1: [u8; 16],
    reserved: [u8; 64],
}

// Approx tick duration in us
#[repr(C)]
#[derive(Clone, Copy)]
struct snd_interval {
    min: u32,
    max: u32,
    __slate_bits_0: __slate_bits::__SlateBits804U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_mask {
    bits: [u32; 8],
}

impl snd_mask {
    const ZERO: Self = Self {
        bits: [0u32; 8],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_hw_params {
    flags: u32,
    masks: [snd_mask; 3],
    mres: [snd_mask; 5],
    intervals: [snd_interval; 12],
    ires: [snd_interval; 9],
    rmask: u32,
    cmask: u32,
    info: u32,
    msbits: u32,
    rate_num: u32,
    rate_den: u32,
    fifo_size: u64,
    sync: [u8; 16],
    reserved: [u8; 48],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_sw_params {
    tstamp_mode: i32,
    period_step: u32,
    sleep_min: u32,
    avail_min: u64,
    xfer_align: u64,
    start_threshold: u64,
    stop_threshold: u64,
    silence_threshold: u64,
    silence_size: u64,
    boundary: u64,
    proto: u32,
    tstamp_type: u32,
    reserved: [u8; 56],
}

impl snd_pcm_sw_params {
    const ZERO: Self = Self {
        tstamp_mode: 0i32,
        period_step: 0u32,
        sleep_min: 0u32,
        avail_min: 0u64,
        xfer_align: 0u64,
        start_threshold: 0u64,
        stop_threshold: 0u64,
        silence_threshold: 0u64,
        silence_size: 0u64,
        boundary: 0u64,
        proto: 0u32,
        tstamp_type: 0u32,
        reserved: [0u8; 56],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_channel_info {
    channel: u32,
    offset: i64,
    first: u32,
    step: u32,
}

impl snd_pcm_channel_info {
    const ZERO: Self = Self {
        channel: 0u32,
        offset: 0i64,
        first: 0u32,
        step: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __snd_timespec {
    tv_sec: i32,
    tv_nsec: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_mmap_status {
    state: i32,
    pad1: u32,
    __pad1: [u8; 0],
    hw_ptr: u64,
    __pad2: [u8; 0],
    tstamp: __kernel_timespec,
    suspended_state: i32,
    pad3: u32,
    audio_tstamp: __kernel_timespec,
}

impl snd_pcm_mmap_status {
    const ZERO: Self = Self {
        state: 0i32,
        pad1: 0u32,
        __pad1: [0u8; 0],
        hw_ptr: 0u64,
        __pad2: [0u8; 0],
        tstamp: __kernel_timespec::ZERO,
        suspended_state: 0i32,
        pad3: 0u32,
        audio_tstamp: __kernel_timespec::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_mmap_control {
    __pad1: [u8; 0],
    appl_ptr: u64,
    __pad2: [u8; 0],
    __pad3: [u8; 0],
    avail_min: u64,
    __pad4: [u8; 0],
}

impl snd_pcm_mmap_control {
    const ZERO: Self = Self {
        __pad1: [0u8; 0],
        appl_ptr: 0u64,
        __pad2: [0u8; 0],
        __pad3: [0u8; 0],
        avail_min: 0u64,
        __pad4: [0u8; 0],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_sync_ptr {
    flags: u32,
    pad1: u32,
    s: __SlateRecord_asound_h_597,
    c: __SlateRecord_asound_h_601,
}

impl snd_pcm_sync_ptr {
    const ZERO: Self = Self {
        flags: 0u32,
        pad1: 0u32,
        s: __SlateRecord_asound_h_597::ZERO,
        c: __SlateRecord_asound_h_601::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_xferi {
    result: i64,
    buf: *mut (),
    frames: u64,
}

impl snd_xferi {
    const ZERO: Self = Self {
        result: 0i64,
        buf: core::ptr::null_mut(),
        frames: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_xfern {
    result: i64,
    bufs: *mut *mut (),
    frames: u64,
}

impl snd_xfern {
    const ZERO: Self = Self {
        result: 0i64,
        bufs: core::ptr::null_mut(),
        frames: 0u64,
    };
}

// virtual mixer device
#[repr(C)]
#[derive(Clone, Copy)]
struct snd_ctl_elem_id {
    numid: u32,
    iface: i32,
    device: u32,
    subdevice: u32,
    name: [u8; 44],
    index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_ctl_elem_info {
    id: snd_ctl_elem_id,
    r#type: i32,
    access: u32,
    count: u32,
    owner: i32,
    value: __SlateRecord_asound_h_1164,
    reserved: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_ctl_elem_value {
    id: snd_ctl_elem_id,
    __slate_bits_0: __slate_bits::__SlateBits831U0,
    value: __SlateRecord_asound_h_1190,
    reserved: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_kcontrol_volatile {
    owner: *mut snd_ctl_file,
    access: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_kcontrol {
    list: list_head,
    id: snd_ctl_elem_id,
    count: u32,
    info: Option<unsafe extern "C" fn(*mut snd_kcontrol, *mut snd_ctl_elem_info) -> i32>,
    get: Option<unsafe extern "C" fn(*mut snd_kcontrol, *mut snd_ctl_elem_value) -> i32>,
    put: Option<unsafe extern "C" fn(*mut snd_kcontrol, *mut snd_ctl_elem_value) -> i32>,
    tlv: __SlateRecord_control_h_78,
    private_value: u64,
    private_data: *mut (),
    private_free: Option<unsafe extern "C" fn(*mut snd_kcontrol)>,
    vd: [snd_kcontrol_volatile; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_ctl_file {
    list: list_head,
    card: *mut snd_card,
    pid: *mut pid,
    preferred_subdevice: [i32; 2],
    change_sleep: wait_queue_head,
    read_lock: spinlock,
    fasync: *mut snd_fasync,
    subscribed: i32,
    events: list_head,
}

// optional flags for follower
// The rest seem to be more-or-less nonstandard. Check them!
#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {
    _qproc: Option<unsafe extern "C" fn(*mut file, *mut wait_queue_head, *mut poll_table_struct)>,
    _key: u32,
}

fn poll_wait(
    filp: *mut file,
    wait_address: *mut wait_queue_head,
    p: *mut poll_table_struct,
) {
    if !::slate_support::opaque_is_null(p) && (unsafe { (*p)._qproc }) != None {
        unsafe { (*p)._qproc.unwrap()(filp, wait_address, p) };
        // This memory barrier is paired in the wq_has_sleeper().
        // See the comment above prepare_to_wait(), we need to
        // ensure that subsequent tests in this thread can't be
        // reordered with __add_wait_queue() in _qproc() paths.
        kcsan_mb!();
        unsafe {
            core::arch::asm!("lock addl $0,-4(%rsp)", options(nostack, att_syntax));
        }
    }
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
struct snd_info_buffer {
    buffer: *mut u8,
    curr: u32,
    size: u32,
    len: u32,
    stop: i32,
    error: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_info_entry_text {
    read: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut snd_info_buffer)>,
    write: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut snd_info_buffer)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_info_entry_ops {
    open: Option<unsafe extern "C" fn(*mut snd_info_entry, u16, *mut *mut ()) -> i32>,
    release: Option<unsafe extern "C" fn(*mut snd_info_entry, u16, *mut ()) -> i32>,
    read: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut (), *mut file, *mut u8, u64, i64) -> i64>,
    write: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut (), *mut file, *const u8, u64, i64) -> i64>,
    llseek: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut (), *mut file, i64, i32) -> i64>,
    poll: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut (), *mut file, *mut poll_table_struct) -> u32>,
    ioctl: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut (), *mut file, u32, u64) -> i32>,
    mmap: Option<unsafe extern "C" fn(*mut snd_info_entry, *mut (), *mut inode, *mut file, *mut vm_area_struct) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_info_entry {
    name: *const u8,
    mode: u16,
    size: i64,
    content: u16,
    c: __SlateRecord_info_h_65,
    parent: *mut snd_info_entry,
    module: *mut module,
    private_data: *mut (),
    private_free: Option<unsafe extern "C" fn(*mut snd_info_entry)>,
    p: *mut proc_dir_entry,
    access: mutex,
    children: list_head,
    list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_dma_device {
    r#type: i32,
    dir: u32,
    need_sync: bool,
    dev: *mut device,
}

// buffer types
// not defined
// continuous no-DMA memory
// vmalloc'ed buffer
#[repr(C)]
#[derive(Clone, Copy)]
struct snd_dma_buffer {
    dev: snd_dma_device,
    area: *mut u8,
    addr: u64,
    bytes: u64,
    private_data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_hardware {
    info: u32,
    formats: u64,
    subformats: u32,
    rates: u32,
    rate_min: u32,
    rate_max: u32,
    channels_min: u32,
    channels_max: u32,
    buffer_bytes_max: u64,
    period_bytes_min: u64,
    period_bytes_max: u64,
    periods_min: u32,
    periods_max: u32,
    fifo_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_ops {
    open: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>,
    close: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>,
    ioctl: Option<unsafe extern "C" fn(*mut snd_pcm_substream, u32, *mut ()) -> i32>,
    hw_params: Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut snd_pcm_hw_params) -> i32>,
    hw_free: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>,
    prepare: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>,
    trigger: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32) -> i32>,
    sync_stop: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>,
    pointer: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> u64>,
    get_time_info: Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut timespec64, *mut timespec64, *mut snd_pcm_audio_tstamp_config, *mut snd_pcm_audio_tstamp_report) -> i32>,
    fill_silence: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32, u64, u64) -> i32>,
    copy: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32, u64, *mut iov_iter, u64) -> i32>,
    page: Option<unsafe extern "C" fn(*mut snd_pcm_substream, u64) -> *mut page>,
    mmap: Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut vm_area_struct) -> i32>,
    ack: Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_file {
    substream: *mut snd_pcm_substream,
    no_compat_mmap: i32,
    user_pversion: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_hw_rule {
    cond: u32,
    var: i32,
    deps: [i32; 5],
    func: Option<unsafe extern "C" fn(*mut snd_pcm_hw_params, *mut snd_pcm_hw_rule) -> i32>,
    private: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_hw_constraints {
    masks: [snd_mask; 3],
    intervals: [snd_interval; 12],
    rules_num: u32,
    rules_all: u32,
    rules: *mut snd_pcm_hw_rule,
}

fn constrs_mask(constrs: *mut snd_pcm_hw_constraints, var: i32) -> *mut snd_mask {
    unsafe {
        (*constrs).masks
            .as_mut_ptr()
            .wrapping_offset(var.wrapping_sub(SNDRV_PCM_HW_PARAM_FIRST_MASK) as isize)
    }
}

fn constrs_interval(
    constrs: *mut snd_pcm_hw_constraints,
    var: i32,
) -> *mut snd_interval {
    unsafe {
        (*constrs).intervals
            .as_mut_ptr()
            .wrapping_offset(
                var.wrapping_sub(SNDRV_PCM_HW_PARAM_FIRST_INTERVAL) as isize,
            )
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_hw_constraint_list {
    list: *const u32,
    count: u32,
    mask: u32,
}

impl snd_pcm_hw_constraint_list {
    const ZERO: Self = Self {
        list: core::ptr::null(),
        count: 0u32,
        mask: 0u32,
    };
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct snd_pcm_audio_tstamp_config {
    __slate_bits_0: __slate_bits::__SlateBits858U0,
}

fn snd_pcm_unpack_audio_tstamp_config(
    data: u32,
    config: *mut snd_pcm_audio_tstamp_config,
) {
    unsafe { (*config).__slate_bits_0.__set_type_requested(data & 0xf) };
    unsafe { (*config).__slate_bits_0.__set_report_delay(data >> 4i32 & 1) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_audio_tstamp_report {
    __slate_bits_0: __slate_bits::__SlateBits859U0,
    accuracy: u32,
}

fn snd_pcm_pack_audio_tstamp_report(
    data: *mut u32,
    accuracy: *mut u32,
    report: *const snd_pcm_audio_tstamp_report,
) {
    let mut tmp: u32 = 0;
    tmp = unsafe { (*report).__slate_bits_0.__get_accuracy_report() };
    tmp <<= 4i32;
    tmp |= unsafe { (*report).__slate_bits_0.__get_actual_type() };
    tmp <<= 1i32;
    tmp |= unsafe { (*report).__slate_bits_0.__get_valid() };
    unsafe {
        *data &= 0xffff;
    } // zero-clear MSBs
    unsafe {
        *data |= tmp << 16i32;
        *accuracy = (*report).accuracy;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_runtime {
    state: i32,
    suspended_state: i32,
    trigger_master: *mut snd_pcm_substream,
    trigger_tstamp: timespec64,
    trigger_tstamp_latched: bool,
    overrange: i32,
    avail_max: u64,
    hw_ptr_base: u64,
    hw_ptr_interrupt: u64,
    hw_ptr_jiffies: u64,
    hw_ptr_buffer_jiffies: u64,
    delay: i64,
    hw_ptr_wrap: u64,
    access: i32,
    format: i32,
    subformat: i32,
    rate: u32,
    channels: u32,
    period_size: u64,
    periods: u32,
    buffer_size: u64,
    min_align: u64,
    byte_align: u64,
    frame_bits: u32,
    sample_bits: u32,
    info: u32,
    rate_num: u32,
    rate_den: u32,
    __slate_bits_0: __slate_bits::__SlateBits866U0,
    tstamp_mode: i32,
    period_step: u32,
    start_threshold: u64,
    stop_threshold: u64,
    silence_threshold: u64,
    silence_size: u64,
    boundary: u64,
    silence_start: u64,
    silence_filled: u64,
    std_sync_id: bool,
    status: *mut snd_pcm_mmap_status,
    control: *mut snd_pcm_mmap_control,
    twake: u64,
    sleep: wait_queue_head,
    tsleep: wait_queue_head,
    fasync: *mut snd_fasync,
    stop_operating: bool,
    buffer_mutex: mutex,
    buffer_accessing: __SlateRecord_types_h_188,
    private_data: *mut (),
    private_free: Option<unsafe extern "C" fn(*mut snd_pcm_runtime)>,
    hw: snd_pcm_hardware,
    hw_constraints: snd_pcm_hw_constraints,
    timer_resolution: u32,
    tstamp_type: i32,
    dma_area: *mut u8,
    dma_addr: u64,
    dma_bytes: u64,
    dma_buffer_p: *mut snd_dma_buffer,
    __slate_bits_1: __slate_bits::__SlateBits866U1,
    audio_tstamp_config: snd_pcm_audio_tstamp_config,
    audio_tstamp_report: snd_pcm_audio_tstamp_report,
    driver_tstamp: timespec64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_group {
    lock: spinlock,
    mutex: mutex,
    substreams: list_head,
    refs: refcount_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_substream {
    pcm: *mut snd_pcm,
    pstr: *mut snd_pcm_str,
    private_data: *mut (),
    number: i32,
    name: [u8; 32],
    stream: i32,
    latency_pm_qos_req: pm_qos_request,
    buffer_bytes_max: u64,
    dma_buffer: snd_dma_buffer,
    dma_max: u64,
    ops: *const snd_pcm_ops,
    runtime: *mut snd_pcm_runtime,
    timer: *mut snd_timer,
    __slate_bits_0: __slate_bits::__SlateBits857U0,
    wait_time: i64,
    next: *mut snd_pcm_substream,
    link_list: list_head,
    self_group: snd_pcm_group,
    group: *mut snd_pcm_group,
    ref_count: i32,
    mmap_count: __SlateRecord_types_h_188,
    f_flags: u32,
    pcm_release: Option<unsafe extern "C" fn(*mut snd_pcm_substream)>,
    pid: *mut pid,
    proc_root: *mut snd_info_entry,
    __slate_bits_1: __slate_bits::__SlateBits857U1,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_str {
    stream: i32,
    pcm: *mut snd_pcm,
    substream_count: u32,
    substream_opened: u32,
    substream: *mut snd_pcm_substream,
    proc_root: *mut snd_info_entry,
    chmap_kctl: *mut snd_kcontrol,
    dev: *mut device,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm {
    card: *mut snd_card,
    list: list_head,
    device: i32,
    info_flags: u32,
    dev_class: u16,
    dev_subclass: u16,
    id: [u8; 64],
    name: [u8; 80],
    streams: [snd_pcm_str; 2],
    open_mutex: mutex,
    open_wait: wait_queue_head,
    private_data: *mut (),
    private_free: Option<unsafe extern "C" fn(*mut snd_pcm)>,
    internal: bool,
    nonatomic: bool,
    no_device_suspend: bool,
}

fn snd_pcm_stream_linked(substream: *mut snd_pcm_substream) -> i32 {
    unsafe {
        ((*substream).group != core::ptr::addr_of_mut!((*substream).self_group)) as i32
    }
}

static class_pcm_stream_lock_irq_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_h_677 {
    lock: *mut snd_pcm_substream,
}

#[inline(always)]
fn class_pcm_stream_lock_irq_destructor(_T: *mut __SlateRecord_pcm_h_677) {
    snd_pcm_stream_unlock_irq(unsafe { (*_T).lock });
}

#[inline(always)]
fn class_pcm_stream_lock_irq_lock_ptr(_T: &__SlateRecord_pcm_h_677) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut snd_pcm_substream) as u64)
            as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_pcm_stream_lock_irq_constructor(
    l: *mut snd_pcm_substream,
) -> __SlateRecord_pcm_h_677 {
    let mut _t: __SlateRecord_pcm_h_677 = __SlateRecord_pcm_h_677 { lock: l };
    let _T: *mut __SlateRecord_pcm_h_677 = core::ptr::addr_of_mut!(_t);
    snd_pcm_stream_lock_irq(unsafe { (*_T).lock });
    return _t;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pcm_h_680 {
    lock: *mut snd_pcm_substream,
    flags: u64,
}

impl __SlateRecord_pcm_h_680 {
    const ZERO: Self = Self {
        lock: core::ptr::null_mut(),
        flags: 0u64,
    };
}

#[inline(always)]
fn class_pcm_stream_lock_irqsave_destructor(_T: *mut __SlateRecord_pcm_h_680) {
    unsafe { snd_pcm_stream_unlock_irqrestore((*_T).lock, (*_T).flags) };
}

#[inline(always)]
fn class_pcm_stream_lock_irqsave_constructor(
    l: *mut snd_pcm_substream,
) -> __SlateRecord_pcm_h_680 {
    let mut _t: __SlateRecord_pcm_h_680 = __SlateRecord_pcm_h_680 {
        lock: l,
        ..__SlateRecord_pcm_h_680::ZERO
    };
    let _T: *mut __SlateRecord_pcm_h_680 = core::ptr::addr_of_mut!(_t);
    unsafe {
        snd_pcm_stream_lock_irqsave!((*_T).lock, (*_T).flags);
    }
    return _t;
}

// snd_pcm_group_for_each_entry - iterate over the linked substreams
// @s: the iterator
// @substream: the substream
//
// Iterate over the all linked substreams to the given @substream.
// When @substream isn't linked with any others, this gives returns @substream
// itself once.
fn snd_pcm_running(substream: *mut snd_pcm_substream) -> i32 {
    ((unsafe { (*(*substream).runtime).state }) == SNDRV_PCM_STATE_RUNNING
        || (unsafe { (*(*substream).runtime).state }) == SNDRV_PCM_STATE_DRAINING
            && (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32))
        as i32
}

fn __snd_pcm_set_state(runtime: *mut snd_pcm_runtime, state: i32) {
    unsafe {
        (*runtime).state = state;
        (*(*runtime).status).state = state;
    } // copy for mmap
}

fn bytes_to_samples(runtime: *mut snd_pcm_runtime, size: i64) -> i64 {
    size.wrapping_mul(8) / unsafe { (*runtime).sample_bits as i64 }
}

fn bytes_to_frames(runtime: *mut snd_pcm_runtime, size: i64) -> i64 {
    size.wrapping_mul(8) / unsafe { (*runtime).frame_bits as i64 }
}

fn frames_to_bytes(runtime: *mut snd_pcm_runtime, size: i64) -> i64 {
    size.wrapping_mul(unsafe { (*runtime).frame_bits as i64 }) / 8
}

fn frame_aligned(runtime: *mut snd_pcm_runtime, bytes: i64) -> i32 {
    ((bytes as u64) % unsafe { (*runtime).byte_align } == 0) as i32
}

fn snd_pcm_playback_avail(runtime: *mut snd_pcm_runtime) -> u64 {
    let mut avail: i64 = unsafe {
        (*(*runtime).status).hw_ptr
            .wrapping_add((*runtime).buffer_size)
            .wrapping_sub((*(*runtime).control).appl_ptr) as i64
    };
    if avail < 0 {
        avail = (avail as u64).wrapping_add(unsafe { (*runtime).boundary }) as i64;
    } else {
        if (avail as u64) >= unsafe { (*runtime).boundary } {
            avail = (avail as u64).wrapping_sub(unsafe { (*runtime).boundary }) as i64;
        }
    }
    avail as u64
}

fn snd_pcm_capture_avail(runtime: *mut snd_pcm_runtime) -> u64 {
    let mut avail: i64 = unsafe {
        (*(*runtime).status).hw_ptr.wrapping_sub((*(*runtime).control).appl_ptr) as i64
    };
    if avail < 0 {
        avail = (avail as u64).wrapping_add(unsafe { (*runtime).boundary }) as i64;
    }
    avail as u64
}

fn snd_pcm_playback_hw_avail(runtime: *mut snd_pcm_runtime) -> i64 {
    unsafe {
        (*runtime).buffer_size.wrapping_sub(snd_pcm_playback_avail(runtime)) as i64
    }
}

fn snd_pcm_capture_hw_avail(runtime: *mut snd_pcm_runtime) -> i64 {
    unsafe { (*runtime).buffer_size.wrapping_sub(snd_pcm_capture_avail(runtime)) as i64 }
}

fn snd_pcm_playback_data(substream: *mut snd_pcm_substream) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if unsafe { (*runtime).stop_threshold >= (*runtime).boundary } {
        return 1;
    }
    (snd_pcm_playback_avail(runtime) < unsafe { (*runtime).buffer_size }) as i32
}

fn snd_pcm_playback_empty(substream: *mut snd_pcm_substream) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    (snd_pcm_playback_avail(runtime) >= unsafe { (*runtime).buffer_size }) as i32
}

fn hw_is_mask(var: i32) -> i32 {
    (var >= SNDRV_PCM_HW_PARAM_FIRST_MASK && var <= SNDRV_PCM_HW_PARAM_LAST_MASK) as i32
}

fn hw_is_interval(var: i32) -> i32 {
    (var >= SNDRV_PCM_HW_PARAM_FIRST_INTERVAL && var <= SNDRV_PCM_HW_PARAM_LAST_INTERVAL)
        as i32
}

fn hw_param_mask(params: *mut snd_pcm_hw_params, var: i32) -> *mut snd_mask {
    unsafe {
        (*params).masks
            .as_mut_ptr()
            .wrapping_offset(var.wrapping_sub(SNDRV_PCM_HW_PARAM_FIRST_MASK) as isize)
    }
}

fn hw_param_interval(params: *mut snd_pcm_hw_params, var: i32) -> *mut snd_interval {
    unsafe {
        (*params).intervals
            .as_mut_ptr()
            .wrapping_offset(
                var.wrapping_sub(SNDRV_PCM_HW_PARAM_FIRST_INTERVAL) as isize,
            )
    }
}

fn hw_param_mask_c(params: *const snd_pcm_hw_params, var: i32) -> *const snd_mask {
    unsafe {
        (*params).masks
            .as_ptr()
            .wrapping_offset(var.wrapping_sub(SNDRV_PCM_HW_PARAM_FIRST_MASK) as isize)
    }
}

fn hw_param_interval_c(
    params: *const snd_pcm_hw_params,
    var: i32,
) -> *const snd_interval {
    unsafe {
        (*params).intervals
            .as_ptr()
            .wrapping_offset(
                var.wrapping_sub(SNDRV_PCM_HW_PARAM_FIRST_INTERVAL) as isize,
            )
    }
}

fn params_channels(p: *const snd_pcm_hw_params) -> u32 {
    unsafe { (*hw_param_interval_c(p, SNDRV_PCM_HW_PARAM_CHANNELS)).min }
}

fn params_rate(p: *const snd_pcm_hw_params) -> u32 {
    unsafe { (*hw_param_interval_c(p, SNDRV_PCM_HW_PARAM_RATE)).min }
}

fn params_period_size(p: *const snd_pcm_hw_params) -> u32 {
    unsafe { (*hw_param_interval_c(p, SNDRV_PCM_HW_PARAM_PERIOD_SIZE)).min }
}

fn params_periods(p: *const snd_pcm_hw_params) -> u32 {
    unsafe { (*hw_param_interval_c(p, SNDRV_PCM_HW_PARAM_PERIODS)).min }
}

fn params_buffer_size(p: *const snd_pcm_hw_params) -> u32 {
    unsafe { (*hw_param_interval_c(p, SNDRV_PCM_HW_PARAM_BUFFER_SIZE)).min }
}

fn params_buffer_bytes(p: *const snd_pcm_hw_params) -> u32 {
    unsafe { (*hw_param_interval_c(p, SNDRV_PCM_HW_PARAM_BUFFER_BYTES)).min }
}

fn snd_pcm_lib_write(
    substream: *mut snd_pcm_substream,
    buf: *const (),
    frames: u64,
) -> i64 {
    unsafe { __snd_pcm_lib_xfer(substream, buf as *mut (), true, frames, false) }
}

fn snd_pcm_lib_read(
    substream: *mut snd_pcm_substream,
    buf: *mut (),
    frames: u64,
) -> i64 {
    unsafe { __snd_pcm_lib_xfer(substream, buf, true, frames, false) }
}

fn snd_pcm_lib_writev(
    substream: *mut snd_pcm_substream,
    bufs: *mut *mut (),
    frames: u64,
) -> i64 {
    unsafe { __snd_pcm_lib_xfer(substream, bufs as *mut (), false, frames, false) }
}

fn snd_pcm_lib_readv(
    substream: *mut snd_pcm_substream,
    bufs: *mut *mut (),
    frames: u64,
) -> i64 {
    unsafe { __snd_pcm_lib_xfer(substream, bufs as *mut (), false, frames, false) }
}

fn snd_pcm_gettime(runtime: *mut snd_pcm_runtime, tv: *mut timespec64) {
    match unsafe { (*runtime).tstamp_type } {
        1 => {
            unsafe { ktime_get_ts64(tv) };
        }
        2 => {
            unsafe { ktime_get_raw_ts64(tv) };
        }
        _ => {
            unsafe { ktime_get_real_ts64(tv) };
        }
    }
}

// pcm_for_each_format - helper to iterate for each format type
// @f: the iterator variable in snd_pcm_format_t type
#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_status64 {
    state: i32,
    rsvd: [u8; 4],
    trigger_tstamp_sec: i64,
    trigger_tstamp_nsec: i64,
    tstamp_sec: i64,
    tstamp_nsec: i64,
    appl_ptr: u64,
    hw_ptr: u64,
    delay: i64,
    avail: u64,
    avail_max: u64,
    overrange: u64,
    suspended_state: i32,
    audio_tstamp_data: u32,
    audio_tstamp_sec: i64,
    audio_tstamp_nsec: i64,
    driver_tstamp_sec: i64,
    driver_tstamp_nsec: i64,
    audio_tstamp_accuracy: u32,
    reserved: [u8; 20],
}

impl snd_pcm_status64 {
    const ZERO: Self = Self {
        state: 0i32,
        rsvd: [0u8; 4],
        trigger_tstamp_sec: 0i64,
        trigger_tstamp_nsec: 0i64,
        tstamp_sec: 0i64,
        tstamp_nsec: 0i64,
        appl_ptr: 0u64,
        hw_ptr: 0u64,
        delay: 0i64,
        avail: 0u64,
        avail_max: 0u64,
        overrange: 0u64,
        suspended_state: 0i32,
        audio_tstamp_data: 0u32,
        audio_tstamp_sec: 0i64,
        audio_tstamp_nsec: 0i64,
        driver_tstamp_sec: 0i64,
        driver_tstamp_nsec: 0i64,
        audio_tstamp_accuracy: 0u32,
        reserved: [0u8; 20],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_status32 {
    state: i32,
    trigger_tstamp_sec: i32,
    trigger_tstamp_nsec: i32,
    tstamp_sec: i32,
    tstamp_nsec: i32,
    appl_ptr: u32,
    hw_ptr: u32,
    delay: i32,
    avail: u32,
    avail_max: u32,
    overrange: u32,
    suspended_state: i32,
    audio_tstamp_data: u32,
    audio_tstamp_sec: i32,
    audio_tstamp_nsec: i32,
    driver_tstamp_sec: i32,
    driver_tstamp_nsec: i32,
    audio_tstamp_accuracy: u32,
    reserved: [u8; 36],
}

impl snd_pcm_status32 {
    const ZERO: Self = Self {
        state: 0i32,
        trigger_tstamp_sec: 0i32,
        trigger_tstamp_nsec: 0i32,
        tstamp_sec: 0i32,
        tstamp_nsec: 0i32,
        appl_ptr: 0u32,
        hw_ptr: 0u32,
        delay: 0i32,
        avail: 0u32,
        avail_max: 0u32,
        overrange: 0u32,
        suspended_state: 0i32,
        audio_tstamp_data: 0u32,
        audio_tstamp_sec: 0i32,
        audio_tstamp_nsec: 0i32,
        driver_tstamp_sec: 0i32,
        driver_tstamp_nsec: 0i32,
        audio_tstamp_accuracy: 0u32,
        reserved: [0u8; 36],
    };
}

// we use so far 64bits only
fn snd_mask_none(mask: *mut snd_mask) {
    unsafe { memset(mask as *mut (), 0i32, core::mem::size_of::<snd_mask>() as u64) };
}

fn snd_mask_any(mask: *mut snd_mask) {
    unsafe {
        memset(
            mask as *mut (),
            0xffi32,
            (SNDRV_MASK_SIZE as u64).wrapping_mul(core::mem::size_of::<u32>() as u64),
        )
    };
}

fn snd_mask_empty(mask: *const snd_mask) -> i32 {
    for i in 0..SNDRV_MASK_SIZE {
        if (unsafe { *(*mask).bits.as_ptr().wrapping_offset(i as isize) }) != 0 {
            return 0;
        }
    }
    1
}

fn snd_mask_min(mask: *const snd_mask) -> u32 {
    for i in 0..SNDRV_MASK_SIZE {
        if (unsafe { *(*mask).bits.as_ptr().wrapping_offset(i as isize) }) != 0 {
            return unsafe {
                __ffs!(*(*mask).bits.as_ptr().wrapping_offset(i as isize))
                    .wrapping_add((i << 5i32) as u64) as u32
            };
        }
    }
    0
}

fn snd_mask_set(mask: *mut snd_mask, val: u32) {
    unsafe {
        *(*mask).bits.as_mut_ptr().wrapping_offset(MASK_OFS!(val) as isize) |= MASK_BIT!(
            val
        );
    }
}

fn snd_mask_reset(mask: *mut snd_mask, val: u32) {
    unsafe {
        *(*mask).bits.as_mut_ptr().wrapping_offset(MASK_OFS!(val) as isize) &= !MASK_BIT!(
            val
        );
    }
}

fn snd_mask_intersect(mask: *mut snd_mask, v: *const snd_mask) {
    for i in 0..SNDRV_MASK_SIZE {
        unsafe {
            *(*mask).bits.as_mut_ptr().wrapping_offset(i as isize) &= *(*v).bits
                .as_ptr()
                .wrapping_offset(i as isize);
        }
    }
}

fn snd_mask_eq(mask: *const snd_mask, v: *const snd_mask) -> i32 {
    ((unsafe {
        memcmp(
            mask as *const (),
            v as *const (),
            (SNDRV_MASK_SIZE as u64).wrapping_mul(core::mem::size_of::<u32>() as u64),
        )
    }) == 0) as i32
}

fn snd_mask_copy(mask: *mut snd_mask, v: *const snd_mask) {
    unsafe {
        *mask = *v;
    }
}

fn snd_mask_test(mask: *const snd_mask, val: u32) -> i32 {
    ((unsafe { *(*mask).bits.as_ptr().wrapping_offset(MASK_OFS!(val) as isize) })
        & MASK_BIT!(val)) as i32
}

fn snd_mask_test_format(mask: *const snd_mask, format: i32) -> i32 {
    snd_mask_test(mask, format as u32)
}

fn snd_mask_single(mask: *const snd_mask) -> i32 {
    let mut c: i32 = 0;
    for i in 0..SNDRV_MASK_SIZE {
        if (unsafe { *(*mask).bits.as_ptr().wrapping_offset(i as isize) }) == 0 {
            continue;
        }
        if (unsafe {
            *(*mask).bits.as_ptr().wrapping_offset(i as isize)
                & (*(*mask).bits.as_ptr().wrapping_offset(i as isize)).wrapping_sub(1)
        }) != 0 {
            return 0;
        }
        if c != 0 {
            return 0;
        }
        c = c.wrapping_add(1);
    }
    1
}

fn snd_mask_refine(mask: *mut snd_mask, v: *const snd_mask) -> i32 {
    let mut old: snd_mask = snd_mask::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    snd_mask_copy(core::ptr::addr_of_mut!(old), mask as *const snd_mask);
    snd_mask_intersect(mask, v);
    if snd_mask_empty(mask as *const snd_mask) != 0 {
        return EINVAL.wrapping_neg();
    }
    (snd_mask_eq(
        mask as *const snd_mask,
        core::ptr::addr_of_mut!(old) as *const snd_mask,
    ) == 0) as i32
}

fn snd_interval_any(i: *mut snd_interval) {
    unsafe {
        (*i).min = 0;
    }
    unsafe { (*i).__slate_bits_0.__set_openmin(0u32) };
    unsafe {
        (*i).max = UINT_MAX;
    }
    unsafe { (*i).__slate_bits_0.__set_openmax(0u32) };
    unsafe { (*i).__slate_bits_0.__set_integer(0u32) };
    unsafe { (*i).__slate_bits_0.__set_empty(0u32) };
}

fn snd_interval_empty(i: *const snd_interval) -> i32 {
    unsafe { (*i).__slate_bits_0.__get_empty() as i32 }
}

fn snd_interval_single(i: *const snd_interval) -> i32 {
    ((unsafe { (*i).min == (*i).max })
        || (unsafe { (*i).min.wrapping_add(1) == (*i).max })
            && ((unsafe { (*i).__slate_bits_0.__get_openmin() as i32 }) != 0
                || (unsafe { (*i).__slate_bits_0.__get_openmax() as i32 }) != 0)) as i32
}

fn snd_interval_value(i: *const snd_interval) -> i32 {
    if (unsafe { (*i).__slate_bits_0.__get_openmin() as i32 }) != 0
        && (unsafe { (*i).__slate_bits_0.__get_openmax() as i32 }) == 0 {
        return unsafe { (*i).max as i32 };
    }
    unsafe { (*i).min as i32 }
}

fn snd_interval_setinteger(i: *mut snd_interval) -> i32 {
    if (unsafe { (*i).__slate_bits_0.__get_integer() as i32 }) != 0 {
        return 0;
    }
    if (unsafe { (*i).__slate_bits_0.__get_openmin() as i32 }) != 0
        && (unsafe { (*i).__slate_bits_0.__get_openmax() as i32 }) != 0
        && unsafe { (*i).min == (*i).max } {
        return EINVAL.wrapping_neg();
    }
    unsafe { (*i).__slate_bits_0.__set_integer(1u32) };
    1
}

fn params_access(p: *const snd_pcm_hw_params) -> i32 {
    snd_mask_min(hw_param_mask_c(p, SNDRV_PCM_HW_PARAM_ACCESS)) as i32
}

fn params_format(p: *const snd_pcm_hw_params) -> i32 {
    snd_mask_min(hw_param_mask_c(p, SNDRV_PCM_HW_PARAM_FORMAT)) as i32
}

fn params_subformat(p: *const snd_pcm_hw_params) -> i32 {
    snd_mask_min(hw_param_mask_c(p, SNDRV_PCM_HW_PARAM_SUBFORMAT)) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_timer_hardware {
    flags: u32,
    resolution: u64,
    resolution_min: u64,
    resolution_max: u64,
    ticks: u64,
    open: Option<unsafe extern "C" fn(*mut snd_timer) -> i32>,
    close: Option<unsafe extern "C" fn(*mut snd_timer) -> i32>,
    c_resolution: Option<unsafe extern "C" fn(*mut snd_timer) -> u64>,
    start: Option<unsafe extern "C" fn(*mut snd_timer) -> i32>,
    stop: Option<unsafe extern "C" fn(*mut snd_timer) -> i32>,
    set_period: Option<unsafe extern "C" fn(*mut snd_timer, u64, u64) -> i32>,
    precise_resolution: Option<unsafe extern "C" fn(*mut snd_timer, *mut u64, *mut u64) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_timer {
    tmr_class: i32,
    card: *mut snd_card,
    module: *mut module,
    tmr_device: i32,
    tmr_subdevice: i32,
    id: [u8; 64],
    name: [u8; 80],
    flags: u32,
    running: i32,
    sticks: u64,
    private_data: *mut (),
    private_free: Option<unsafe extern "C" fn(*mut snd_timer)>,
    hw: snd_timer_hardware,
    lock: spinlock,
    device_list: list_head,
    open_list_head: list_head,
    active_list_head: list_head,
    ack_list_head: list_head,
    sack_list_head: list_head,
    task_work: work_struct,
    kref: kref,
    max_instances: i32,
    num_instances: i32,
}

fn snd_pcm_avail(substream: *mut snd_pcm_substream) -> u64 {
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        return snd_pcm_playback_avail(unsafe { (*substream).runtime });
    } else {
        return snd_pcm_capture_avail(unsafe { (*substream).runtime });
    }
}

fn snd_pcm_hw_avail(substream: *mut snd_pcm_substream) -> u64 {
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        return snd_pcm_playback_hw_avail(unsafe { (*substream).runtime }) as u64;
    } else {
        return snd_pcm_capture_hw_avail(unsafe { (*substream).runtime }) as u64;
    }
}

// loop over all PCM substreams
fn snd_pcm_dma_buffer_sync(substream: *mut snd_pcm_substream, mode: u32) {
    if (unsafe { (*(*substream).runtime).info }) & (SNDRV_PCM_INFO_EXPLICIT_SYNC as u32)
        != 0 {
        unsafe { snd_dma_buffer_sync(snd_pcm_get_dma_buf!(substream), mode) };
    }
}

// Compatibility
static mut snd_pcm_link_rwsem: rw_semaphore = rw_semaphore {
    count: __SlateRecord_types_h_195 {
        counter: 0i64,
    },
    owner: __SlateRecord_types_h_195 {
        counter: 0i64,
    },
    osq: optimistic_spin_queue {
        tail: __SlateRecord_types_h_188 {
            counter: 0i32,
        },
    },
    wait_lock: raw_spinlock {
        raw_lock: qspinlock {
            __slate_anon_0: {
                let mut __t0: __SlateRecord_qspinlock_types_h_15 = unsafe {
                    core::mem::zeroed()
                };
                __t0.val = __SlateRecord_types_h_188 {
                    counter: 0i32,
                };
                __t0
            },
        },
    },
    first_waiter: core::ptr::null_mut::<rwsem_waiter>(),
};

#[unsafe(no_mangle)]
extern "C" fn snd_pcm_group_init(group: *mut snd_pcm_group) {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*group).lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*group).lock) = *{
            __slate_compound_0 = spinlock {
                __slate_anon_0: {
                    let mut __t0: __SlateRecord_spinlock_types_h_18 = core::mem::zeroed();
                    __t0.rlock = raw_spinlock {
                        raw_lock: qspinlock {
                            __slate_anon_0: {
                                let mut __t1: __SlateRecord_qspinlock_types_h_15 = core::mem::zeroed();
                                __t1.val = __SlateRecord_types_h_188 {
                                    counter: 0,
                                };
                                __t1
                            },
                        },
                    };
                    __t0
                },
            };
            core::ptr::addr_of_mut!(__slate_compound_0)
        };
    }
    __mutex_init(
        unsafe { core::ptr::addr_of_mut!((*group).mutex) },
        c"&group->mutex".as_ptr() as *const u8,
        core::ptr::addr_of_mut!(__key),
    );
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*group).substreams) });
    refcount_set(unsafe { core::ptr::addr_of_mut!((*group).refs) }, 1i32);
}

static mut __key: lock_class_key = lock_class_key::ZERO;

// define group lock helpers
fn snd_pcm_group_lock(group: *mut snd_pcm_group, nonatomic: bool) {
    if nonatomic {
        unsafe { mutex_lock(core::ptr::addr_of_mut!((*group).mutex)) };
    } else {
        if IS_ENABLED!() != 0 && false {
            local_bh_disable();
        }
        spin_lock(unsafe { core::ptr::addr_of_mut!((*group).lock) });
        if IS_ENABLED!() != 0 && false {
            local_bh_enable();
        }
    }
}

fn snd_pcm_group_unlock(group: *mut snd_pcm_group, nonatomic: bool) {
    if nonatomic {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*group).mutex)) };
    } else {
        if IS_ENABLED!() != 0 && false {
            local_bh_disable();
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*group).lock) });
        if IS_ENABLED!() != 0 && false {
            local_bh_enable();
        }
    }
}

fn snd_pcm_group_lock_irq(group: *mut snd_pcm_group, nonatomic: bool) {
    if nonatomic {
        unsafe { mutex_lock(core::ptr::addr_of_mut!((*group).mutex)) };
    } else {
        if IS_ENABLED!() != 0 && true {
            local_bh_disable();
        }
        spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*group).lock) });
        if IS_ENABLED!() != 0 && false {
            local_bh_enable();
        }
    }
}

fn snd_pcm_group_unlock_irq(group: *mut snd_pcm_group, nonatomic: bool) {
    if nonatomic {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*group).mutex)) };
    } else {
        if IS_ENABLED!() != 0 && false {
            local_bh_disable();
        }
        spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*group).lock) });
        if IS_ENABLED!() != 0 && true {
            local_bh_enable();
        }
    }
}

/// snd_pcm_stream_lock - Lock the PCM stream
/// @substream: PCM substream
///
/// This locks the PCM stream's spinlock or mutex depending on the nonatomic
/// flag of the given substream.  This also takes the global link rw lock
/// (or rw sem), too, for avoiding the race with linked streams.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stream_lock")]
extern "C" fn snd_pcm_stream_lock(substream: *mut snd_pcm_substream) {
    unsafe {
        snd_pcm_group_lock(
            core::ptr::addr_of_mut!((*substream).self_group),
            (*(*substream).pcm).nonatomic,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stream_lock_519: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream)>, *mut ()>(
        Some(snd_pcm_stream_lock),
    )
};

/// snd_pcm_stream_unlock - Unlock the PCM stream
/// @substream: PCM substream
///
/// This unlocks the PCM stream that has been locked via snd_pcm_stream_lock().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stream_unlock")]
extern "C" fn snd_pcm_stream_unlock(substream: *mut snd_pcm_substream) {
    unsafe {
        snd_pcm_group_unlock(
            core::ptr::addr_of_mut!((*substream).self_group),
            (*(*substream).pcm).nonatomic,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stream_unlock_520: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream)>, *mut ()>(
        Some(snd_pcm_stream_unlock),
    )
};

/// snd_pcm_stream_lock_irq - Lock the PCM stream
/// @substream: PCM substream
///
/// This locks the PCM stream like snd_pcm_stream_lock() and disables the local
/// IRQ (only when nonatomic is false).  In nonatomic case, this is identical
/// as snd_pcm_stream_lock().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stream_lock_irq")]
extern "C" fn snd_pcm_stream_lock_irq(substream: *mut snd_pcm_substream) {
    unsafe {
        snd_pcm_group_lock_irq(
            core::ptr::addr_of_mut!((*substream).self_group),
            (*(*substream).pcm).nonatomic,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stream_lock_irq_521: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream)>, *mut ()>(
        Some(snd_pcm_stream_lock_irq),
    )
};

fn snd_pcm_stream_lock_nested(substream: *mut snd_pcm_substream) {
    let group: *mut snd_pcm_group = unsafe {
        core::ptr::addr_of_mut!((*substream).self_group)
    };
    if unsafe { (*(*substream).pcm).nonatomic } {
        unsafe {
            mutex_lock_nested!(core::ptr::addr_of_mut!((*group).mutex));
        }
    } else {
        unsafe {
            spin_lock_nested!(
                core::ptr::addr_of_mut!((*group).lock),
                SINGLE_DEPTH_NESTING
            );
        }
    }
}

/// snd_pcm_stream_unlock_irq - Unlock the PCM stream
/// @substream: PCM substream
///
/// This is a counter-part of snd_pcm_stream_lock_irq().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stream_unlock_irq")]
extern "C" fn snd_pcm_stream_unlock_irq(substream: *mut snd_pcm_substream) {
    unsafe {
        snd_pcm_group_unlock_irq(
            core::ptr::addr_of_mut!((*substream).self_group),
            (*(*substream).pcm).nonatomic,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stream_unlock_irq_522: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream)>, *mut ()>(
        Some(snd_pcm_stream_unlock_irq),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native._snd_pcm_stream_lock_irqsave")]
extern "C" fn _snd_pcm_stream_lock_irqsave(substream: *mut snd_pcm_substream) -> u64 {
    let mut flags: u64 = 0;
    if unsafe { (*(*substream).pcm).nonatomic } {
        unsafe { mutex_lock(core::ptr::addr_of_mut!((*substream).self_group.mutex)) };
    } else {
        unsafe {
            spin_lock_irqsave!(
                core::ptr::addr_of_mut!((*substream).self_group.lock),
                flags
            );
        }
    }
    flags
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__snd_pcm_stream_lock_irqsave_523: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> u64>, *mut ()>(
        Some(_snd_pcm_stream_lock_irqsave),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native._snd_pcm_stream_lock_irqsave_nested")]
extern "C" fn _snd_pcm_stream_lock_irqsave_nested(
    substream: *mut snd_pcm_substream,
) -> u64 {
    let mut flags: u64 = 0;
    if unsafe { (*(*substream).pcm).nonatomic } {
        unsafe {
            mutex_lock_nested!(core::ptr::addr_of_mut!((*substream).self_group.mutex));
        }
    } else {
        unsafe {
            spin_lock_irqsave_nested!(
                core::ptr::addr_of_mut!((*substream).self_group.lock),
                flags
            );
        }
    }
    flags
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable__snd_pcm_stream_lock_irqsave_nested_524: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> u64>, *mut ()>(
        Some(_snd_pcm_stream_lock_irqsave_nested),
    )
};

/// snd_pcm_stream_unlock_irqrestore - Unlock the PCM stream
/// @substream: PCM substream
/// @flags: irq flags
///
/// This is a counter-part of snd_pcm_stream_lock_irqsave().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stream_unlock_irqrestore")]
extern "C" fn snd_pcm_stream_unlock_irqrestore(
    substream: *mut snd_pcm_substream,
    flags: u64,
) {
    if unsafe { (*(*substream).pcm).nonatomic } {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*substream).self_group.mutex)) };
    } else {
        spin_unlock_irqrestore(
            unsafe { core::ptr::addr_of_mut!((*substream).self_group.lock) },
            flags,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stream_unlock_irqrestore_525: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, u64)>, *mut ()>(
        Some(snd_pcm_stream_unlock_irqrestore),
    )
};

/// Run PCM ioctl ops
fn snd_pcm_ops_ioctl(substream: *mut snd_pcm_substream, cmd: u32, arg: *mut ()) -> i32 {
    if (unsafe { (*(*substream).ops).ioctl }) != None {
        return unsafe { (*(*substream).ops).ioctl.unwrap()(substream, cmd, arg) };
    } else {
        return unsafe { snd_pcm_lib_ioctl(substream, cmd, arg) };
    }
}

#[unsafe(no_mangle)]
extern "C" fn snd_pcm_info(
    substream: *mut snd_pcm_substream,
    info: *mut snd_pcm_info,
) -> i32 {
    let pcm: *mut snd_pcm = unsafe { (*substream).pcm };
    let pstr: *mut snd_pcm_str = unsafe { (*substream).pstr };
    unsafe {
        memset(info as *mut (), 0i32, core::mem::size_of::<snd_pcm_info>() as u64)
    };
    unsafe {
        (*info).card = (*(*pcm).card).number;
        (*info).device = (*pcm).device as u32;
        (*info).stream = (*substream).stream;
        (*info).subdevice = (*substream).number as u32;
        strscpy__22!(
            (*info).id.as_mut_ptr(),
            (*pcm).id.as_mut_ptr(),
            core::mem::size_of::<[u8; 64]>() as u64
        );
        strscpy__38!(
            (*info).name.as_mut_ptr(),
            (*pcm).name.as_mut_ptr(),
            core::mem::size_of::<[u8; 80]>() as u64
        );
        (*info).dev_class = (*pcm).dev_class as i32;
        (*info).dev_subclass = (*pcm).dev_subclass as i32;
        (*info).subdevices_count = (*pstr).substream_count;
        (*info).subdevices_avail = (*pstr).substream_count
            .wrapping_sub((*pstr).substream_opened);
        strscpy__24!(
            (*info).subname.as_mut_ptr(),
            (*substream).name.as_mut_ptr(),
            core::mem::size_of::<[u8; 32]>() as u64
        );
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn snd_pcm_info_user(
    substream: *mut snd_pcm_substream,
    _info: *mut snd_pcm_info,
) -> i32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut err: i32 = 0;
    let mut info: *mut snd_pcm_info = core::ptr::null_mut();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(info) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: *mut snd_pcm_info;
    let __obj_size: u64 = size_mul(core::mem::size_of::<snd_pcm_info>() as u64, 1u64);
    let mut __v2: *mut ();
    let mut __v3: *mut ();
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
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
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
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                }
            },
        );
    }
    __v3 = _res;
    __v2 = __v3;
    __v1 = __v2 as *mut snd_pcm_info;
    info = __v1;
    if ::slate_support::opaque_is_null(info) {
        return ENOMEM.wrapping_neg();
    }
    err = snd_pcm_info(substream, info);
    if err >= 0 {
        if copy_to_user(
            _info as *mut (),
            info as *const (),
            core::mem::size_of::<snd_pcm_info>() as u64,
        ) != 0 {
            err = EFAULT.wrapping_neg();
        }
    }
    err
}

fn hw_support_mmap(substream: *mut snd_pcm_substream) -> bool {
    let mut dmabuf: *mut snd_dma_buffer = core::ptr::null_mut();
    if (unsafe { (*(*substream).runtime).hw.info }) & (SNDRV_PCM_INFO_MMAP as u32) == 0 {
        return false;
    }
    if (unsafe { (*(*substream).ops).mmap }) != None
        || (unsafe { (*(*substream).ops).page }) != None {
        return true;
    }
    dmabuf = snd_pcm_get_dma_buf!(substream);
    if ::slate_support::opaque_is_null(dmabuf) {
        dmabuf = unsafe { core::ptr::addr_of_mut!((*substream).dma_buffer) };
    }
    match unsafe { (*dmabuf).dev.r#type } {
        0 => {
            return true;
            // we can't know the device, so just assume that the driver does
            // everything right
        }
        1 | 7 => {
            return true;
        }
        _ => {
            return unsafe { dma_can_mmap((*dmabuf).dev.dev) };
        }
    }
    unsafe { core::mem::zeroed() }
}

fn constrain_mask_params(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let constrs: *mut snd_pcm_hw_constraints = unsafe {
        core::ptr::addr_of_mut!((*(*substream).runtime).hw_constraints)
    };
    let mut m: *mut snd_mask = core::ptr::null_mut();
    let mut old_mask: snd_mask = snd_mask::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old_mask) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut changed: i32 = 0;
    for k in SNDRV_PCM_HW_PARAM_FIRST_MASK
        as u32..((SNDRV_PCM_HW_PARAM_LAST_MASK as u32) + 1) {
        m = hw_param_mask(params, k as i32);
        if snd_mask_empty(m as *const snd_mask) != 0 {
            return EINVAL.wrapping_neg();
        }
        // This parameter is not requested to change by a caller.
        if (unsafe { (*params).rmask }) & PARAM_MASK_BIT!(k) == 0 {
            continue;
        }
        if trace_hw_mask_param_enabled!() != 0 {
            old_mask = unsafe { *m };
        }
        changed = snd_mask_refine(m, constrs_mask(constrs, k as i32) as *const snd_mask);
        if changed < 0 {
            return changed;
        }
        if changed == 0 {
            continue;
        }
        // Set corresponding flag so that the caller gets it.
        unsafe {
            (*params).cmask |= PARAM_MASK_BIT!(k);
        }
    }
    0
}

fn constrain_interval_params(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let constrs: *mut snd_pcm_hw_constraints = unsafe {
        core::ptr::addr_of_mut!((*(*substream).runtime).hw_constraints)
    };
    let mut i: *mut snd_interval = core::ptr::null_mut();
    let mut old_interval: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old_interval) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let mut changed: i32 = 0;
    for k in SNDRV_PCM_HW_PARAM_FIRST_INTERVAL
        as u32..((SNDRV_PCM_HW_PARAM_LAST_INTERVAL as u32) + 1) {
        i = hw_param_interval(params, k as i32);
        if snd_interval_empty(i as *const snd_interval) != 0 {
            return EINVAL.wrapping_neg();
        }
        // This parameter is not requested to change by a caller.
        if (unsafe { (*params).rmask }) & PARAM_MASK_BIT!(k) == 0 {
            continue;
        }
        if trace_hw_interval_param_enabled!() != 0 {
            old_interval = unsafe { *i };
        }
        changed = unsafe {
            snd_interval_refine(
                i,
                constrs_interval(constrs, k as i32) as *const snd_interval,
            )
        };
        if changed < 0 {
            return changed;
        }
        if changed == 0 {
            continue;
        }
        // Set corresponding flag so that the caller gets it.
        unsafe {
            (*params).cmask |= PARAM_MASK_BIT!(k);
        }
    }
    0
}

fn constrain_params_by_rules(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let constrs: *mut snd_pcm_hw_constraints = unsafe {
        core::ptr::addr_of_mut!((*(*substream).runtime).hw_constraints)
    };
    let mut k: u32 = 0;
    let mut vstamps: __SlateAlign16<[u32; 20]> = __SlateAlign16([0u32; 20]);
    let mut stamp: u32 = 0;
    let mut r: *mut snd_pcm_hw_rule = core::ptr::null_mut();
    let mut d: u32 = 0;
    let mut old_mask: snd_mask = snd_mask::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old_mask) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut old_interval: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old_interval) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let mut again: bool = false;
    let mut changed: i32 = 0;
    let err: i32 = 0;
    // Each application of rule has own sequence number.
    //
    // Each member of 'rstamps' array represents the sequence number of
    // recent application of corresponding rule.
    let mut rstamps: *mut u32 = core::ptr::null_mut();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(rstamps) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: *mut ();
    let mut __v2: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            _kmalloc_array_noprof(
                (*constrs).rules_num as u64,
                core::mem::size_of::<u32>() as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                *{
                    __slate_compound_3 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_3)
                },
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            _kmalloc_array_noprof(
                (*constrs).rules_num as u64,
                core::mem::size_of::<u32>() as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_ZERO_BIT as i32)) as u32),
                *{
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                },
            )
        };
    }
    __v2 = _res;
    __v1 = __v2;
    rstamps = __v1 as *mut u32;
    if ::slate_support::opaque_is_null(rstamps) {
        return ENOMEM.wrapping_neg();
    }
    // Each member of 'vstamps' array represents the sequence number of
    // recent application of rule in which corresponding parameters were
    // changed.
    //
    // In initial state, elements corresponding to parameters requested by
    // a caller is 1. For unrequested parameters, corresponding members
    // have 0 so that the parameters are never changed anymore.
    k = 0;
    while k <= (SNDRV_PCM_HW_PARAM_LAST_INTERVAL as u32) {
        vstamps.0[k as usize] = (((unsafe { (*params).rmask }) & PARAM_MASK_BIT!(k) != 0)
            as i32) as u32;
        k = k.wrapping_add(1);
    }
    // Due to the above design, actual sequence number starts at 2.
    stamp = 2;
    loop {
        again = false; // Apply all rules in order.
        k = 0;
        while k < unsafe { (*constrs).rules_num } {
            r = unsafe { (*constrs).rules.wrapping_offset(k as isize) };
            // Check condition bits of this rule. When the rule has
            // some condition bits, parameter without the bits is
            // never processed. SNDRV_PCM_HW_PARAMS_NO_PERIOD_WAKEUP
            // is an example of the condition bits.
            if !((unsafe { (*r).cond }) != 0
                && (unsafe { (*r).cond & (*params).flags }) == 0) {
                // The 'deps' array includes maximum four dependencies
                // to SNDRV_PCM_HW_PARAM_XXXs for this rule. The fifth
                // member of this array is a sentinel and should be
                // negative value.
                //
                // This rule should be processed in this time when dependent
                // parameters were changed at former applications of the other
                // rules.
                d = 0;
                while (unsafe { *(*r).deps.as_mut_ptr().wrapping_offset(d as isize) })
                    >= 0 {
                    if vstamps.0[unsafe {
                        *(*r).deps.as_mut_ptr().wrapping_offset(d as isize) as usize
                    }] > unsafe { *rstamps.wrapping_offset(k as isize) } {
                        break;
                    }
                    d = d.wrapping_add(1);
                }
                if !((unsafe { *(*r).deps.as_mut_ptr().wrapping_offset(d as isize) })
                    < 0) {
                    if trace_hw_mask_param_enabled!() != 0 {
                        if hw_is_mask(unsafe { (*r).var }) != 0 {
                            old_mask = unsafe { *hw_param_mask(params, (*r).var) };
                        }
                    }
                    if trace_hw_interval_param_enabled!() != 0 {
                        if hw_is_interval(unsafe { (*r).var }) != 0 {
                            old_interval = unsafe {
                                *hw_param_interval(params, (*r).var)
                            };
                        }
                    }
                    changed = unsafe { (*r).func.unwrap()(params, r) };
                    if changed < 0 {
                        return changed;
                    }
                    // When the parameter is changed, notify it to the caller
                    // by corresponding returned bit, then preparing for next
                    // iteration.
                    if changed != 0 && (unsafe { (*r).var }) >= 0 {
                        if hw_is_mask(unsafe { (*r).var }) != 0 {}
                        if hw_is_interval(unsafe { (*r).var }) != 0 {}
                        unsafe {
                            (*params).cmask |= PARAM_MASK_BIT!((*r).var);
                        }
                        vstamps.0[unsafe { (*r).var as usize }] = stamp;
                        again = true;
                    }
                    let __v8: u32 = stamp;
                    stamp = __v8.wrapping_add(1);
                    unsafe {
                        *rstamps.wrapping_offset(k as isize) = __v8;
                    }
                }
            }
            k = k.wrapping_add(1);
        }
        // Iterate to evaluate all rules till no parameters are changed.
        if !again {
            break;
        }
    }
    err
}

fn fixup_unreferenced_params(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut i: *const snd_interval = core::ptr::null();
    let mut m: *const snd_mask = core::ptr::null();
    let mut m_rw: *mut snd_mask = core::ptr::null_mut();
    let mut err: i32 = 0;
    if (unsafe { (*params).msbits }) == 0 {
        i = hw_param_interval_c(
            params as *const snd_pcm_hw_params,
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
        );
        if snd_interval_single(i) != 0 {
            unsafe {
                (*params).msbits = snd_interval_value(i) as u32;
            }
        }
        m = hw_param_mask_c(
            params as *const snd_pcm_hw_params,
            SNDRV_PCM_HW_PARAM_FORMAT,
        );
        if snd_mask_single(m) != 0 {
            let format: i32 = snd_mask_min(m) as i32;
            unsafe {
                (*params).msbits = snd_pcm_format_width(format) as u32;
            }
        }
    }
    if (unsafe { (*params).msbits }) != 0 {
        m = hw_param_mask_c(
            params as *const snd_pcm_hw_params,
            SNDRV_PCM_HW_PARAM_FORMAT,
        );
        if snd_mask_single(m) != 0 {
            let format: i32 = snd_mask_min(m) as i32;
            if (unsafe { snd_pcm_format_linear(format) }) != 0
                && unsafe { (snd_pcm_format_width(format) as u32) != (*params).msbits } {
                m_rw = hw_param_mask(params, SNDRV_PCM_HW_PARAM_SUBFORMAT);
                snd_mask_reset(m_rw, SNDRV_PCM_SUBFORMAT_MSBITS_MAX as u32);
                if snd_mask_empty(m_rw as *const snd_mask) != 0 {
                    return EINVAL.wrapping_neg();
                }
            }
        }
    }
    if (unsafe { (*params).rate_den }) == 0 {
        i = hw_param_interval_c(
            params as *const snd_pcm_hw_params,
            SNDRV_PCM_HW_PARAM_RATE,
        );
        if snd_interval_single(i) != 0 {
            unsafe {
                (*params).rate_num = snd_interval_value(i) as u32;
                (*params).rate_den = 1;
            }
        }
    }
    if (unsafe { (*params).fifo_size }) == 0 {
        m = hw_param_mask_c(
            params as *const snd_pcm_hw_params,
            SNDRV_PCM_HW_PARAM_FORMAT,
        );
        i = hw_param_interval_c(
            params as *const snd_pcm_hw_params,
            SNDRV_PCM_HW_PARAM_CHANNELS,
        );
        if snd_mask_single(m) != 0 && snd_interval_single(i) != 0 {
            err = snd_pcm_ops_ioctl(
                substream,
                SNDRV_PCM_IOCTL1_FIFO_SIZE as u32,
                params as *mut (),
            );
            if err < 0 {
                return err;
            }
        }
    }
    if (unsafe { (*params).info }) == 0 {
        unsafe {
            (*params).info = (*(*substream).runtime).hw.info;
            (*params).info &= !(SNDRV_PCM_INFO_FIFO_IN_FRAMES
                | (SNDRV_PCM_INFO_DRAIN_TRIGGER as u32));
        }
        if !hw_support_mmap(substream) {
            unsafe {
                (*params).info &= !(SNDRV_PCM_INFO_MMAP | SNDRV_PCM_INFO_MMAP_VALID)
                    as u32;
            }
        }
    }
    err = snd_pcm_ops_ioctl(
        substream,
        SNDRV_PCM_IOCTL1_SYNC_ID as u32,
        params as *mut (),
    );
    if err < 0 {
        return err;
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_refine")]
extern "C" fn snd_pcm_hw_refine(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut err: i32 = 0;
    unsafe {
        (*params).info = 0;
        (*params).fifo_size = 0;
    }
    if (unsafe { (*params).rmask }) & PARAM_MASK_BIT!(SNDRV_PCM_HW_PARAM_SAMPLE_BITS)
        != 0 {
        unsafe {
            (*params).msbits = 0;
        }
    }
    if (unsafe { (*params).rmask }) & PARAM_MASK_BIT!(SNDRV_PCM_HW_PARAM_RATE) != 0 {
        unsafe {
            (*params).rate_num = 0;
            (*params).rate_den = 0;
        }
    }
    err = constrain_mask_params(substream, params);
    if err < 0 {
        return err;
    }
    err = constrain_interval_params(substream, params);
    if err < 0 {
        return err;
    }
    err = constrain_params_by_rules(substream, params);
    if err < 0 {
        return err;
    }
    unsafe {
        (*params).rmask = 0;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_hw_refine_526: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut snd_pcm_hw_params) -> i32>, *mut ()>(
        Some(snd_pcm_hw_refine),
    )
};

fn snd_pcm_hw_refine_user(
    substream: *mut snd_pcm_substream,
    _params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut err: i32 = 0;
    let mut params: *mut snd_pcm_hw_params = unsafe {
        memdup_user(
            _params as *const (),
            core::mem::size_of::<snd_pcm_hw_params>() as u64,
        ) as *mut snd_pcm_hw_params
    };
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(params) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    if IS_ERR(params as *const ()) {
        return PTR_ERR(params as *const ()) as i32;
    }
    err = snd_pcm_hw_refine(substream, params);
    if err < 0 {
        return err;
    }
    err = fixup_unreferenced_params(substream, params);
    if err < 0 {
        return err;
    }
    if copy_to_user(
        _params as *mut (),
        params as *const (),
        core::mem::size_of::<snd_pcm_hw_params>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn period_to_usecs(runtime: *mut snd_pcm_runtime) -> i32 {
    let mut usecs: i32 = 0;
    if (unsafe { (*runtime).rate }) == 0 {
        return -1;
    } // invalid
    // take 75% of period time as the deadline
    usecs = ((750000 / unsafe { (*runtime).rate }) as u64)
        .wrapping_mul(unsafe { (*runtime).period_size }) as i32;
    usecs = (usecs as u64)
        .wrapping_add(
            ((750000 % unsafe { (*runtime).rate }) as u64)
                .wrapping_mul(unsafe { (*runtime).period_size })
                / unsafe { (*runtime).rate as u64 },
        ) as i32;
    usecs
}

/// snd_pcm_set_state - Set the PCM runtime state with stream lock
/// @substream: PCM substream
/// @state: state to set
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_set_state")]
extern "C" fn snd_pcm_set_state(substream: *mut snd_pcm_substream, state: i32) {
    let mut __UNIQUE_ID_guard_527: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_527) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if (unsafe { (*(*substream).runtime).state }) != SNDRV_PCM_STATE_DISCONNECTED {
        __snd_pcm_set_state(unsafe { (*substream).runtime }, state);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_set_state_528: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32)>, *mut ()>(
        Some(snd_pcm_set_state),
    )
};

/// snd_pcm_get_state - Read the PCM runtime state with stream lock
/// @substream: PCM substream
///
/// Return: the current PCM state
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_get_state")]
extern "C" fn snd_pcm_get_state(substream: *mut snd_pcm_substream) -> i32 {
    let mut __UNIQUE_ID_guard_529: __SlateRecord_pcm_h_680 = class_pcm_stream_lock_irqsave_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_529) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    unsafe { (*(*substream).runtime).state }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_get_state_530: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>, *mut ()>(
        Some(snd_pcm_get_state),
    )
};

fn snd_pcm_state_open_or_disconnected(substream: *mut snd_pcm_substream) -> bool {
    let state: i32 = snd_pcm_get_state(substream);
    state == SNDRV_PCM_STATE_OPEN || state == SNDRV_PCM_STATE_DISCONNECTED
}

fn snd_pcm_timer_notify(substream: *mut snd_pcm_substream, event: i32) {
    if !::slate_support::opaque_is_null(unsafe { (*substream).timer }) {
        unsafe {
            snd_timer_notify(
                (*substream).timer,
                event,
                core::ptr::addr_of_mut!((*(*substream).runtime).trigger_tstamp),
            )
        };
    }
}

#[unsafe(no_mangle)]
extern "C" fn snd_pcm_sync_stop(substream: *mut snd_pcm_substream, sync_irq: bool) {
    if !::slate_support::opaque_is_null(unsafe { (*substream).runtime })
        && unsafe { (*(*substream).runtime).stop_operating } {
        unsafe {
            (*(*substream).runtime).stop_operating = false;
        }
        if !::slate_support::opaque_is_null(unsafe { (*substream).ops })
            && (unsafe { (*(*substream).ops).sync_stop }) != None {
            unsafe { (*(*substream).ops).sync_stop.unwrap()(substream) };
        } else {
            if sync_irq && (unsafe { (*(*(*substream).pcm).card).sync_irq }) > 0 {
                unsafe { synchronize_irq((*(*(*substream).pcm).card).sync_irq as u32) };
            }
        }
    }
}

/// snd_pcm_hw_params_choose - choose a configuration defined by @params
/// @pcm: PCM instance
/// @params: the hw_params instance
///
/// Choose one configuration from configuration space defined by @params.
/// The configuration chosen is that obtained fixing in this order:
/// first access, first format, first subformat, min channels,
/// min rate, min period time, max buffer size, min tick time
///
/// Return: Zero if successful, or a negative error code on failure.
fn snd_pcm_hw_params_choose(
    pcm: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut v: *const i32 = core::ptr::null();
    let mut old_mask: snd_mask = snd_mask::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old_mask) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut old_interval: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(old_interval) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let mut changed: i32 = 0;
    v = core::ptr::addr_of!(vars.0) as *const i32;
    while (unsafe { *v }) != -1 {
        // Keep old parameter to trace.
        if trace_hw_mask_param_enabled!() != 0 {
            if hw_is_mask(unsafe { *v }) != 0 {
                old_mask = unsafe { *hw_param_mask(params, *v) };
            }
        }
        if trace_hw_interval_param_enabled!() != 0 {
            if hw_is_interval(unsafe { *v }) != 0 {
                old_interval = unsafe { *hw_param_interval(params, *v) };
            }
        }
        if (unsafe { *v }) != SNDRV_PCM_HW_PARAM_BUFFER_SIZE {
            changed = unsafe {
                snd_pcm_hw_param_first(pcm, params, *v, core::ptr::null_mut::<i32>())
            };
        } else {
            changed = unsafe {
                snd_pcm_hw_param_last(pcm, params, *v, core::ptr::null_mut::<i32>())
            };
        }
        if changed < 0 {
            return changed;
        }
        if changed != 0 {
            // Trace the changed parameter.
            if hw_is_mask(unsafe { *v }) != 0 {}
            if hw_is_interval(unsafe { *v }) != 0 {}
        }
        v = v.wrapping_offset(1 as isize);
    }
    0
}

static vars: __SlateAlign16<[i32; 9]> = __SlateAlign16(
    [0i32, 1i32, 2i32, 10i32, 11i32, 12i32, 17i32, 19i32, -1i32],
);

/// acquire buffer_mutex; if it's in r/w operation, return -EBUSY, otherwise
/// block the further r/w operations
fn snd_pcm_buffer_access_lock(runtime: *mut snd_pcm_runtime) -> i32 {
    if !atomic_dec_unless_positive(
        unsafe { core::ptr::addr_of_mut!((*runtime).buffer_accessing) },
    ) {
        return EBUSY.wrapping_neg();
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*runtime).buffer_mutex)) };
    return 0; // keep buffer_mutex, unlocked by below
}

/// release buffer_mutex and clear r/w access flag
fn snd_pcm_buffer_access_unlock(runtime: *mut snd_pcm_runtime) {
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*runtime).buffer_mutex)) };
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*runtime).buffer_accessing) });
}

/// fill the PCM buffer with the current silence format; called from pcm_oss.c
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_runtime_buffer_set_silence")]
extern "C" fn snd_pcm_runtime_buffer_set_silence(runtime: *mut snd_pcm_runtime) -> i32 {
    let mut err: i32 = 0;
    err = snd_pcm_buffer_access_lock(runtime);
    if err < 0 {
        return err;
    }
    if !::slate_support::opaque_is_null(unsafe { (*runtime).dma_area }) {
        unsafe {
            snd_pcm_format_set_silence(
                (*runtime).format,
                (*runtime).dma_area as *mut (),
                bytes_to_samples(runtime, (*runtime).dma_bytes as i64) as u32,
            )
        };
    }
    snd_pcm_buffer_access_unlock(runtime);
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_runtime_buffer_set_silence_531: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_runtime) -> i32>, *mut ()>(
        Some(snd_pcm_runtime_buffer_set_silence),
    )
};

fn snd_pcm_hw_params(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut err: i32 = 0;
    let mut usecs: i32 = 0;
    let mut bits: u32 = 0;
    let mut frames: u64 = 0;
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    runtime = unsafe { (*substream).runtime };
    err = snd_pcm_buffer_access_lock(runtime);
    if err < 0 {
        return err;
    }
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                match unsafe { (*runtime).state } {
                    0..=2 => {
                        if is_oss_stream!() == 0
                            && atomic_read(
                                unsafe {
                                    core::ptr::addr_of_mut!((*substream).mmap_count)
                                        as *const __SlateRecord_types_h_188
                                },
                            ) != 0 {
                            err = EBADFD.wrapping_neg();
                        }
                    }
                    _ => {
                        err = EBADFD.wrapping_neg();
                    }
                }
            }
            break;
        }
    }
    if err == 0 {
        snd_pcm_sync_stop(substream, true);
        unsafe {
            (*params).rmask = !0;
        }
        err = snd_pcm_hw_refine(substream, params);
        '__slate_break_4: {
            if err >= 0 {
                err = snd_pcm_hw_params_choose(substream, params);
                if err >= 0 {
                    err = fixup_unreferenced_params(substream, params);
                    if err >= 0 {
                        if (unsafe {
                            (*substream).__slate_bits_1.__get_managed_buffer_alloc()
                                as i32
                        }) != 0 {
                            err = unsafe {
                                snd_pcm_lib_malloc_pages(
                                    substream,
                                    params_buffer_bytes(params as *const snd_pcm_hw_params)
                                        as u64,
                                )
                            };
                            if err < 0 {
                                break '__slate_break_4;
                            }
                            unsafe {
                                (*runtime).__slate_bits_1
                                    .__set_buffer_changed((err > 0) as u32)
                            };
                        }
                        if (unsafe { (*(*substream).ops).hw_params }) != None {
                            err = unsafe {
                                (*(*substream).ops).hw_params.unwrap()(substream, params)
                            };
                            if err < 0 {
                                break '__slate_break_4;
                            }
                        }
                        unsafe {
                            (*runtime).access = params_access(
                                params as *const snd_pcm_hw_params,
                            );
                            (*runtime).format = params_format(
                                params as *const snd_pcm_hw_params,
                            );
                            (*runtime).subformat = params_subformat(
                                params as *const snd_pcm_hw_params,
                            );
                            (*runtime).channels = params_channels(
                                params as *const snd_pcm_hw_params,
                            );
                            (*runtime).rate = params_rate(
                                params as *const snd_pcm_hw_params,
                            );
                            (*runtime).period_size = params_period_size(
                                params as *const snd_pcm_hw_params,
                            ) as u64;
                            (*runtime).periods = params_periods(
                                params as *const snd_pcm_hw_params,
                            );
                            (*runtime).buffer_size = params_buffer_size(
                                params as *const snd_pcm_hw_params,
                            ) as u64;
                            (*runtime).info = (*params).info;
                            (*runtime).rate_num = (*params).rate_num;
                            (*runtime).rate_den = (*params).rate_den;
                        }
                        let __t0 = ((unsafe { (*params).info })
                            & (SNDRV_PCM_INFO_NO_PERIOD_WAKEUP as u32) != 0
                            && (unsafe { (*params).flags })
                                & (SNDRV_PCM_HW_PARAMS_NO_PERIOD_WAKEUP as u32) != 0)
                            as u32;
                        unsafe {
                            (*runtime).__slate_bits_0.__set_no_period_wakeup(__t0)
                        };
                        bits = unsafe {
                            snd_pcm_format_physical_width((*runtime).format) as u32
                        };
                        unsafe {
                            (*runtime).sample_bits = bits;
                        }
                        bits = bits.wrapping_mul(unsafe { (*runtime).channels });
                        unsafe {
                            (*runtime).frame_bits = bits;
                        }
                        frames = 1;
                        while bits % 8 != 0 {
                            bits = bits.wrapping_mul(2);
                            frames = frames.wrapping_mul(2);
                        }
                        unsafe {
                            (*runtime).byte_align = (bits / 8) as u64;
                            (*runtime).min_align = frames;
                        }
                        // Default sw params
                        unsafe {
                            (*runtime).tstamp_mode = SNDRV_PCM_TSTAMP_NONE as i32;
                            (*runtime).period_step = 1;
                            (*(*runtime).control).avail_min = (*runtime).period_size;
                            (*runtime).start_threshold = 1;
                            (*runtime).stop_threshold = (*runtime).buffer_size;
                            (*runtime).silence_threshold = 0;
                            (*runtime).silence_size = 0;
                            (*runtime).boundary = (*runtime).buffer_size;
                        }
                        while (unsafe { (*runtime).boundary.wrapping_mul(2) })
                            <= (LONG_MAX as u64)
                                .wrapping_sub(unsafe { (*runtime).buffer_size }) {
                            unsafe {
                                (*runtime).boundary = (*runtime).boundary.wrapping_mul(2);
                            }
                        }
                        // clear the buffer for avoiding possible kernel info leaks
                        if !::slate_support::opaque_is_null(
                            unsafe { (*runtime).dma_area },
                        ) && (unsafe { (*(*substream).ops).copy }) == None {
                            let mut size: u64 = unsafe { (*runtime).dma_bytes };
                            if (unsafe { (*runtime).info })
                                & (SNDRV_PCM_INFO_MMAP as u32) != 0 {
                                size = PAGE_ALIGN!(size);
                            }
                            unsafe {
                                memset((*runtime).dma_area as *mut (), 0i32, size)
                            };
                        }
                        unsafe { snd_pcm_timer_resolution_change(substream) };
                        snd_pcm_set_state(substream, SNDRV_PCM_STATE_SETUP);
                        if unsafe {
                            cpu_latency_qos_request_active(
                                core::ptr::addr_of_mut!((*substream).latency_pm_qos_req),
                            )
                        } {
                            unsafe {
                                cpu_latency_qos_remove_request(
                                    core::ptr::addr_of_mut!((*substream).latency_pm_qos_req),
                                )
                            };
                        }
                        usecs = period_to_usecs(runtime);
                        if usecs >= 0 {
                            unsafe {
                                cpu_latency_qos_add_request(
                                    core::ptr::addr_of_mut!((*substream).latency_pm_qos_req),
                                    usecs,
                                )
                            };
                        }
                        err = 0;
                    }
                }
            }
        }
        if err != 0 {
            // hardware might be unusable from this time,
            // so we force application to retry to set
            // the correct hardware parameter settings
            snd_pcm_set_state(substream, SNDRV_PCM_STATE_OPEN);
            if (unsafe { (*(*substream).ops).hw_free }) != None {
                unsafe { (*(*substream).ops).hw_free.unwrap()(substream) };
            }
            if (unsafe {
                (*substream).__slate_bits_1.__get_managed_buffer_alloc() as i32
            }) != 0 {
                unsafe { snd_pcm_lib_free_pages(substream) };
            }
        }
    }
    snd_pcm_buffer_access_unlock(runtime);
    err
}

fn snd_pcm_hw_params_user(
    substream: *mut snd_pcm_substream,
    _params: *mut snd_pcm_hw_params,
) -> i32 {
    let mut err: i32 = 0;
    let mut params: *mut snd_pcm_hw_params = unsafe {
        memdup_user(
            _params as *const (),
            core::mem::size_of::<snd_pcm_hw_params>() as u64,
        ) as *mut snd_pcm_hw_params
    };
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(params) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    if IS_ERR(params as *const ()) {
        return PTR_ERR(params as *const ()) as i32;
    }
    err = snd_pcm_hw_params(substream, params);
    if err < 0 {
        return err;
    }
    if copy_to_user(
        _params as *mut (),
        params as *const (),
        core::mem::size_of::<snd_pcm_hw_params>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    err
}

fn do_hw_free(substream: *mut snd_pcm_substream) -> i32 {
    let mut result: i32 = 0;
    snd_pcm_sync_stop(substream, true);
    if (unsafe { (*(*substream).ops).hw_free }) != None {
        result = unsafe { (*(*substream).ops).hw_free.unwrap()(substream) };
    }
    if (unsafe { (*substream).__slate_bits_1.__get_managed_buffer_alloc() as i32 })
        != 0 {
        unsafe { snd_pcm_lib_free_pages(substream) };
    }
    result
}

fn snd_pcm_hw_free(substream: *mut snd_pcm_substream) -> i32 {
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut result: i32 = 0;
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    runtime = unsafe { (*substream).runtime };
    result = snd_pcm_buffer_access_lock(runtime);
    if result < 0 {
        return result;
    }
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                match unsafe { (*runtime).state } {
                    1 | 2 => {
                        if atomic_read(
                            unsafe {
                                core::ptr::addr_of_mut!((*substream).mmap_count)
                                    as *const __SlateRecord_types_h_188
                            },
                        ) != 0 {
                            result = EBADFD.wrapping_neg();
                        }
                    }
                    _ => {
                        result = EBADFD.wrapping_neg();
                    }
                }
            }
            break;
        }
    }
    if result == 0 {
        result = do_hw_free(substream);
        snd_pcm_set_state(substream, SNDRV_PCM_STATE_OPEN);
        unsafe {
            cpu_latency_qos_remove_request(
                core::ptr::addr_of_mut!((*substream).latency_pm_qos_req),
            )
        };
    }
    snd_pcm_buffer_access_unlock(runtime);
    result
}

fn snd_pcm_sw_params(
    substream: *mut snd_pcm_substream,
    params: *mut snd_pcm_sw_params,
) -> i32 {
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut err: i32 = 0;
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    runtime = unsafe { (*substream).runtime };
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_OPEN {
                    return EBADFD.wrapping_neg();
                }
            }
            break;
        }
    }
    if (unsafe { (*params).tstamp_mode }) < 0
        || (unsafe { (*params).tstamp_mode }) > (SNDRV_PCM_TSTAMP_LAST as i32) {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*params).proto })
        >= (SNDRV_PROTOCOL_VERSION!(2i32, 0i32, 12i32) as u32)
        && (unsafe { (*params).tstamp_type }) > SNDRV_PCM_TSTAMP_TYPE_LAST {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*params).avail_min }) == 0 {
        return EINVAL.wrapping_neg();
    }
    if unsafe { (*params).silence_size >= (*runtime).boundary } {
        if (unsafe { (*params).silence_threshold }) != 0 {
            return EINVAL.wrapping_neg();
        }
    } else {
        if unsafe { (*params).silence_size > (*params).silence_threshold } {
            return EINVAL.wrapping_neg();
        }
        if unsafe { (*params).silence_threshold > (*runtime).buffer_size } {
            return EINVAL.wrapping_neg();
        }
    }
    err = 0;
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_3 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_3 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_3 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                unsafe {
                    (*runtime).tstamp_mode = (*params).tstamp_mode;
                }
                if (unsafe { (*params).proto })
                    >= (SNDRV_PROTOCOL_VERSION!(2i32, 0i32, 12i32) as u32) {
                    unsafe {
                        (*runtime).tstamp_type = (*params).tstamp_type as i32;
                    }
                }
                unsafe {
                    (*runtime).period_step = (*params).period_step;
                    (*(*runtime).control).avail_min = (*params).avail_min;
                    (*runtime).start_threshold = (*params).start_threshold;
                    (*runtime).stop_threshold = (*params).stop_threshold;
                    (*runtime).silence_threshold = (*params).silence_threshold;
                    (*runtime).silence_size = (*params).silence_size;
                    (*params).boundary = (*runtime).boundary;
                }
                if snd_pcm_running(substream) != 0 {
                    if (unsafe { (*substream).stream })
                        == (SNDRV_PCM_STREAM_PLAYBACK as i32)
                        && (unsafe { (*runtime).silence_size }) > 0 {
                        unsafe { snd_pcm_playback_silence(substream, ULONG_MAX) };
                    }
                    err = unsafe { snd_pcm_update_state(substream, runtime) };
                }
            }
            break;
        }
    }
    err
}

fn snd_pcm_sw_params_user(
    substream: *mut snd_pcm_substream,
    _params: *mut snd_pcm_sw_params,
) -> i32 {
    let mut params: snd_pcm_sw_params = snd_pcm_sw_params::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(params) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 136usize) };
    }
    let mut err: i32 = 0;
    if copy_from_user(
        core::ptr::addr_of_mut!(params) as *mut (),
        _params as *const (),
        core::mem::size_of::<snd_pcm_sw_params>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    err = snd_pcm_sw_params(substream, core::ptr::addr_of_mut!(params));
    if copy_to_user(
        _params as *mut (),
        core::ptr::addr_of_mut!(params) as *const (),
        core::mem::size_of::<snd_pcm_sw_params>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    err
}

fn snd_pcm_calc_delay(substream: *mut snd_pcm_substream) -> u64 {
    let delay: u64 = if (unsafe { (*substream).stream })
        == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        snd_pcm_playback_hw_avail(unsafe { (*substream).runtime }) as u64
    } else {
        snd_pcm_capture_avail(unsafe { (*substream).runtime })
    };
    delay.wrapping_add(unsafe { (*(*substream).runtime).delay as u64 })
}

#[unsafe(no_mangle)]
extern "C" fn snd_pcm_status64(
    substream: *mut snd_pcm_substream,
    status: *mut snd_pcm_status64,
) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut __UNIQUE_ID_guard_536: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_536) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    unsafe {
        snd_pcm_unpack_audio_tstamp_config(
            (*status).audio_tstamp_data,
            core::ptr::addr_of_mut!((*runtime).audio_tstamp_config),
        )
    };
    // backwards compatible behavior
    if (unsafe {
        (*runtime).audio_tstamp_config.__slate_bits_0.__get_type_requested() as i32
    }) == (SNDRV_PCM_AUDIO_TSTAMP_TYPE_COMPAT as i32) {
        if (unsafe { (*runtime).hw.info }) & (SNDRV_PCM_INFO_HAS_WALL_CLOCK as u32)
            != 0 {
            unsafe {
                (*runtime).audio_tstamp_config.__slate_bits_0
                    .__set_type_requested(SNDRV_PCM_AUDIO_TSTAMP_TYPE_LINK)
            };
        } else {
            unsafe {
                (*runtime).audio_tstamp_config.__slate_bits_0
                    .__set_type_requested(SNDRV_PCM_AUDIO_TSTAMP_TYPE_DEFAULT)
            };
        }
        unsafe { (*runtime).audio_tstamp_report.__slate_bits_0.__set_valid(0u32) };
    } else {
        unsafe { (*runtime).audio_tstamp_report.__slate_bits_0.__set_valid(1u32) };
    }
    unsafe {
        (*status).state = (*runtime).state;
        (*status).suspended_state = (*runtime).suspended_state;
    }
    if (unsafe { (*status).state }) == SNDRV_PCM_STATE_OPEN {
        return 0;
    }
    unsafe {
        (*status).trigger_tstamp_sec = (*runtime).trigger_tstamp.tv_sec;
        (*status).trigger_tstamp_nsec = (*runtime).trigger_tstamp.tv_nsec;
    }
    if snd_pcm_running(substream) != 0 {
        unsafe { snd_pcm_update_hw_ptr(substream) };
        if (unsafe { (*runtime).tstamp_mode }) == (SNDRV_PCM_TSTAMP_ENABLE as i32) {
            unsafe {
                (*status).tstamp_sec = (*(*runtime).status).tstamp.tv_sec;
                (*status).tstamp_nsec = (*(*runtime).status).tstamp.tv_nsec;
                (*status).driver_tstamp_sec = (*runtime).driver_tstamp.tv_sec;
                (*status).driver_tstamp_nsec = (*runtime).driver_tstamp.tv_nsec;
                (*status).audio_tstamp_sec = (*(*runtime).status).audio_tstamp.tv_sec;
                (*status).audio_tstamp_nsec = (*(*runtime).status).audio_tstamp.tv_nsec;
            }
            if (unsafe {
                (*runtime).audio_tstamp_report.__slate_bits_0.__get_valid() as i32
            }) == 1 {
                unsafe {
                    snd_pcm_pack_audio_tstamp_report(
                        core::ptr::addr_of_mut!((*status).audio_tstamp_data),
                        core::ptr::addr_of_mut!((*status).audio_tstamp_accuracy),
                        core::ptr::addr_of_mut!((*runtime).audio_tstamp_report)
                            as *const snd_pcm_audio_tstamp_report,
                    )
                };
            } // backwards compatibility, no report provided in COMPAT mode
        }
    } else {
        // get tstamp only in fallback mode and only if enabled
        if (unsafe { (*runtime).tstamp_mode }) == (SNDRV_PCM_TSTAMP_ENABLE as i32) {
            let mut tstamp: timespec64 = timespec64::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(tstamp) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize)
                };
            }
            snd_pcm_gettime(runtime, core::ptr::addr_of_mut!(tstamp));
            unsafe {
                (*status).tstamp_sec = tstamp.tv_sec;
                (*status).tstamp_nsec = tstamp.tv_nsec;
            }
        }
    }
    unsafe {
        (*status).appl_ptr = (*(*runtime).control).appl_ptr;
        (*status).hw_ptr = (*(*runtime).status).hw_ptr;
        (*status).avail = snd_pcm_avail(substream);
        (*status).delay = (if snd_pcm_running(substream) != 0 {
            snd_pcm_calc_delay(substream)
        } else {
            0u64
        }) as i64;
        (*status).avail_max = (*runtime).avail_max;
        (*status).overrange = (*runtime).overrange as u64;
        (*runtime).avail_max = 0;
        (*runtime).overrange = 0;
    }
    0
}

fn snd_pcm_status_user64(
    substream: *mut snd_pcm_substream,
    _status: *mut snd_pcm_status64,
    ext: bool,
) -> i32 {
    let mut status: snd_pcm_status64 = snd_pcm_status64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(status) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 152usize) };
    }
    let mut res: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(status) as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_status64>() as u64,
        )
    };
    // with extension, parameters are read/write,
    // get audio_tstamp_data from user,
    // ignore rest of status structure
    let __v0: bool = if ext {
        let mut __v1: i64;
        might_fault();
        let mut __v2: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t0: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*_status).audio_tstamp_data)
                        as u64 => __t0,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t0 as i32;
        }
        instrument_get_user!(__val_gu);
        status.audio_tstamp_data = __val_gu as u32;
        __v2 = __ret_gu as i64;
        __v1 = __v2;
        __v1 != 0
    } else {
        false
    };
    if __v0 {
        return EFAULT.wrapping_neg();
    }
    res = snd_pcm_status64(substream, core::ptr::addr_of_mut!(status));
    if res < 0 {
        return res;
    }
    if copy_to_user(
        _status as *mut (),
        core::ptr::addr_of_mut!(status) as *const (),
        core::mem::size_of::<snd_pcm_status64>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn snd_pcm_status_user32(
    substream: *mut snd_pcm_substream,
    _status: *mut snd_pcm_status32,
    ext: bool,
) -> i32 {
    let mut __slate_compound_5: snd_pcm_status32 = unsafe { core::mem::zeroed() };
    let mut status64: snd_pcm_status64 = snd_pcm_status64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(status64) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 152usize) };
    }
    let mut status32: snd_pcm_status32 = snd_pcm_status32::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(status32) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 108usize) };
    }
    let mut res: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(status64) as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_status64>() as u64,
        )
    };
    unsafe {
        memset(
            core::ptr::addr_of_mut!(status32) as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_status32>() as u64,
        )
    };
    // with extension, parameters are read/write,
    // get audio_tstamp_data from user,
    // ignore rest of status structure
    let __v0: bool = if ext {
        let mut __v1: i64;
        might_fault();
        let mut __v2: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t0: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*_status).audio_tstamp_data)
                        as u64 => __t0,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t0 as i32;
        }
        instrument_get_user!(__val_gu);
        status64.audio_tstamp_data = __val_gu as u32;
        __v2 = __ret_gu as i64;
        __v1 = __v2;
        __v1 != 0
    } else {
        false
    };
    if __v0 {
        return EFAULT.wrapping_neg();
    }
    res = snd_pcm_status64(substream, core::ptr::addr_of_mut!(status64));
    if res < 0 {
        return res;
    }
    status32 = unsafe {
        *{
            __slate_compound_5 = snd_pcm_status32 {
                state: status64.state,
                trigger_tstamp_sec: status64.trigger_tstamp_sec as i32,
                trigger_tstamp_nsec: status64.trigger_tstamp_nsec as i32,
                tstamp_sec: status64.tstamp_sec as i32,
                tstamp_nsec: status64.tstamp_nsec as i32,
                appl_ptr: status64.appl_ptr as u32,
                hw_ptr: status64.hw_ptr as u32,
                delay: status64.delay as i32,
                avail: status64.avail as u32,
                avail_max: status64.avail_max as u32,
                overrange: status64.overrange as u32,
                suspended_state: status64.suspended_state,
                audio_tstamp_data: status64.audio_tstamp_data,
                audio_tstamp_sec: status64.audio_tstamp_sec as i32,
                audio_tstamp_nsec: status64.audio_tstamp_nsec as i32,
                driver_tstamp_sec: status64.audio_tstamp_sec as i32,
                driver_tstamp_nsec: status64.audio_tstamp_nsec as i32,
                audio_tstamp_accuracy: status64.audio_tstamp_accuracy,
                ..snd_pcm_status32::ZERO
            };
            core::ptr::addr_of_mut!(__slate_compound_5)
        }
    };
    if copy_to_user(
        _status as *mut (),
        core::ptr::addr_of_mut!(status32) as *const (),
        core::mem::size_of::<snd_pcm_status32>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn snd_pcm_channel_info(
    substream: *mut snd_pcm_substream,
    info: *mut snd_pcm_channel_info,
) -> i32 {
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut channel: u32 = 0;
    channel = unsafe { (*info).channel };
    runtime = unsafe { (*substream).runtime };
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_OPEN {
                    return EBADFD.wrapping_neg();
                }
            }
            break;
        }
    }
    if channel >= unsafe { (*runtime).channels } {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        memset(
            info as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_channel_info>() as u64,
        )
    };
    unsafe {
        (*info).channel = channel;
    }
    snd_pcm_ops_ioctl(substream, SNDRV_PCM_IOCTL1_CHANNEL_INFO as u32, info as *mut ())
}

fn snd_pcm_channel_info_user(
    substream: *mut snd_pcm_substream,
    _info: *mut snd_pcm_channel_info,
) -> i32 {
    let mut info: snd_pcm_channel_info = snd_pcm_channel_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut res: i32 = 0;
    if copy_from_user(
        core::ptr::addr_of_mut!(info) as *mut (),
        _info as *const (),
        core::mem::size_of::<snd_pcm_channel_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    res = snd_pcm_channel_info(substream, core::ptr::addr_of_mut!(info));
    if res < 0 {
        return res;
    }
    if copy_to_user(
        _info as *mut (),
        core::ptr::addr_of_mut!(info) as *const (),
        core::mem::size_of::<snd_pcm_channel_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn snd_pcm_trigger_tstamp(substream: *mut snd_pcm_substream) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if ::slate_support::opaque_is_null(unsafe { (*runtime).trigger_master }) {
        return;
    }
    if (unsafe { (*runtime).trigger_master }) == substream {
        if !unsafe { (*runtime).trigger_tstamp_latched } {
            snd_pcm_gettime(
                runtime,
                unsafe { core::ptr::addr_of_mut!((*runtime).trigger_tstamp) },
            );
        }
    } else {
        snd_pcm_trigger_tstamp(unsafe { (*runtime).trigger_master });
        unsafe {
            (*runtime).trigger_tstamp = (*(*(*runtime).trigger_master).runtime).trigger_tstamp;
        }
    }
    unsafe {
        (*runtime).trigger_master = core::ptr::null_mut::<snd_pcm_substream>();
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct action_ops {
    pre_action: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32) -> i32>,
    do_action: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32) -> i32>,
    undo_action: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32)>,
    post_action: Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32)>,
}

impl action_ops {
    const ZERO: Self = Self {
        pre_action: None,
        do_action: None,
        undo_action: None,
        post_action: None,
    };
}

/// this functions is core for handling of linked stream
/// Note: the stream state might be changed also on failure
/// Note2: call with calling stream lock + link lock
fn snd_pcm_action_group(
    ops: *const action_ops,
    substream: *mut snd_pcm_substream,
    state: i32,
    stream_lock: bool,
) -> i32 {
    let mut s: *mut snd_pcm_substream = core::ptr::null_mut::<snd_pcm_substream>();
    let mut s1: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut res: i32 = 0;
    let mut depth: i32 = 1;
    '__slate_break_0: {
        s = unsafe {
            list_first_entry__2!(
                core::ptr::addr_of_mut!((*(*substream).group).substreams)
            )
        };
        while (unsafe {
            list_entry_is_head!(
                s,
                core::ptr::addr_of_mut!((*(*substream).group).substreams),
                link_list
            )
        }) == 0 {
            if s != substream {
                if !stream_lock {
                    unsafe {
                        mutex_lock_nested!(
                            core::ptr::addr_of_mut!((*(*s).runtime).buffer_mutex)
                        );
                    }
                } else {
                    if unsafe { (*(*s).pcm).nonatomic } {
                        unsafe {
                            mutex_lock_nested!(
                                core::ptr::addr_of_mut!((*s).self_group.mutex)
                            );
                        }
                    } else {
                        unsafe {
                            spin_lock_nested!(
                                core::ptr::addr_of_mut!((*s).self_group.lock),
                                depth
                            );
                        }
                    }
                }
                depth = depth.wrapping_add(1);
            }
            res = unsafe { (*ops).pre_action.unwrap()(s, state) };
            if res < 0 {
                break '__slate_break_0;
            }
            s = list_next_entry__3!(s, link_list);
        }
        s = unsafe {
            list_first_entry__2!(
                core::ptr::addr_of_mut!((*(*substream).group).substreams)
            )
        };
        while (unsafe {
            list_entry_is_head!(
                s,
                core::ptr::addr_of_mut!((*(*substream).group).substreams),
                link_list
            )
        }) == 0 {
            res = unsafe { (*ops).do_action.unwrap()(s, state) };
            if res < 0 {
                if (unsafe { (*ops).undo_action }) != None {
                    s1 = unsafe {
                        list_first_entry__2!(
                            core::ptr::addr_of_mut!((*(*substream).group).substreams)
                        )
                    };
                    while (unsafe {
                        list_entry_is_head!(
                            s1,
                            core::ptr::addr_of_mut!((*(*substream).group).substreams),
                            link_list
                        )
                    }) == 0 {
                        if s1 == s {
                            break;
                        } // failed stream
                        unsafe { (*ops).undo_action.unwrap()(s1, state) };
                        s1 = list_next_entry__3!(s1, link_list);
                    }
                }
                s = core::ptr::null_mut::<snd_pcm_substream>(); // unlock all
                break '__slate_break_0;
            }
            s = list_next_entry__3!(s, link_list);
        }
        s = unsafe {
            list_first_entry__2!(
                core::ptr::addr_of_mut!((*(*substream).group).substreams)
            )
        };
        while (unsafe {
            list_entry_is_head!(
                s,
                core::ptr::addr_of_mut!((*(*substream).group).substreams),
                link_list
            )
        }) == 0 {
            unsafe { (*ops).post_action.unwrap()(s, state) };
            s = list_next_entry__3!(s, link_list);
        }
    }
    s1 = unsafe {
        list_first_entry__2!(core::ptr::addr_of_mut!((*(*substream).group).substreams))
    };
    while (unsafe {
        list_entry_is_head!(
            s1,
            core::ptr::addr_of_mut!((*(*substream).group).substreams),
            link_list
        )
    }) == 0 {
        if s1 != substream {
            if !stream_lock {
                unsafe {
                    mutex_unlock(core::ptr::addr_of_mut!((*(*s1).runtime).buffer_mutex))
                };
            } else {
                if unsafe { (*(*s1).pcm).nonatomic } {
                    unsafe {
                        mutex_unlock(core::ptr::addr_of_mut!((*s1).self_group.mutex))
                    };
                } else {
                    spin_unlock(
                        unsafe { core::ptr::addr_of_mut!((*s1).self_group.lock) },
                    );
                }
            }
        }
        if s1 == s {
            break;
        } // end
        s1 = list_next_entry__3!(s1, link_list);
    } // unlock streams
    res
}

/// Note: call with stream lock
fn snd_pcm_action_single(
    ops: *const action_ops,
    substream: *mut snd_pcm_substream,
    state: i32,
) -> i32 {
    let mut res: i32 = 0;
    res = unsafe { (*ops).pre_action.unwrap()(substream, state) };
    if res < 0 {
        return res;
    }
    res = unsafe { (*ops).do_action.unwrap()(substream, state) };
    if res == 0 {
        unsafe { (*ops).post_action.unwrap()(substream, state) };
    } else {
        if (unsafe { (*ops).undo_action }) != None {
            unsafe { (*ops).undo_action.unwrap()(substream, state) };
        }
    }
    res
}

fn snd_pcm_group_assign(
    substream: *mut snd_pcm_substream,
    new_group: *mut snd_pcm_group,
) {
    unsafe {
        (*substream).group = new_group;
    }
    unsafe {
        list_move(
            core::ptr::addr_of_mut!((*substream).link_list),
            core::ptr::addr_of_mut!((*new_group).substreams),
        )
    };
}

/// Unref and unlock the group, but keep the stream lock;
/// when the group becomes empty and no longer referred, destroy itself
fn snd_pcm_group_unref(group: *mut snd_pcm_group, substream: *mut snd_pcm_substream) {
    let mut do_free: bool = false;
    if ::slate_support::opaque_is_null(group) {
        return;
    }
    do_free = refcount_dec_and_test(unsafe { core::ptr::addr_of_mut!((*group).refs) });
    snd_pcm_group_unlock(group, unsafe { (*(*substream).pcm).nonatomic });
    if do_free {
        unsafe { kfree(group as *const ()) };
    }
}

/// Lock the group inside a stream lock and reference it;
/// return the locked group object, or NULL if not linked
fn snd_pcm_stream_group_ref(substream: *mut snd_pcm_substream) -> *mut snd_pcm_group {
    let nonatomic: bool = unsafe { (*(*substream).pcm).nonatomic };
    let mut group: *mut snd_pcm_group = core::ptr::null_mut();
    let mut trylock: bool = false;
    loop {
        if snd_pcm_stream_linked(substream) == 0 {
            return core::ptr::null_mut::<snd_pcm_group>();
        }
        group = unsafe { (*substream).group };
        // block freeing the group object
        refcount_inc(unsafe { core::ptr::addr_of_mut!((*group).refs) });
        trylock = (if nonatomic {
            unsafe { mutex_trylock(core::ptr::addr_of_mut!((*group).mutex)) }
        } else {
            spin_trylock(unsafe { core::ptr::addr_of_mut!((*group).lock) })
        }) != 0;
        if trylock {
            break;
        } // OK
        // re-lock for avoiding ABBA deadlock
        snd_pcm_stream_unlock(substream);
        snd_pcm_group_lock(group, nonatomic);
        snd_pcm_stream_lock(substream);
        // check the group again; the above opens a small race window
        if (unsafe { (*substream).group }) == group {
            break;
        } // OK
        // group changed, try again
        snd_pcm_group_unref(group, substream);
    }
    group
}

/// Note: call with stream lock
fn snd_pcm_action(
    ops: *const action_ops,
    substream: *mut snd_pcm_substream,
    state: i32,
) -> i32 {
    let mut group: *mut snd_pcm_group = core::ptr::null_mut();
    let mut res: i32 = 0;
    group = snd_pcm_stream_group_ref(substream);
    if !::slate_support::opaque_is_null(group) {
        res = snd_pcm_action_group(ops, substream, state, true);
    } else {
        res = snd_pcm_action_single(ops, substream, state);
    }
    snd_pcm_group_unref(group, substream);
    res
}

/// Note: don't use any locks before
fn snd_pcm_action_lock_irq(
    ops: *const action_ops,
    substream: *mut snd_pcm_substream,
    state: i32,
) -> i32 {
    let mut __UNIQUE_ID_guard_538: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_538) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    snd_pcm_action(ops, substream, state)
}

fn snd_pcm_action_nonatomic(
    ops: *const action_ops,
    substream: *mut snd_pcm_substream,
    state: i32,
) -> i32 {
    let mut res: i32 = 0;
    // Guarantee the group members won't change during non-atomic action
    let mut __UNIQUE_ID_guard_539: __SlateRecord_rwsem_h_259 = class_rwsem_read_constructor(
        core::ptr::addr_of_mut!(snd_pcm_link_rwsem),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_539) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rwsem_read_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_540: *mut __SlateRecord_rwsem_h_259 = ((core::ptr::addr_of_mut!(snd_pcm_link_rwsem)
        as u64) as *mut ()) as *mut __SlateRecord_rwsem_h_259;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_540)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_rwsem_read_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    res = snd_pcm_buffer_access_lock(unsafe { (*substream).runtime });
    if res < 0 {
        return res;
    }
    if snd_pcm_stream_linked(substream) != 0 {
        res = snd_pcm_action_group(ops, substream, state, false);
    } else {
        res = snd_pcm_action_single(ops, substream, state);
    }
    snd_pcm_buffer_access_unlock(unsafe { (*substream).runtime });
    res
}

/// start callbacks
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_start")]
extern "C" fn snd_pcm_pre_start(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) != SNDRV_PCM_STATE_PREPARED {
        return EBADFD.wrapping_neg();
    }
    if atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*runtime).buffer_accessing)
                as *const __SlateRecord_types_h_188
        },
    ) < 0 {
        return EBADFD.wrapping_neg();
    } // during hw_params, hw_free or prepare
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32)
        && snd_pcm_playback_data(substream) == 0 {
        return EPIPE.wrapping_neg();
    }
    unsafe {
        (*runtime).trigger_tstamp_latched = false;
        (*runtime).trigger_master = substream;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_start")]
extern "C" fn snd_pcm_do_start(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let mut err: i32 = 0;
    if (unsafe { (*(*substream).runtime).trigger_master }) != substream {
        return 0;
    }
    err = unsafe {
        (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_START)
    };
    // XRUN happened during the start
    if err == EPIPE.wrapping_neg() {
        __snd_pcm_set_state(unsafe { (*substream).runtime }, SNDRV_PCM_STATE_XRUN);
    }
    err
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_undo_start")]
extern "C" fn snd_pcm_undo_start(substream: *mut snd_pcm_substream, state: i32) {
    if (unsafe { (*(*substream).runtime).trigger_master }) == substream {
        unsafe {
            (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_STOP)
        };
        unsafe {
            (*(*substream).runtime).stop_operating = true;
        }
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_start")]
extern "C" fn snd_pcm_post_start(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    snd_pcm_trigger_tstamp(substream);
    unsafe {
        (*runtime).hw_ptr_jiffies = core::ptr::read_volatile(
            core::ptr::addr_of!(jiffies),
        );
        (*runtime).hw_ptr_buffer_jiffies = (*runtime).buffer_size.wrapping_mul(HZ as u64)
            / ((*runtime).rate as u64);
    }
    __snd_pcm_set_state(runtime, state);
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32)
        && (unsafe { (*runtime).silence_size }) > 0 {
        unsafe { snd_pcm_playback_silence(substream, ULONG_MAX) };
    }
    snd_pcm_timer_notify(substream, SNDRV_TIMER_EVENT_MSTART as i32);
}

static snd_pcm_action_start: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_start),
        do_action: Some(snd_pcm_do_start),
        undo_action: Some(snd_pcm_undo_start),
        post_action: Some(snd_pcm_post_start),
    },
);

/// snd_pcm_start - start all linked streams
/// @substream: the PCM substream instance
///
/// Return: Zero if successful, or a negative error code.
/// The stream lock must be acquired before calling this function.
#[unsafe(no_mangle)]
extern "C" fn snd_pcm_start(substream: *mut snd_pcm_substream) -> i32 {
    snd_pcm_action(
        core::ptr::addr_of!(snd_pcm_action_start.0),
        substream,
        SNDRV_PCM_STATE_RUNNING,
    )
}

/// take the stream lock and start the streams
fn snd_pcm_start_lock_irq(substream: *mut snd_pcm_substream) -> i32 {
    snd_pcm_action_lock_irq(
        core::ptr::addr_of!(snd_pcm_action_start.0),
        substream,
        SNDRV_PCM_STATE_RUNNING,
    )
}

/// stop callbacks
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_stop")]
extern "C" fn snd_pcm_pre_stop(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_OPEN {
        return EBADFD.wrapping_neg();
    }
    unsafe {
        (*runtime).trigger_master = substream;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_stop")]
extern "C" fn snd_pcm_do_stop(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    if (unsafe { (*(*substream).runtime).trigger_master }) == substream
        && snd_pcm_running(substream) != 0 {
        unsafe {
            (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_STOP)
        };
        unsafe {
            (*(*substream).runtime).stop_operating = true;
        }
    }
    return 0; // unconditionally stop all substreams
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_stop")]
extern "C" fn snd_pcm_post_stop(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) != state {
        snd_pcm_trigger_tstamp(substream);
        __snd_pcm_set_state(runtime, state);
        snd_pcm_timer_notify(substream, SNDRV_TIMER_EVENT_MSTOP as i32);
    }
    unsafe {
        wake_up!(core::ptr::addr_of_mut!((*runtime).sleep));
        wake_up!(core::ptr::addr_of_mut!((*runtime).tsleep));
    }
}

static snd_pcm_action_stop: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_stop),
        do_action: Some(snd_pcm_do_stop),
        post_action: Some(snd_pcm_post_stop),
        ..action_ops::ZERO
    },
);

/// snd_pcm_stop - try to stop all running streams in the substream group
/// @substream: the PCM substream instance
/// @state: PCM state after stopping the stream
///
/// The state of each stream is then changed to the given state unconditionally.
///
/// Return: Zero if successful, or a negative error code.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stop")]
extern "C" fn snd_pcm_stop(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    snd_pcm_action(core::ptr::addr_of!(snd_pcm_action_stop.0), substream, state)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stop_541: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, i32) -> i32>, *mut ()>(
        Some(snd_pcm_stop),
    )
};

/// snd_pcm_drain_done - stop the DMA only when the given stream is playback
/// @substream: the PCM substream
///
/// After stopping, the state is changed to SETUP.
/// Unlike snd_pcm_stop(), this affects only the given stream.
///
/// Return: Zero if successful, or a negative error code.
#[unsafe(no_mangle)]
extern "C" fn snd_pcm_drain_done(substream: *mut snd_pcm_substream) -> i32 {
    snd_pcm_action_single(
        core::ptr::addr_of!(snd_pcm_action_stop.0),
        substream,
        SNDRV_PCM_STATE_SETUP,
    )
}

/// snd_pcm_stop_xrun - stop the running streams as XRUN
/// @substream: the PCM substream instance
///
/// This stops the given running substream (and all linked substreams) as XRUN.
/// Unlike snd_pcm_stop(), this function takes the substream lock by itself.
///
/// Return: Zero if successful, or a negative error code.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_stop_xrun")]
extern "C" fn snd_pcm_stop_xrun(substream: *mut snd_pcm_substream) -> i32 {
    let mut __UNIQUE_ID_guard_542: __SlateRecord_pcm_h_680 = class_pcm_stream_lock_irqsave_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_542) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if !::slate_support::opaque_is_null(unsafe { (*substream).runtime })
        && snd_pcm_running(substream) != 0 {
        unsafe { __snd_pcm_xrun(substream) };
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_stop_xrun_543: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream) -> i32>, *mut ()>(
        Some(snd_pcm_stop_xrun),
    )
};

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_pause")]
extern "C" fn snd_pcm_pre_pause(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).info }) & (SNDRV_PCM_INFO_PAUSE as u32) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if pause_pushed!(state) {
        if (unsafe { (*runtime).state }) != SNDRV_PCM_STATE_RUNNING {
            return EBADFD.wrapping_neg();
        }
    } else {
        if (unsafe { (*runtime).state }) != SNDRV_PCM_STATE_PAUSED {
            return EBADFD.wrapping_neg();
        }
    }
    unsafe {
        (*runtime).trigger_master = substream;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_pause")]
extern "C" fn snd_pcm_do_pause(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    if (unsafe { (*(*substream).runtime).trigger_master }) != substream {
        return 0;
    }
    // The jiffies check in snd_pcm_update_hw_ptr*() is done by
    // a delta between the current jiffies, this gives a large enough
    // delta, effectively to skip the check once.
    unsafe {
        (*(*substream).runtime).hw_ptr_jiffies = core::ptr::read_volatile(
                core::ptr::addr_of!(jiffies),
            )
            .wrapping_sub(HZ.wrapping_mul(1000) as u64);
    }
    unsafe {
        (*(*substream).ops).trigger
            .unwrap()(
            substream,
            if pause_pushed!(state) {
                SNDRV_PCM_TRIGGER_PAUSE_PUSH
            } else {
                SNDRV_PCM_TRIGGER_PAUSE_RELEASE
            },
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_undo_pause")]
extern "C" fn snd_pcm_undo_pause(substream: *mut snd_pcm_substream, state: i32) {
    if (unsafe { (*(*substream).runtime).trigger_master }) == substream {
        unsafe {
            (*(*substream).ops).trigger
                .unwrap()(
                substream,
                if pause_pushed!(state) {
                    SNDRV_PCM_TRIGGER_PAUSE_RELEASE
                } else {
                    SNDRV_PCM_TRIGGER_PAUSE_PUSH
                },
            )
        };
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_pause")]
extern "C" fn snd_pcm_post_pause(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    snd_pcm_trigger_tstamp(substream);
    if pause_pushed!(state) {
        __snd_pcm_set_state(runtime, SNDRV_PCM_STATE_PAUSED);
        snd_pcm_timer_notify(substream, SNDRV_TIMER_EVENT_MPAUSE as i32);
        unsafe {
            wake_up!(core::ptr::addr_of_mut!((*runtime).sleep));
            wake_up!(core::ptr::addr_of_mut!((*runtime).tsleep));
        }
    } else {
        __snd_pcm_set_state(runtime, SNDRV_PCM_STATE_RUNNING);
        snd_pcm_timer_notify(substream, SNDRV_TIMER_EVENT_MCONTINUE as i32);
    }
}

static snd_pcm_action_pause: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_pause),
        do_action: Some(snd_pcm_do_pause),
        undo_action: Some(snd_pcm_undo_pause),
        post_action: Some(snd_pcm_post_pause),
    },
);

/// Push/release the pause for all linked streams.
fn snd_pcm_pause(substream: *mut snd_pcm_substream, push: bool) -> i32 {
    snd_pcm_action(core::ptr::addr_of!(snd_pcm_action_pause.0), substream, push as i32)
}

fn snd_pcm_pause_lock_irq(substream: *mut snd_pcm_substream, push: bool) -> i32 {
    snd_pcm_action_lock_irq(
        core::ptr::addr_of!(snd_pcm_action_pause.0),
        substream,
        push as i32,
    )
}

// suspend callback: state argument ignored
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_suspend")]
extern "C" fn snd_pcm_pre_suspend(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    match unsafe { (*runtime).state } {
        7 => {
            return EBUSY.wrapping_neg();
            // unresumable PCM state; return -EBUSY for skipping suspend
        }
        0 | 1 | 8 => {
            return EBUSY.wrapping_neg();
        }
        _ => {}
    }
    unsafe {
        (*runtime).trigger_master = substream;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_suspend")]
extern "C" fn snd_pcm_do_suspend(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).trigger_master }) != substream {
        return 0;
    }
    if snd_pcm_running(substream) == 0 {
        return 0;
    }
    unsafe {
        (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_SUSPEND)
    };
    unsafe {
        (*runtime).stop_operating = true;
    }
    return 0; // suspend unconditionally
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_suspend")]
extern "C" fn snd_pcm_post_suspend(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    snd_pcm_trigger_tstamp(substream);
    unsafe {
        (*runtime).suspended_state = (*runtime).state;
        (*(*runtime).status).suspended_state = (*runtime).suspended_state;
    }
    __snd_pcm_set_state(runtime, SNDRV_PCM_STATE_SUSPENDED);
    snd_pcm_timer_notify(substream, SNDRV_TIMER_EVENT_MSUSPEND as i32);
    unsafe {
        wake_up!(core::ptr::addr_of_mut!((*runtime).sleep));
        wake_up!(core::ptr::addr_of_mut!((*runtime).tsleep));
    }
}

static snd_pcm_action_suspend: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_suspend),
        do_action: Some(snd_pcm_do_suspend),
        post_action: Some(snd_pcm_post_suspend),
        ..action_ops::ZERO
    },
);

/// snd_pcm_suspend - trigger SUSPEND to all linked streams
/// @substream: the PCM substream
///
/// After this call, all streams are changed to SUSPENDED state.
///
/// Return: Zero if successful, or a negative error code.
fn snd_pcm_suspend(substream: *mut snd_pcm_substream) -> i32 {
    let mut __UNIQUE_ID_guard_544: __SlateRecord_pcm_h_680 = class_pcm_stream_lock_irqsave_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_544) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    snd_pcm_action(
        core::ptr::addr_of!(snd_pcm_action_suspend.0),
        substream,
        ACTION_ARG_IGNORE,
    )
}

/// snd_pcm_suspend_all - trigger SUSPEND to all substreams in the given pcm
/// @pcm: the PCM instance
///
/// Takes and releases pcm->open_mutex to serialize against
/// concurrent open/close while walking the substreams.
///
/// After this call, all streams are changed to SUSPENDED state.
///
/// Return: Zero if successful (or @pcm is %NULL), or a negative error code.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_suspend_all")]
extern "C" fn snd_pcm_suspend_all(pcm: *mut snd_pcm) -> i32 {
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(pcm) {
        return 0;
    }
    let mut __UNIQUE_ID_guard_545: __SlateRecord_mutex_h_253 = class_mutex_constructor(
        unsafe { core::ptr::addr_of_mut!((*pcm).open_mutex) },
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_545) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mutex_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_546: *mut __SlateRecord_mutex_h_253 = unsafe {
        ((core::ptr::addr_of_mut!((*pcm).open_mutex) as u64) as *mut ())
            as *mut __SlateRecord_mutex_h_253
    };
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_546)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    for stream in 0i32..2i32 {
        substream = unsafe {
            (*(*pcm).streams.as_mut_ptr().wrapping_offset(stream as isize)).substream
        };
        while !::slate_support::opaque_is_null(substream) {
            if !::slate_support::opaque_is_null(unsafe { (*substream).runtime }) {
                // Skip BE dai link PCM's that are internal and may
                // not have their substream ops set.
                if !::slate_support::opaque_is_null(unsafe { (*substream).ops }) {
                    err = snd_pcm_suspend(substream);
                    if err < 0 && err != EBUSY.wrapping_neg() {
                        return err;
                    }
                }
            }
            substream = unsafe { (*substream).next };
        }
    }
    for stream in 0i32..2i32 {
        substream = unsafe {
            (*(*pcm).streams.as_mut_ptr().wrapping_offset(stream as isize)).substream
        };
        while !::slate_support::opaque_is_null(substream) {
            snd_pcm_sync_stop(substream, false);
            substream = unsafe { (*substream).next };
        }
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_suspend_all_547: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm) -> i32>, *mut ()>(
        Some(snd_pcm_suspend_all),
    )
};

// resume callbacks: state argument ignored
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_resume")]
extern "C" fn snd_pcm_pre_resume(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) != SNDRV_PCM_STATE_SUSPENDED {
        return EBADFD.wrapping_neg();
    }
    if (unsafe { (*runtime).info }) & (SNDRV_PCM_INFO_RESUME as u32) == 0 {
        return ENOSYS.wrapping_neg();
    }
    unsafe {
        (*runtime).trigger_master = substream;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_resume")]
extern "C" fn snd_pcm_do_resume(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).trigger_master }) != substream {
        return 0;
    }
    // DMA not running previously?
    if (unsafe { (*runtime).suspended_state }) != SNDRV_PCM_STATE_RUNNING
        && ((unsafe { (*runtime).suspended_state }) != SNDRV_PCM_STATE_DRAINING
            || (unsafe { (*substream).stream }) != (SNDRV_PCM_STREAM_PLAYBACK as i32)) {
        return 0;
    }
    unsafe { (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_RESUME) }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_undo_resume")]
extern "C" fn snd_pcm_undo_resume(substream: *mut snd_pcm_substream, state: i32) {
    if (unsafe { (*(*substream).runtime).trigger_master }) == substream
        && snd_pcm_running(substream) != 0 {
        unsafe {
            (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_SUSPEND)
        };
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_resume")]
extern "C" fn snd_pcm_post_resume(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    snd_pcm_trigger_tstamp(substream);
    __snd_pcm_set_state(runtime, unsafe { (*runtime).suspended_state });
    snd_pcm_timer_notify(substream, SNDRV_TIMER_EVENT_MRESUME as i32);
}

static snd_pcm_action_resume: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_resume),
        do_action: Some(snd_pcm_do_resume),
        undo_action: Some(snd_pcm_undo_resume),
        post_action: Some(snd_pcm_post_resume),
    },
);

fn snd_pcm_resume(substream: *mut snd_pcm_substream) -> i32 {
    snd_pcm_action_lock_irq(
        core::ptr::addr_of!(snd_pcm_action_resume.0),
        substream,
        ACTION_ARG_IGNORE,
    )
}

/// xrun ioctl
///
/// Change the RUNNING stream(s) to XRUN state.
fn snd_pcm_xrun(substream: *mut snd_pcm_substream) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut __UNIQUE_ID_guard_548: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_548) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    match unsafe { (*runtime).state } {
        4 => {
            return 0; // already there
        }
        3 => {
            unsafe { __snd_pcm_xrun(substream) };
            return 0;
        }
        _ => {
            return EBADFD.wrapping_neg();
        }
    }
    unsafe { core::mem::zeroed() }
}

/// reset ioctl
///
/// reset callbacks:  state argument ignored
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_reset")]
extern "C" fn snd_pcm_pre_reset(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    match unsafe { (*runtime).state } {
        2 | 3 | 6 | 7 => {
            return 0;
        }
        _ => {
            return EBADFD.wrapping_neg();
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_reset")]
extern "C" fn snd_pcm_do_reset(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let err: i32 = snd_pcm_ops_ioctl(
        substream,
        SNDRV_PCM_IOCTL1_RESET as u32,
        core::ptr::null_mut::<()>(),
    );
    if err < 0 {
        return err;
    }
    let mut __UNIQUE_ID_guard_549: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_549) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    unsafe {
        (*runtime).hw_ptr_base = 0;
        (*runtime).hw_ptr_interrupt = (*(*runtime).status).hw_ptr
            .wrapping_sub((*(*runtime).status).hw_ptr % (*runtime).period_size);
        (*runtime).silence_start = (*(*runtime).status).hw_ptr;
        (*runtime).silence_filled = 0;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_reset")]
extern "C" fn snd_pcm_post_reset(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut __UNIQUE_ID_guard_550: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_550) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    unsafe {
        (*(*runtime).control).appl_ptr = (*(*runtime).status).hw_ptr;
    }
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32)
        && (unsafe { (*runtime).silence_size }) > 0 {
        unsafe { snd_pcm_playback_silence(substream, ULONG_MAX) };
    }
}

static snd_pcm_action_reset: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_reset),
        do_action: Some(snd_pcm_do_reset),
        post_action: Some(snd_pcm_post_reset),
        ..action_ops::ZERO
    },
);

fn snd_pcm_reset(substream: *mut snd_pcm_substream) -> i32 {
    snd_pcm_action_nonatomic(
        core::ptr::addr_of!(snd_pcm_action_reset.0),
        substream,
        ACTION_ARG_IGNORE,
    )
}

/// prepare ioctl
///
/// pass f_flags as state argument
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_prepare")]
extern "C" fn snd_pcm_pre_prepare(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let cur_state: i32 = snd_pcm_get_state(substream);
    let f_flags: i32 = state;
    if cur_state == SNDRV_PCM_STATE_OPEN || cur_state == SNDRV_PCM_STATE_DISCONNECTED {
        return EBADFD.wrapping_neg();
    }
    if cur_state == SNDRV_PCM_STATE_RUNNING
        || cur_state == SNDRV_PCM_STATE_DRAINING
            && (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        return EBUSY.wrapping_neg();
    }
    unsafe {
        (*substream).f_flags = f_flags as u32;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_prepare")]
extern "C" fn snd_pcm_do_prepare(substream: *mut snd_pcm_substream, state: i32) -> i32 {
    let mut err: i32 = 0;
    snd_pcm_sync_stop(substream, true);
    err = unsafe { (*(*substream).ops).prepare.unwrap()(substream) };
    if err < 0 {
        return err;
    }
    snd_pcm_do_reset(substream, state)
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_prepare")]
extern "C" fn snd_pcm_post_prepare(substream: *mut snd_pcm_substream, state: i32) {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    unsafe {
        (*(*runtime).control).appl_ptr = (*(*runtime).status).hw_ptr;
    }
    snd_pcm_set_state(substream, SNDRV_PCM_STATE_PREPARED);
}

static snd_pcm_action_prepare: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_prepare),
        do_action: Some(snd_pcm_do_prepare),
        post_action: Some(snd_pcm_post_prepare),
        ..action_ops::ZERO
    },
);

/// snd_pcm_prepare - prepare the PCM substream to be triggerable
/// @substream: the PCM substream instance
/// @file: file to refer f_flags
///
/// Return: Zero if successful, or a negative error code.
fn snd_pcm_prepare(substream: *mut snd_pcm_substream, file: *mut file) -> i32 {
    let f_flags: i32 = if !::slate_support::opaque_is_null(file) {
        unsafe { (*file).f_flags as i32 }
    } else {
        unsafe { (*substream).f_flags as i32 }
    };
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                match unsafe { (*(*substream).runtime).state } {
                    6 => {
                        snd_pcm_pause(substream, false);
                        snd_pcm_stop(substream, SNDRV_PCM_STATE_SETUP);
                    }
                    7 => {
                        snd_pcm_stop(substream, SNDRV_PCM_STATE_SETUP);
                    }
                    _ => {}
                }
            }
            break;
        }
    }
    snd_pcm_action_nonatomic(
        core::ptr::addr_of!(snd_pcm_action_prepare.0),
        substream,
        f_flags as i32,
    )
}

// drain ioctl
/// drain init callbacks: state argument ignored
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_pre_drain_init")]
extern "C" fn snd_pcm_pre_drain_init(
    substream: *mut snd_pcm_substream,
    state: i32,
) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    match unsafe { (*runtime).state } {
        0 | 7 | 8 => {
            return EBADFD.wrapping_neg();
        }
        _ => {}
    }
    unsafe {
        (*runtime).trigger_master = substream;
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_do_drain_init")]
extern "C" fn snd_pcm_do_drain_init(
    substream: *mut snd_pcm_substream,
    state: i32,
) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        match unsafe { (*runtime).state } {
            2 => {
                if snd_pcm_playback_empty(substream) == 0 {
                    snd_pcm_do_start(substream, SNDRV_PCM_STATE_DRAINING);
                    snd_pcm_post_start(substream, SNDRV_PCM_STATE_DRAINING);
                } else {
                    __snd_pcm_set_state(runtime, SNDRV_PCM_STATE_SETUP);
                } // start playback stream if possible
            }
            3 => {
                __snd_pcm_set_state(runtime, SNDRV_PCM_STATE_DRAINING);
            }
            4 => {
                __snd_pcm_set_state(runtime, SNDRV_PCM_STATE_SETUP);
            }
            _ => {}
        }
    } else {
        // stop running stream
        if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_RUNNING {
            let mut new_state: i32 = 0;
            new_state = if snd_pcm_capture_avail(runtime) > 0 {
                SNDRV_PCM_STATE_DRAINING
            } else {
                SNDRV_PCM_STATE_SETUP
            };
            snd_pcm_do_stop(substream, new_state);
            snd_pcm_post_stop(substream, new_state);
        }
    }
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_DRAINING
        && (unsafe { (*runtime).trigger_master }) == substream
        && (unsafe { (*runtime).hw.info }) & (SNDRV_PCM_INFO_DRAIN_TRIGGER as u32) != 0 {
        return unsafe {
            (*(*substream).ops).trigger.unwrap()(substream, SNDRV_PCM_TRIGGER_DRAIN)
        };
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_post_drain_init")]
extern "C" fn snd_pcm_post_drain_init(substream: *mut snd_pcm_substream, state: i32) {}

static snd_pcm_action_drain_init: __SlateConst<action_ops> = __SlateConst(
    action_ops {
        pre_action: Some(snd_pcm_pre_drain_init),
        do_action: Some(snd_pcm_do_drain_init),
        post_action: Some(snd_pcm_post_drain_init),
        ..action_ops::ZERO
    },
);

// Drain the stream(s).
// When the substream is linked, sync until the draining of all playback streams
// is finished.
// After this call, all streams are supposed to be either SETUP or DRAINING
// (capture only) state.
fn snd_pcm_drain(substream: *mut snd_pcm_substream, file: *mut file) -> i32 {
    let mut card: *mut snd_card = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut s: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut group: *mut snd_pcm_group = core::ptr::null_mut();
    let mut wait: wait_queue_entry = wait_queue_entry::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(wait) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    let mut result: i32 = 0;
    let mut nonblock: bool = false;
    card = unsafe { (*(*substream).pcm).card };
    runtime = unsafe { (*substream).runtime };
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_OPEN {
        return EBADFD.wrapping_neg();
    }
    if !::slate_support::opaque_is_null(file) {
        if (unsafe { (*file).f_flags }) & (O_NONBLOCK as u32) != 0 {
            nonblock = true;
        }
    } else {
        if (unsafe { (*substream).f_flags }) & (O_NONBLOCK as u32) != 0 {
            nonblock = true;
        }
    }
    snd_pcm_stream_lock_irq(substream);
    // resume pause
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_PAUSED {
        snd_pcm_pause(substream, false);
    }
    // pre-start/stop - all running streams are changed to DRAINING state
    result = snd_pcm_action(
        core::ptr::addr_of!(snd_pcm_action_drain_init.0),
        substream,
        ACTION_ARG_IGNORE,
    );
    if result >= 0 {
        // in non-blocking, we don't wait in ioctl but let caller poll
        if nonblock {
            result = EAGAIN.wrapping_neg();
        } else {
            loop {
                let mut tout: i64 = 0;
                let mut to_check: *mut snd_pcm_runtime = core::ptr::null_mut();
                let mut drain_rate: u32 = 0;
                let mut drain_bufsz: u64 = 0;
                let mut drain_no_period_wakeup: bool = false;
                if signal_pending(get_current()) != 0 {
                    result = ERESTARTSYS.wrapping_neg();
                    break;
                }
                // find a substream to drain
                to_check = core::ptr::null_mut::<snd_pcm_runtime>();
                group = snd_pcm_stream_group_ref(substream);
                s = unsafe {
                    list_first_entry__2!(
                        core::ptr::addr_of_mut!((*(*substream).group).substreams)
                    )
                };
                while (unsafe {
                    list_entry_is_head!(
                        s,
                        core::ptr::addr_of_mut!((*(*substream).group).substreams),
                        link_list
                    )
                }) == 0 {
                    if (unsafe { (*s).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
                        runtime = unsafe { (*s).runtime };
                        if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_DRAINING {
                            to_check = runtime;
                            break;
                        }
                    }
                    s = list_next_entry__3!(s, link_list);
                }
                snd_pcm_group_unref(group, substream);
                if ::slate_support::opaque_is_null(to_check) {
                    break;
                } // all drained
                // Cache the runtime fields needed after unlock.
                // A concurrent close() on the linked stream may free
                // its runtime via snd_pcm_detach_substream() once we
                // release the stream lock below.
                drain_no_period_wakeup = (unsafe {
                    (*to_check).__slate_bits_0.__get_no_period_wakeup() as i32
                }) != 0;
                drain_rate = unsafe { (*to_check).rate };
                drain_bufsz = unsafe { (*to_check).buffer_size };
                unsafe { init_wait_entry(core::ptr::addr_of_mut!(wait), 0i32) };
                unsafe {
                    prepare_to_wait(
                        core::ptr::addr_of_mut!((*to_check).sleep),
                        core::ptr::addr_of_mut!(wait),
                        TASK_INTERRUPTIBLE,
                    )
                };
                snd_pcm_stream_unlock_irq(substream);
                if drain_no_period_wakeup {
                    tout = MAX_SCHEDULE_TIMEOUT;
                } else {
                    tout = 100;
                    if drain_rate != 0 {
                        let t: i64 = (drain_bufsz.wrapping_mul(1100)
                            / (drain_rate as u64)) as i64;
                        let mut __v4: i64;
                        let __UNIQUE_ID_x__552: i64 = t;
                        let __UNIQUE_ID_y__553: i64 = tout;
                        if __types_ok__4!(__UNIQUE_ID_x__552, __UNIQUE_ID_y__553) == 0 {
                            unsafe { __compiletime_assert_554() };
                            unsafe { core::hint::unreachable_unchecked() };
                        }
                        __v4 = if __UNIQUE_ID_x__552 > __UNIQUE_ID_y__553 {
                            __UNIQUE_ID_x__552
                        } else {
                            __UNIQUE_ID_y__553
                        };
                        tout = __v4;
                    }
                    tout = msecs_to_jiffies(tout as u32) as i64;
                }
                tout = unsafe { schedule_timeout(tout) };
                snd_pcm_stream_lock_irq(substream);
                group = snd_pcm_stream_group_ref(substream);
                s = unsafe {
                    list_first_entry__2!(
                        core::ptr::addr_of_mut!((*(*substream).group).substreams)
                    )
                };
                while (unsafe {
                    list_entry_is_head!(
                        s,
                        core::ptr::addr_of_mut!((*(*substream).group).substreams),
                        link_list
                    )
                }) == 0 {
                    if (unsafe { (*s).runtime }) == to_check {
                        unsafe {
                            finish_wait(
                                core::ptr::addr_of_mut!((*to_check).sleep),
                                core::ptr::addr_of_mut!(wait),
                            )
                        };
                        break;
                    }
                    s = list_next_entry__3!(s, link_list);
                }
                snd_pcm_group_unref(group, substream);
                if (unsafe { (*card).shutdown }) != 0 {
                    result = ENODEV.wrapping_neg();
                    break;
                }
                if tout == 0 {
                    if (unsafe { (*(*substream).runtime).state })
                        == SNDRV_PCM_STATE_SUSPENDED {
                        result = ESTRPIPE.wrapping_neg();
                    } else {
                        unsafe {
                            dev_dbg__2!(
                                (*(*(*substream).pcm).card).dev,
                                c"playback drain timeout (DMA or IRQ trouble?)\n".as_ptr()
                                    as *mut u8
                            );
                        }
                        snd_pcm_stop(substream, SNDRV_PCM_STATE_SETUP);
                        result = EIO.wrapping_neg();
                    }
                    break;
                }
            }
        }
    }
    snd_pcm_stream_unlock_irq(substream);
    result
}

/// drop ioctl
///
/// Immediately put all linked substreams into SETUP state.
fn snd_pcm_drop(substream: *mut snd_pcm_substream) -> i32 {
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let result: i32 = 0;
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_OPEN
        || (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_DISCONNECTED {
        return EBADFD.wrapping_neg();
    }
    let mut __UNIQUE_ID_guard_555: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_555) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    // resume pause
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_PAUSED {
        snd_pcm_pause(substream, false);
    }
    snd_pcm_stop(substream, SNDRV_PCM_STATE_SETUP);
    // runtime->control->appl_ptr = runtime->status->hw_ptr;
    result
}

fn is_pcm_file(file: *mut file) -> bool {
    let inode: *mut inode = file_inode(file as *const file);
    let mut pcm: *mut snd_pcm = core::ptr::null_mut();
    let mut minor: u32 = 0;
    if !unsafe { S_ISCHR!((*inode).i_mode) }
        || imajor(inode as *const inode) != unsafe { snd_major as u32 } {
        return false;
    }
    minor = iminor(inode as *const inode);
    pcm = unsafe {
        snd_lookup_minor_data(minor, SNDRV_DEVICE_TYPE_PCM_PLAYBACK) as *mut snd_pcm
    };
    if ::slate_support::opaque_is_null(pcm) {
        pcm = unsafe {
            snd_lookup_minor_data(minor, SNDRV_DEVICE_TYPE_PCM_CAPTURE) as *mut snd_pcm
        };
    }
    if ::slate_support::opaque_is_null(pcm) {
        return false;
    }
    snd_card_unref(unsafe { (*pcm).card });
    true
}

/// PCM link handling
fn snd_pcm_link(substream: *mut snd_pcm_substream, fd: i32) -> i32 {
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream1: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut target_group: *mut snd_pcm_group = core::ptr::null_mut();
    let nonatomic: bool = unsafe { (*(*substream).pcm).nonatomic };
    let mut f: fd = class_fd_constructor(fd);
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(f) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_fd_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    if fd_empty(f) {
        return EBADFD.wrapping_neg();
    }
    if !is_pcm_file(fd_file!(f)) {
        return EBADFD.wrapping_neg();
    }
    pcm_file = unsafe { (*fd_file!(f)).private_data as *mut snd_pcm_file };
    substream1 = unsafe { (*pcm_file).substream };
    if substream == substream1 {
        return EINVAL.wrapping_neg();
    }
    let mut group: *mut snd_pcm_group = core::ptr::null_mut();
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(group) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __v2: *mut snd_pcm_group;
    let __obj_size: u64 = size_mul(core::mem::size_of::<snd_pcm_group>() as u64, 1u64);
    let mut __v3: *mut ();
    let mut __v4: *mut ();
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
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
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
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
                }
            },
        );
    }
    __v4 = _res;
    __v3 = __v4;
    __v2 = __v3 as *mut snd_pcm_group;
    group = __v2;
    if ::slate_support::opaque_is_null(group) {
        return ENOMEM.wrapping_neg();
    }
    snd_pcm_group_init(group);
    let mut __UNIQUE_ID_guard_556: __SlateRecord_rwsem_h_270 = class_rwsem_write_constructor(
        core::ptr::addr_of_mut!(snd_pcm_link_rwsem),
    );
    let __slate_cleanup_ptr_7 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_556) as *mut _;
    let __slate_cleanup_7 = ::slate_support::Guard(
        &mut || class_rwsem_write_destructor(__slate_cleanup_ptr_7 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_557: *mut __SlateRecord_rwsem_h_270 = ((core::ptr::addr_of_mut!(snd_pcm_link_rwsem)
        as u64) as *mut ()) as *mut __SlateRecord_rwsem_h_270;
    let __slate_cleanup_ptr_8 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_557)
        as *mut _;
    let __slate_cleanup_8 = ::slate_support::Guard(
        &mut || __class_rwsem_write_cleanup_ctx(__slate_cleanup_ptr_8 as *mut _),
    );
    if (unsafe { (*(*substream).runtime).state }) == SNDRV_PCM_STATE_OPEN
        || unsafe { (*(*substream).runtime).state != (*(*substream1).runtime).state }
        || unsafe {
            ((*(*substream).pcm).nonatomic as i32)
                != ((*(*substream1).pcm).nonatomic as i32)
        } {
        return EBADFD.wrapping_neg();
    }
    if snd_pcm_stream_linked(substream1) != 0 {
        return EALREADY.wrapping_neg();
    }
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_9 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_9 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_9 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                if snd_pcm_stream_linked(substream) == 0 {
                    snd_pcm_group_assign(substream, group);
                    group = core::ptr::null_mut::<snd_pcm_group>(); // assigned, don't free this one below
                }
                target_group = unsafe { (*substream).group };
            }
            break;
        }
    }
    snd_pcm_group_lock_irq(target_group, nonatomic);
    snd_pcm_stream_lock_nested(substream1);
    snd_pcm_group_assign(substream1, target_group);
    refcount_inc(unsafe { core::ptr::addr_of_mut!((*target_group).refs) });
    snd_pcm_stream_unlock(substream1);
    snd_pcm_group_unlock_irq(target_group, nonatomic);
    0
}

fn relink_to_local(substream: *mut snd_pcm_substream) {
    snd_pcm_stream_lock_nested(substream);
    snd_pcm_group_assign(
        substream,
        unsafe { core::ptr::addr_of_mut!((*substream).self_group) },
    );
    snd_pcm_stream_unlock(substream);
}

fn snd_pcm_unlink(substream: *mut snd_pcm_substream) -> i32 {
    let mut s: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut group: *mut snd_pcm_group = core::ptr::null_mut();
    let nonatomic: bool = unsafe { (*(*substream).pcm).nonatomic };
    let mut do_free: bool = false;
    let mut __UNIQUE_ID_guard_559: __SlateRecord_rwsem_h_270 = class_rwsem_write_constructor(
        core::ptr::addr_of_mut!(snd_pcm_link_rwsem),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_559) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_rwsem_write_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_560: *mut __SlateRecord_rwsem_h_270 = ((core::ptr::addr_of_mut!(snd_pcm_link_rwsem)
        as u64) as *mut ()) as *mut __SlateRecord_rwsem_h_270;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_560)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_rwsem_write_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if snd_pcm_stream_linked(substream) == 0 {
        return EALREADY.wrapping_neg();
    }
    group = unsafe { (*substream).group };
    snd_pcm_group_lock_irq(group, nonatomic);
    // release drain waiters before changing membership, else snd_pcm_drain()
    // leaves its on-stack wait entry queued on a member's sleep list
    s = unsafe {
        list_first_entry__2!(core::ptr::addr_of_mut!((*(*substream).group).substreams))
    };
    while (unsafe {
        list_entry_is_head!(
            s,
            core::ptr::addr_of_mut!((*(*substream).group).substreams),
            link_list
        )
    }) == 0 {
        unsafe {
            wake_up!(core::ptr::addr_of_mut!((*(*s).runtime).sleep));
        }
        s = list_next_entry__3!(s, link_list);
    }
    relink_to_local(substream);
    refcount_dec(unsafe { core::ptr::addr_of_mut!((*group).refs) });
    // detach the last stream, too
    if list_is_singular(
        unsafe { core::ptr::addr_of_mut!((*group).substreams) as *const list_head },
    ) != 0 {
        relink_to_local(
            unsafe {
                list_first_entry__21!(
                    core::ptr::addr_of_mut!((*group).substreams),
                    snd_pcm_substream
                )
            },
        );
        do_free = refcount_dec_and_test(
            unsafe { core::ptr::addr_of_mut!((*group).refs) },
        );
    }
    snd_pcm_group_unlock_irq(group, nonatomic);
    if do_free {
        unsafe { kfree(group as *const ()) };
    }
    0
}

/// hw configurator
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_mul")]
extern "C" fn snd_pcm_hw_rule_mul(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let mut t: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(t) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    unsafe {
        snd_interval_mul(
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(0 as isize),
            ),
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(1 as isize),
            ),
            core::ptr::addr_of_mut!(t),
        )
    };
    unsafe {
        snd_interval_refine(
            hw_param_interval(params, (*rule).var),
            core::ptr::addr_of_mut!(t) as *const snd_interval,
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_div")]
extern "C" fn snd_pcm_hw_rule_div(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let mut t: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(t) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    unsafe {
        snd_interval_div(
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(0 as isize),
            ),
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(1 as isize),
            ),
            core::ptr::addr_of_mut!(t),
        )
    };
    unsafe {
        snd_interval_refine(
            hw_param_interval(params, (*rule).var),
            core::ptr::addr_of_mut!(t) as *const snd_interval,
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_muldivk")]
extern "C" fn snd_pcm_hw_rule_muldivk(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let mut t: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(t) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    unsafe {
        snd_interval_muldivk(
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(0 as isize),
            ),
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(1 as isize),
            ),
            ((*rule).private as u64) as u32,
            core::ptr::addr_of_mut!(t),
        )
    };
    unsafe {
        snd_interval_refine(
            hw_param_interval(params, (*rule).var),
            core::ptr::addr_of_mut!(t) as *const snd_interval,
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_mulkdiv")]
extern "C" fn snd_pcm_hw_rule_mulkdiv(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let mut t: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(t) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    unsafe {
        snd_interval_mulkdiv(
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(0 as isize),
            ),
            ((*rule).private as u64) as u32,
            hw_param_interval_c(
                params as *const snd_pcm_hw_params,
                *(*rule).deps.as_mut_ptr().wrapping_offset(1 as isize),
            ),
            core::ptr::addr_of_mut!(t),
        )
    };
    unsafe {
        snd_interval_refine(
            hw_param_interval(params, (*rule).var),
            core::ptr::addr_of_mut!(t) as *const snd_interval,
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_format")]
extern "C" fn snd_pcm_hw_rule_format(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let i: *const snd_interval = hw_param_interval_c(
        params as *const snd_pcm_hw_params,
        unsafe { *(*rule).deps.as_mut_ptr().wrapping_offset(0 as isize) },
    );
    let mut m: snd_mask = snd_mask::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(m) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mask: *mut snd_mask = hw_param_mask(params, SNDRV_PCM_HW_PARAM_FORMAT);
    snd_mask_any(core::ptr::addr_of_mut!(m));
    for k in 0i32..(52i32 + 1) {
        let mut bits: i32 = 0;
        if snd_mask_test_format(mask as *const snd_mask, k) == 0 {
            continue;
        }
        bits = unsafe { snd_pcm_format_physical_width(k) };
        if bits <= 0 {
            continue;
        } // ignore invalid formats
        if (bits as u32) < unsafe { (*i).min } || (bits as u32) > unsafe { (*i).max } {
            snd_mask_reset(core::ptr::addr_of_mut!(m), k as u32);
        }
    }
    snd_mask_refine(mask, core::ptr::addr_of_mut!(m) as *const snd_mask)
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_sample_bits")]
extern "C" fn snd_pcm_hw_rule_sample_bits(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let mut t: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(t) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    t.min = UINT_MAX;
    t.max = 0;
    t.__slate_bits_0.__set_openmin(0u32);
    t.__slate_bits_0.__set_openmax(0u32);
    for k in 0i32..(52i32 + 1) {
        let mut bits: i32 = 0;
        if snd_mask_test_format(
            hw_param_mask(params, SNDRV_PCM_HW_PARAM_FORMAT) as *const snd_mask,
            k,
        ) == 0 {
            continue;
        }
        bits = unsafe { snd_pcm_format_physical_width(k) };
        if bits <= 0 {
            continue;
        } // ignore invalid formats
        if t.min > (bits as u32) {
            t.min = bits as u32;
        }
        if t.max < (bits as u32) {
            t.max = bits as u32;
        }
    }
    t.__slate_bits_0.__set_integer(1u32);
    unsafe {
        snd_interval_refine(
            hw_param_interval(params, (*rule).var),
            core::ptr::addr_of_mut!(t) as *const snd_interval,
        )
    }
}

/// NOTE: the list is unsorted!
/// extended
static rates: __SlateAlign16<[u32; 20]> = __SlateAlign16(
    [
        5512u32, 8000u32, 11025u32, 16000u32, 22050u32, 32000u32, 44100u32, 48000u32,
        64000u32, 88200u32, 96000u32, 176400u32, 192000u32, 352800u32, 384000u32,
        705600u32, 768000u32, 12000u32, 24000u32, 128000u32,
    ],
);

#[unsafe(no_mangle)]
static snd_pcm_known_rates: __SlateConst<snd_pcm_hw_constraint_list> = __SlateConst(
    snd_pcm_hw_constraint_list {
        list: core::ptr::addr_of!(rates.0) as *const u32,
        count: ((core::mem::size_of::<[u32; 20]>() as u64)
                / (core::mem::size_of::<u32>() as u64))
            .wrapping_add(
                (core::mem::size_of::<__SlateRecord_pcm_native_c_2511>() as i32) as u64,
            ) as u32,
        ..snd_pcm_hw_constraint_list::ZERO
    },
);

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_rate")]
extern "C" fn snd_pcm_hw_rule_rate(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let hw: *mut snd_pcm_hardware = unsafe { (*rule).private as *mut snd_pcm_hardware };
    unsafe {
        snd_interval_list(
            hw_param_interval(params, (*rule).var),
            snd_pcm_known_rates.0.count,
            snd_pcm_known_rates.0.list,
            (*hw).rates,
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_buffer_bytes_max")]
extern "C" fn snd_pcm_hw_rule_buffer_bytes_max(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let mut t: snd_interval = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(t) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let substream: *mut snd_pcm_substream = unsafe {
        (*rule).private as *mut snd_pcm_substream
    };
    t.min = 0;
    t.max = unsafe { (*substream).buffer_bytes_max as u32 };
    t.__slate_bits_0.__set_openmin(0u32);
    t.__slate_bits_0.__set_openmax(0u32);
    t.__slate_bits_0.__set_integer(1u32);
    unsafe {
        snd_interval_refine(
            hw_param_interval(params, (*rule).var),
            core::ptr::addr_of_mut!(t) as *const snd_interval,
        )
    }
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_hw_rule_subformats")]
extern "C" fn snd_pcm_hw_rule_subformats(
    params: *mut snd_pcm_hw_params,
    rule: *mut snd_pcm_hw_rule,
) -> i32 {
    let sfmask: *mut snd_mask = hw_param_mask(params, SNDRV_PCM_HW_PARAM_SUBFORMAT);
    let fmask: *mut snd_mask = hw_param_mask(params, SNDRV_PCM_HW_PARAM_FORMAT);
    let subformats: *mut u32 = unsafe { (*rule).private as *mut u32 };
    let mut m: snd_mask = snd_mask::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(m) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    snd_mask_none(core::ptr::addr_of_mut!(m));
    // All PCMs support at least the default STD subformat.
    snd_mask_set(core::ptr::addr_of_mut!(m), SNDRV_PCM_SUBFORMAT_STD as u32);
    for f in 0i32..(52i32 + 1) {
        if snd_mask_test(fmask as *const snd_mask, f as u32) == 0 {
            continue;
        }
        if f == SNDRV_PCM_FORMAT_S32_LE && (unsafe { *subformats }) != 0 {
            m.bits[0] |= unsafe { *subformats };
        } else {
            if (unsafe { snd_pcm_format_linear(f) }) != 0 {
                snd_mask_set(
                    core::ptr::addr_of_mut!(m),
                    SNDRV_PCM_SUBFORMAT_MSBITS_MAX as u32,
                );
            }
        }
    }
    snd_mask_refine(sfmask, core::ptr::addr_of_mut!(m) as *const snd_mask)
}

fn snd_pcm_hw_constraint_subformats(
    runtime: *mut snd_pcm_runtime,
    cond: u32,
    subformats: *mut u32,
) -> i32 {
    unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            cond,
            -1i32,
            Some(snd_pcm_hw_rule_subformats),
            subformats as *mut (),
            SNDRV_PCM_HW_PARAM_SUBFORMAT,
            SNDRV_PCM_HW_PARAM_FORMAT,
            -1i32,
        )
    }
}

fn snd_pcm_hw_constraints_init(substream: *mut snd_pcm_substream) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let constrs: *mut snd_pcm_hw_constraints = unsafe {
        core::ptr::addr_of_mut!((*runtime).hw_constraints)
    };
    let mut err: i32 = 0;
    for k in SNDRV_PCM_HW_PARAM_FIRST_MASK..(SNDRV_PCM_HW_PARAM_LAST_MASK + 1) {
        snd_mask_any(constrs_mask(constrs, k));
    }
    for k in SNDRV_PCM_HW_PARAM_FIRST_INTERVAL..(SNDRV_PCM_HW_PARAM_LAST_INTERVAL + 1) {
        snd_interval_any(constrs_interval(constrs, k));
    }
    snd_interval_setinteger(constrs_interval(constrs, SNDRV_PCM_HW_PARAM_CHANNELS));
    snd_interval_setinteger(constrs_interval(constrs, SNDRV_PCM_HW_PARAM_BUFFER_SIZE));
    snd_interval_setinteger(constrs_interval(constrs, SNDRV_PCM_HW_PARAM_BUFFER_BYTES));
    snd_interval_setinteger(constrs_interval(constrs, SNDRV_PCM_HW_PARAM_SAMPLE_BITS));
    snd_interval_setinteger(constrs_interval(constrs, SNDRV_PCM_HW_PARAM_FRAME_BITS));
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_FORMAT,
            Some(snd_pcm_hw_rule_format),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
            Some(snd_pcm_hw_rule_sample_bits),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_FORMAT,
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
            Some(snd_pcm_hw_rule_div),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            SNDRV_PCM_HW_PARAM_CHANNELS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            Some(snd_pcm_hw_rule_mul),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
            SNDRV_PCM_HW_PARAM_CHANNELS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            Some(snd_pcm_hw_rule_mulkdiv),
            8i32 as *mut (),
            SNDRV_PCM_HW_PARAM_PERIOD_BYTES,
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            Some(snd_pcm_hw_rule_mulkdiv),
            8i32 as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_CHANNELS,
            Some(snd_pcm_hw_rule_div),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            SNDRV_PCM_HW_PARAM_SAMPLE_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_RATE,
            Some(snd_pcm_hw_rule_mulkdiv),
            1000000i32 as *mut (),
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            SNDRV_PCM_HW_PARAM_PERIOD_TIME,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_RATE,
            Some(snd_pcm_hw_rule_mulkdiv),
            1000000i32 as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            SNDRV_PCM_HW_PARAM_BUFFER_TIME,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_PERIODS,
            Some(snd_pcm_hw_rule_div),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            Some(snd_pcm_hw_rule_div),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            SNDRV_PCM_HW_PARAM_PERIODS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            Some(snd_pcm_hw_rule_mulkdiv),
            8i32 as *mut (),
            SNDRV_PCM_HW_PARAM_PERIOD_BYTES,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            Some(snd_pcm_hw_rule_muldivk),
            1000000i32 as *mut (),
            SNDRV_PCM_HW_PARAM_PERIOD_TIME,
            SNDRV_PCM_HW_PARAM_RATE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            Some(snd_pcm_hw_rule_mul),
            core::ptr::null_mut::<()>(),
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            SNDRV_PCM_HW_PARAM_PERIODS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            Some(snd_pcm_hw_rule_mulkdiv),
            8i32 as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            Some(snd_pcm_hw_rule_muldivk),
            1000000i32 as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_TIME,
            SNDRV_PCM_HW_PARAM_RATE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_PERIOD_BYTES,
            Some(snd_pcm_hw_rule_muldivk),
            8i32 as *mut (),
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
            Some(snd_pcm_hw_rule_muldivk),
            8i32 as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            SNDRV_PCM_HW_PARAM_FRAME_BITS,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_PERIOD_TIME,
            Some(snd_pcm_hw_rule_mulkdiv),
            1000000i32 as *mut (),
            SNDRV_PCM_HW_PARAM_PERIOD_SIZE,
            SNDRV_PCM_HW_PARAM_RATE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_BUFFER_TIME,
            Some(snd_pcm_hw_rule_mulkdiv),
            1000000i32 as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_SIZE,
            SNDRV_PCM_HW_PARAM_RATE,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    0
}

fn snd_pcm_hw_constraints_complete(substream: *mut snd_pcm_substream) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let hw: *mut snd_pcm_hardware = unsafe { core::ptr::addr_of_mut!((*runtime).hw) };
    let mut err: i32 = 0;
    let mut mask: u32 = 0;
    if (unsafe { (*hw).info }) & (SNDRV_PCM_INFO_INTERLEAVED as u32) != 0 {
        mask |= PARAM_MASK_BIT!(SNDRV_PCM_ACCESS_RW_INTERLEAVED);
    }
    if (unsafe { (*hw).info }) & (SNDRV_PCM_INFO_NONINTERLEAVED as u32) != 0 {
        mask |= PARAM_MASK_BIT!(SNDRV_PCM_ACCESS_RW_NONINTERLEAVED);
    }
    if hw_support_mmap(substream) {
        if (unsafe { (*hw).info }) & (SNDRV_PCM_INFO_INTERLEAVED as u32) != 0 {
            mask |= PARAM_MASK_BIT!(SNDRV_PCM_ACCESS_MMAP_INTERLEAVED);
        }
        if (unsafe { (*hw).info }) & (SNDRV_PCM_INFO_NONINTERLEAVED as u32) != 0 {
            mask |= PARAM_MASK_BIT!(SNDRV_PCM_ACCESS_MMAP_NONINTERLEAVED);
        }
        if (unsafe { (*hw).info }) & (SNDRV_PCM_INFO_COMPLEX as u32) != 0 {
            mask |= PARAM_MASK_BIT!(SNDRV_PCM_ACCESS_MMAP_COMPLEX);
        }
    }
    err = unsafe {
        snd_pcm_hw_constraint_mask(runtime, SNDRV_PCM_HW_PARAM_ACCESS, mask)
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_constraint_mask64(runtime, SNDRV_PCM_HW_PARAM_FORMAT, (*hw).formats)
    };
    if err < 0 {
        return err;
    }
    err = snd_pcm_hw_constraint_subformats(
        runtime,
        0u32,
        unsafe { core::ptr::addr_of_mut!((*hw).subformats) },
    );
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_constraint_minmax(
            runtime,
            SNDRV_PCM_HW_PARAM_CHANNELS,
            (*hw).channels_min,
            (*hw).channels_max,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_constraint_minmax(
            runtime,
            SNDRV_PCM_HW_PARAM_RATE,
            (*hw).rate_min,
            (*hw).rate_max,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_constraint_minmax(
            runtime,
            SNDRV_PCM_HW_PARAM_PERIOD_BYTES,
            (*hw).period_bytes_min as u32,
            (*hw).period_bytes_max as u32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_constraint_minmax(
            runtime,
            SNDRV_PCM_HW_PARAM_PERIODS,
            (*hw).periods_min,
            (*hw).periods_max,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_constraint_minmax(
            runtime,
            SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
            (*hw).period_bytes_min as u32,
            (*hw).buffer_bytes_max as u32,
        )
    };
    if err < 0 {
        return err;
    }
    err = unsafe {
        snd_pcm_hw_rule_add(
            runtime,
            0u32,
            SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
            Some(snd_pcm_hw_rule_buffer_bytes_max),
            substream as *mut (),
            SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
            -1i32,
        )
    };
    if err < 0 {
        return err;
    }
    // FIXME: remove
    if (unsafe { (*runtime).dma_bytes }) != 0 {
        err = unsafe {
            snd_pcm_hw_constraint_minmax(
                runtime,
                SNDRV_PCM_HW_PARAM_BUFFER_BYTES,
                0u32,
                (*runtime).dma_bytes as u32,
            )
        };
        if err < 0 {
            return err;
        }
    }
    if (unsafe { (*hw).rates }) & (SNDRV_PCM_RATE_KNOT | SNDRV_PCM_RATE_CONTINUOUS)
        == 0 {
        err = unsafe {
            snd_pcm_hw_rule_add(
                runtime,
                0u32,
                SNDRV_PCM_HW_PARAM_RATE,
                Some(snd_pcm_hw_rule_rate),
                hw as *mut (),
                SNDRV_PCM_HW_PARAM_RATE,
                -1i32,
            )
        };
        if err < 0 {
            return err;
        }
    }
    // FIXME: this belong to lowlevel
    unsafe { snd_pcm_hw_constraint_integer(runtime, SNDRV_PCM_HW_PARAM_PERIOD_SIZE) };
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.pcm_release_private")]
extern "C" fn pcm_release_private(substream: *mut snd_pcm_substream) {
    if snd_pcm_stream_linked(substream) != 0 {
        snd_pcm_unlink(substream);
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_release_substream")]
extern "C" fn snd_pcm_release_substream(substream: *mut snd_pcm_substream) {
    unsafe {
        (*substream).ref_count = (*substream).ref_count.wrapping_sub(1);
    }
    if (unsafe { (*substream).ref_count }) > 0 {
        return;
    }
    snd_pcm_drop(substream);
    if (unsafe { (*substream).__slate_bits_1.__get_hw_opened() as i32 }) != 0 {
        if (unsafe { (*(*substream).runtime).state }) != SNDRV_PCM_STATE_OPEN {
            do_hw_free(substream);
        }
        unsafe { (*(*substream).ops).close.unwrap()(substream) };
        unsafe { (*substream).__slate_bits_1.__set_hw_opened(0u32) };
    }
    if unsafe {
        cpu_latency_qos_request_active(
            core::ptr::addr_of_mut!((*substream).latency_pm_qos_req),
        )
    } {
        unsafe {
            cpu_latency_qos_remove_request(
                core::ptr::addr_of_mut!((*substream).latency_pm_qos_req),
            )
        };
    }
    if (unsafe { (*substream).pcm_release }) != None {
        unsafe { (*substream).pcm_release.unwrap()(substream) };
        unsafe {
            (*substream).pcm_release = None;
        }
    }
    unsafe { snd_pcm_detach_substream(substream) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_release_substream_561: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream)>, *mut ()>(
        Some(snd_pcm_release_substream),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_open_substream")]
extern "C" fn snd_pcm_open_substream(
    pcm: *mut snd_pcm,
    stream: i32,
    file: *mut file,
    rsubstream: *mut *mut snd_pcm_substream,
) -> i32 {
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut err: i32 = 0;
    err = unsafe {
        snd_pcm_attach_substream(pcm, stream, file, core::ptr::addr_of_mut!(substream))
    };
    if err < 0 {
        return err;
    }
    if (unsafe { (*substream).ref_count }) > 1 {
        unsafe {
            *rsubstream = substream;
        }
        return 0;
    }
    err = snd_pcm_hw_constraints_init(substream);
    if err < 0 {
        pcm_dbg!(pcm, c"snd_pcm_hw_constraints_init failed\n".as_ptr() as *mut u8);
    } else {
        err = unsafe { (*(*substream).ops).open.unwrap()(substream) };
        if err >= 0 {
            unsafe { (*substream).__slate_bits_1.__set_hw_opened(1u32) };
            err = snd_pcm_hw_constraints_complete(substream);
            if err < 0 {
                pcm_dbg!(
                    pcm,
                    c"snd_pcm_hw_constraints_complete failed\n".as_ptr() as *mut u8
                );
            } else {
                // automatically set EXPLICIT_SYNC flag in the managed mode whenever
                // the DMA buffer requires it
                if (unsafe {
                    (*substream).__slate_bits_1.__get_managed_buffer_alloc() as i32
                }) != 0 && unsafe { (*substream).dma_buffer.dev.need_sync } {
                    unsafe {
                        (*(*substream).runtime).hw.info |= SNDRV_PCM_INFO_EXPLICIT_SYNC
                            as u32;
                    }
                }
                unsafe {
                    *rsubstream = substream;
                }
                return 0;
            }
        }
    }
    snd_pcm_release_substream(substream);
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_open_substream_562: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm, i32, *mut file, *mut *mut snd_pcm_substream) -> i32>, *mut ()>(
        Some(snd_pcm_open_substream),
    )
};

fn snd_pcm_open_file(file: *mut file, pcm: *mut snd_pcm, stream: i32) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut err: i32 = 0;
    err = snd_pcm_open_substream(pcm, stream, file, core::ptr::addr_of_mut!(substream));
    if err < 0 {
        return err;
    }
    let mut __v0: *mut snd_pcm_file;
    let __obj_size: u64 = size_mul(core::mem::size_of::<snd_pcm_file>() as u64, 1u64);
    let mut __v1: *mut ();
    let mut __v2: *mut ();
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
                    __slate_compound_3 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_3)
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
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                }
            },
        );
    }
    __v2 = _res;
    __v1 = __v2;
    __v0 = __v1 as *mut snd_pcm_file;
    pcm_file = __v0;
    if ::slate_support::opaque_is_null(pcm_file) {
        snd_pcm_release_substream(substream);
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*pcm_file).substream = substream;
    }
    if (unsafe { (*substream).ref_count }) == 1 {
        unsafe {
            (*substream).pcm_release = Some(pcm_release_private);
        }
    }
    unsafe {
        (*file).private_data = pcm_file as *mut ();
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_playback_open")]
extern "C" fn snd_pcm_playback_open(inode: *mut inode, file: *mut file) -> i32 {
    let mut pcm: *mut snd_pcm = core::ptr::null_mut();
    let mut err: i32 = 0;
    unsafe { nonseekable_open(inode, file) };
    pcm = unsafe {
        snd_lookup_minor_data(
            iminor(inode as *const inode),
            SNDRV_DEVICE_TYPE_PCM_PLAYBACK,
        ) as *mut snd_pcm
    };
    err = snd_pcm_open(file, pcm, SNDRV_PCM_STREAM_PLAYBACK as i32);
    if !::slate_support::opaque_is_null(pcm) {
        snd_card_unref(unsafe { (*pcm).card });
    }
    err
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_capture_open")]
extern "C" fn snd_pcm_capture_open(inode: *mut inode, file: *mut file) -> i32 {
    let mut pcm: *mut snd_pcm = core::ptr::null_mut();
    let mut err: i32 = 0;
    unsafe { nonseekable_open(inode, file) };
    pcm = unsafe {
        snd_lookup_minor_data(
            iminor(inode as *const inode),
            SNDRV_DEVICE_TYPE_PCM_CAPTURE,
        ) as *mut snd_pcm
    };
    err = snd_pcm_open(file, pcm, SNDRV_PCM_STREAM_CAPTURE as i32);
    if !::slate_support::opaque_is_null(pcm) {
        snd_card_unref(unsafe { (*pcm).card });
    }
    err
}

fn snd_pcm_open(file: *mut file, pcm: *mut snd_pcm, stream: i32) -> i32 {
    let mut err: i32 = 0;
    let mut wait: wait_queue_entry = wait_queue_entry::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(wait) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize) };
    }
    if ::slate_support::opaque_is_null(pcm) {
        err = ENODEV.wrapping_neg();
    } else {
        err = unsafe { snd_card_file_add((*pcm).card, file) };
        if !(err < 0) {
            if !unsafe { try_module_get((*(*pcm).card).module) } {
                err = ENODEV.wrapping_neg();
            } else {
                init_waitqueue_entry(core::ptr::addr_of_mut!(wait), get_current());
                unsafe {
                    add_wait_queue(
                        core::ptr::addr_of_mut!((*pcm).open_wait),
                        core::ptr::addr_of_mut!(wait),
                    )
                };
                unsafe { mutex_lock(core::ptr::addr_of_mut!((*pcm).open_mutex)) };
                loop {
                    err = snd_pcm_open_file(file, pcm, stream);
                    if err >= 0 {
                        break;
                    }
                    if err == EAGAIN.wrapping_neg() {
                        if (unsafe { (*file).f_flags }) & (O_NONBLOCK as u32) != 0 {
                            err = EBUSY.wrapping_neg();
                            break;
                        }
                    } else {
                        break;
                    }
                    debug_normal_state_change!();
                    trace_set_current_state!(0x00000001i32);
                    kcsan_mb!();
                    let __ai_ptr: *mut u32 = unsafe {
                        core::ptr::addr_of_mut!((*get_current()).__state)
                    };
                    kcsan_mb!();
                    instrument_atomic_read_write(
                        __ai_ptr as *const (),
                        core::mem::size_of::<u32>() as u64,
                    );
                    let mut __v4: u32;
                    let mut __ret: u32 = 0x00000001;
                    match (const { core::mem::size_of::<u32>() }) as u64 {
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
                    __v4 = __ret;
                    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*pcm).open_mutex)) };
                    unsafe { schedule() };
                    unsafe { mutex_lock(core::ptr::addr_of_mut!((*pcm).open_mutex)) };
                    if (unsafe { (*(*pcm).card).shutdown }) != 0 {
                        err = ENODEV.wrapping_neg();
                        break;
                    }
                    if signal_pending(get_current()) != 0 {
                        err = ERESTARTSYS.wrapping_neg();
                        break;
                    }
                }
                unsafe {
                    remove_wait_queue(
                        core::ptr::addr_of_mut!((*pcm).open_wait),
                        core::ptr::addr_of_mut!(wait),
                    )
                };
                unsafe { mutex_unlock(core::ptr::addr_of_mut!((*pcm).open_mutex)) };
                if err >= 0 {
                    return err;
                }
                unsafe { module_put((*(*pcm).card).module) };
            }
            unsafe { snd_card_file_remove((*pcm).card, file) };
        }
    }
    err
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_release")]
extern "C" fn snd_pcm_release(inode: *mut inode, file: *mut file) -> i32 {
    let mut pcm: *mut snd_pcm = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if snd_BUG_ON!(substream.is_null()) != 0 {
        return ENXIO.wrapping_neg();
    }
    pcm = unsafe { (*substream).pcm };
    // block until the device gets woken up as it may touch the hardware
    unsafe { snd_power_wait((*pcm).card) };
    {
        let mut scope: __SlateRecord_mutex_h_253 = class_mutex_constructor(
            unsafe { core::ptr::addr_of_mut!((*pcm).open_mutex) },
        );
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || class_mutex_destructor(__slate_cleanup_ptr_1 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_564: *mut __SlateRecord_mutex_h_253 = unsafe {
            ((core::ptr::addr_of_mut!((*pcm).open_mutex) as u64) as *mut ())
                as *mut __SlateRecord_mutex_h_253
        };
        let __slate_cleanup_ptr_2 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_564)
            as *mut _;
        let __slate_cleanup_2 = ::slate_support::Guard(
            &mut || __class_mutex_cleanup_ctx(__slate_cleanup_ptr_2 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_mutex_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                snd_pcm_release_substream(substream);
                unsafe { kfree(pcm_file as *const ()) };
            }
            break;
        }
    }
    unsafe {
        wake_up!(core::ptr::addr_of_mut!((*pcm).open_wait));
    }
    unsafe { module_put((*(*pcm).card).module) };
    unsafe { snd_card_file_remove((*pcm).card, file) };
    0
}

/// check and update PCM state; return 0 or a negative error
/// call this inside PCM lock
fn do_pcm_hwsync(substream: *mut snd_pcm_substream) -> i32 {
    match unsafe { (*(*substream).runtime).state } {
        5 => {
            if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_CAPTURE as i32) {
                return EBADFD.wrapping_neg();
            }
            return unsafe { snd_pcm_update_hw_ptr(substream) };
        }
        3 => {
            return unsafe { snd_pcm_update_hw_ptr(substream) };
        }
        2 | 6 => {
            return 0;
        }
        7 => {
            return ESTRPIPE.wrapping_neg();
        }
        4 => {
            return EPIPE.wrapping_neg();
        }
        _ => {
            return EBADFD.wrapping_neg();
        }
    }
    unsafe { core::mem::zeroed() }
}

/// increase the appl_ptr; returns the processed frames or a negative error
fn forward_appl_ptr(
    substream: *mut snd_pcm_substream,
    mut frames: u64,
    avail: i64,
) -> i64 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut appl_ptr: i64 = 0;
    let mut ret: i32 = 0;
    if avail <= 0 {
        return 0;
    }
    if frames > (avail as u64) {
        frames = avail as u64;
    }
    appl_ptr = unsafe { (*(*runtime).control).appl_ptr.wrapping_add(frames) as i64 };
    if appl_ptr >= unsafe { (*runtime).boundary as i64 } {
        appl_ptr = (appl_ptr as u64).wrapping_sub(unsafe { (*runtime).boundary }) as i64;
    }
    ret = unsafe { pcm_lib_apply_appl_ptr(substream, appl_ptr as u64) };
    (if ret < 0 { ret as u64 } else { frames }) as i64
}

/// decrease the appl_ptr; returns the processed frames or zero for error
fn rewind_appl_ptr(
    substream: *mut snd_pcm_substream,
    mut frames: u64,
    avail: i64,
) -> i64 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut appl_ptr: i64 = 0;
    let mut ret: i32 = 0;
    if avail <= 0 {
        return 0;
    }
    if frames > (avail as u64) {
        frames = avail as u64;
    }
    appl_ptr = unsafe { (*(*runtime).control).appl_ptr.wrapping_sub(frames) as i64 };
    if appl_ptr < 0 {
        appl_ptr = (appl_ptr as u64).wrapping_add(unsafe { (*runtime).boundary }) as i64;
    }
    ret = unsafe { pcm_lib_apply_appl_ptr(substream, appl_ptr as u64) };
    // NOTE: we return zero for errors because PulseAudio gets depressed
    // upon receiving an error from rewind ioctl and stops processing
    // any longer.  Returning zero means that no rewind is done, so
    // it's not absolutely wrong to answer like that.
    (if ret < 0 { 0u64 } else { frames }) as i64
}

fn snd_pcm_rewind(substream: *mut snd_pcm_substream, frames: u64) -> i64 {
    let mut ret: i64 = 0;
    if frames == 0 {
        return 0;
    }
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                ret = do_pcm_hwsync(substream) as i64;
                if ret == 0 {
                    ret = rewind_appl_ptr(
                        substream,
                        frames,
                        snd_pcm_hw_avail(substream) as i64,
                    );
                }
            }
            break;
        }
    }
    if ret >= 0 {
        snd_pcm_dma_buffer_sync(substream, SNDRV_DMA_SYNC_DEVICE);
    }
    ret
}

fn snd_pcm_forward(substream: *mut snd_pcm_substream, frames: u64) -> i64 {
    let mut ret: i64 = 0;
    if frames == 0 {
        return 0;
    }
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                ret = do_pcm_hwsync(substream) as i64;
                if ret == 0 {
                    ret = forward_appl_ptr(
                        substream,
                        frames,
                        snd_pcm_avail(substream) as i64,
                    );
                }
            }
            break;
        }
    }
    if ret >= 0 {
        snd_pcm_dma_buffer_sync(substream, SNDRV_DMA_SYNC_DEVICE);
    }
    ret
}

fn snd_pcm_delay(substream: *mut snd_pcm_substream, delay: *mut i64) -> i32 {
    let mut err: i32 = 0;
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                err = do_pcm_hwsync(substream);
                if !::slate_support::opaque_is_null(delay) && err == 0 {
                    unsafe {
                        *delay = snd_pcm_calc_delay(substream) as i64;
                    }
                }
            }
            break;
        }
    }
    snd_pcm_dma_buffer_sync(substream, SNDRV_DMA_SYNC_CPU);
    err
}

fn snd_pcm_hwsync(substream: *mut snd_pcm_substream) -> i32 {
    snd_pcm_delay(substream, core::ptr::null_mut::<i64>())
}

fn snd_pcm_sync_ptr(
    substream: *mut snd_pcm_substream,
    _sync_ptr: *mut snd_pcm_sync_ptr,
) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut status: *mut snd_pcm_mmap_status = core::ptr::null_mut();
    let mut control: *mut snd_pcm_mmap_control = core::ptr::null_mut();
    let mut sflags: u32 = 0;
    let mut scontrol: snd_pcm_mmap_control = snd_pcm_mmap_control::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(scontrol) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut sstatus: snd_pcm_mmap_status = snd_pcm_mmap_status::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sstatus) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 56usize) };
    }
    let mut err: i32 = 0;
    let mut __v0: i32;
    let mut __x_1: u64 = 0;
    let mut __x_2: u64 = 0;
    let mut __x_3: i64 = 0;
    let mut __x_4: i64 = 0;
    let mut __x_5: i32 = 0;
    let mut __x_6: i64 = 0;
    let mut __x_7: i64 = 0;
    let mut __x_8: u64 = 0;
    let mut __x: i32 = 0;
    let mut __err_1: i32 = 0;
    let mut __v1: i32 = 0;
    let mut scope: core::mem::MaybeUninit<__SlateRecord_pcm_h_677> = core::mem::MaybeUninit::uninit();
    let __slate_slot_2: *mut __SlateRecord_pcm_h_677 = core::ptr::addr_of_mut!(scope)
        as *mut __SlateRecord_pcm_h_677;
    let mut x_u8___1: u8 = 0;
    let mut __gu_val_1: u64 = 0;
    let mut x_u8___2: u8 = 0;
    let mut __gu_val_2: u64 = 0;
    let mut x_u8__: u8 = 0;
    let mut __gu_val: u32 = 0;
    let mut __err: i32 = 0;
    let __slate_cleanup_ptr_2 = __slate_slot_2;
    let __slate_cleanup_armed_2 = core::cell::Cell::new(false);
    let __slate_cleanup_2 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_2.get() {
                unsafe {
                    class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_2 as *mut _)
                };
            }
        },
    );
    __err = -14;
    let __src: *mut snd_pcm_sync_ptr = _sync_ptr;
    if user_access_begin(
        __src as *const (),
        core::mem::size_of::<snd_pcm_sync_ptr>() as u64,
    ) {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val) as *mut u32)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
        __chk_user_ptr!();
        let mut __slate_asm_target: bool = false;
        unsafe {
            core::arch::asm!(
                "\n1:\tmovl ({1:r}),{0:e}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                lateout(reg) __gu_val,
                in(reg) core::ptr::addr_of_mut!((*__src).flags) as *mut __large_struct,
                label {
                    __slate_asm_target = true;
                },
                options(nostack, att_syntax),
            );
        }
        if !__slate_asm_target {
            instrument_get_user!(__gu_val);
            sflags = __gu_val as u32;
            if true {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val_2)
                    as *mut u64) as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize)
                };
                __chk_user_ptr!();
                let mut __slate_asm_target: bool = false;
                unsafe {
                    core::arch::asm!(
                        "\n1:\tmovq ({1:r}),{0:r}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                        lateout(reg) __gu_val_2,
                        in(reg) core::ptr::addr_of_mut!((*__src).c.control.appl_ptr)
                            as *mut __large_struct,
                        label {
                            __slate_asm_target = true;
                        },
                        options(nostack, att_syntax),
                    );
                }
                if !__slate_asm_target {
                    instrument_get_user__2!(__gu_val_2);
                    scontrol.appl_ptr = __gu_val_2 as u64;
                    if true {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val_1)
                            as *mut u64) as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                8usize,
                            )
                        };
                        __chk_user_ptr!();
                        let mut __slate_asm_target: bool = false;
                        unsafe {
                            core::arch::asm!(
                                "\n1:\tmovq ({1:r}),{0:r}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                lateout(reg) __gu_val_1,
                                in(reg) core::ptr::addr_of_mut!((*__src).c.control.avail_min)
                                    as *mut __large_struct,
                                label {
                                    __slate_asm_target = true;
                                },
                                options(nostack, att_syntax),
                            );
                        }
                        if !__slate_asm_target {
                            instrument_get_user__2!(__gu_val_1);
                            scontrol.avail_min = __gu_val_1 as u64;
                            if true {
                                __err = 0;
                            }
                        }
                    }
                }
            }
        }
        __uaccess_end!();
    }
    __v0 = __err;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    } else {
        status = unsafe { (*runtime).status };
        control = unsafe { (*runtime).control };
        if sflags & (SNDRV_PCM_SYNC_PTR_HWSYNC as u32) != 0 {
            err = snd_pcm_hwsync(substream);
            if err < 0 {
                return err;
            }
        }
        unsafe {
            core::ptr::write(
                __slate_slot_2,
                class_pcm_stream_lock_irq_constructor(substream),
            )
        };
        __slate_cleanup_armed_2.set(true);
        if !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(unsafe { &(*__slate_slot_2) }),
        ) || !__is_cond_ptr__3!() {
            if true {
                if sflags & (SNDRV_PCM_SYNC_PTR_APPL as u32) == 0 {
                    err = unsafe {
                        pcm_lib_apply_appl_ptr(substream, scontrol.appl_ptr)
                    };
                    if err < 0 {
                        return err;
                    }
                } else {
                    scontrol.appl_ptr = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of!((*control).appl_ptr),
                        )
                    };
                }
                if sflags & (SNDRV_PCM_SYNC_PTR_AVAIL_MIN as u32) == 0 {
                    unsafe {
                        core::ptr::write_volatile(
                            core::ptr::addr_of_mut!((*control).avail_min),
                            scontrol.avail_min,
                        )
                    };
                } else {
                    scontrol.avail_min = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of!((*control).avail_min),
                        )
                    };
                }
                sstatus.state = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).state))
                };
                sstatus.hw_ptr = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).hw_ptr))
                };
                sstatus.tstamp = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).tstamp))
                };
                sstatus.suspended_state = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of!((*status).suspended_state),
                    )
                };
                sstatus.audio_tstamp = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).audio_tstamp))
                };
            }
        }
        __slate_cleanup_armed_2.set(false);
        class_pcm_stream_lock_irq_destructor(__slate_slot_2 as *mut _);
        if sflags & (SNDRV_PCM_SYNC_PTR_APPL as u32) == 0 {
            snd_pcm_dma_buffer_sync(substream, SNDRV_DMA_SYNC_DEVICE);
        }
        __err_1 = -14;
        let __src: *mut snd_pcm_sync_ptr = _sync_ptr;
        if user_access_begin(
            __src as *const (),
            core::mem::size_of::<snd_pcm_sync_ptr>() as u64,
        ) {
            __x = sstatus.state as i32;
            let __ptr: *mut i32 = unsafe {
                core::ptr::addr_of_mut!((*__src).s.status.state)
            };
            __chk_user_ptr!();
            let mut __slate_asm_target: bool = false;
            unsafe {
                core::arch::asm!(
                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                    in(reg) __x,
                    in(reg) __ptr as *mut __large_struct,
                    label {
                        __slate_asm_target = true;
                    },
                    options(nostack, att_syntax),
                );
            }
            if !__slate_asm_target {
                instrument_put_user!(__x, __ptr);
                if true {
                    __x_8 = sstatus.hw_ptr as u64;
                    let __ptr: *mut u64 = unsafe {
                        core::ptr::addr_of_mut!((*__src).s.status.hw_ptr)
                    };
                    __chk_user_ptr!();
                    let mut __slate_asm_target: bool = false;
                    unsafe {
                        core::arch::asm!(
                            "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                            in(reg) __x_8,
                            in(reg) __ptr as *mut __large_struct,
                            label {
                                __slate_asm_target = true;
                            },
                            options(nostack, att_syntax),
                        );
                    }
                    if !__slate_asm_target {
                        instrument_put_user__4!(__x_8, __ptr);
                        if true {
                            __x_7 = sstatus.tstamp.tv_sec as i64;
                            let __ptr: *mut i64 = unsafe {
                                core::ptr::addr_of_mut!((*__src).s.status.tstamp.tv_sec)
                            };
                            __chk_user_ptr!();
                            let mut __slate_asm_target: bool = false;
                            unsafe {
                                core::arch::asm!(
                                    "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                    in(reg) __x_7,
                                    in(reg) __ptr as *mut __large_struct,
                                    label {
                                        __slate_asm_target = true;
                                    },
                                    options(nostack, att_syntax),
                                );
                            }
                            if !__slate_asm_target {
                                instrument_put_user__3!(__x_7, __ptr);
                                if true {
                                    __x_6 = sstatus.tstamp.tv_nsec as i64;
                                    let __ptr: *mut i64 = unsafe {
                                        core::ptr::addr_of_mut!((*__src).s.status.tstamp.tv_nsec)
                                    };
                                    __chk_user_ptr!();
                                    let mut __slate_asm_target: bool = false;
                                    unsafe {
                                        core::arch::asm!(
                                            "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                            in(reg) __x_6,
                                            in(reg) __ptr as *mut __large_struct,
                                            label {
                                                __slate_asm_target = true;
                                            },
                                            options(nostack, att_syntax),
                                        );
                                    }
                                    if !__slate_asm_target {
                                        instrument_put_user__3!(__x_6, __ptr);
                                        if true {
                                            __x_5 = sstatus.suspended_state as i32;
                                            let __ptr: *mut i32 = unsafe {
                                                core::ptr::addr_of_mut!((*__src).s.status.suspended_state)
                                            };
                                            __chk_user_ptr!();
                                            let mut __slate_asm_target: bool = false;
                                            unsafe {
                                                core::arch::asm!(
                                                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                    in(reg) __x_5,
                                                    in(reg) __ptr as *mut __large_struct,
                                                    label {
                                                        __slate_asm_target = true;
                                                    },
                                                    options(nostack, att_syntax),
                                                );
                                            }
                                            if !__slate_asm_target {
                                                instrument_put_user!(__x_5, __ptr);
                                                if true {
                                                    __x_4 = sstatus.audio_tstamp.tv_sec as i64;
                                                    let __ptr: *mut i64 = unsafe {
                                                        core::ptr::addr_of_mut!((*__src).s.status.audio_tstamp.tv_sec)
                                                    };
                                                    __chk_user_ptr!();
                                                    let mut __slate_asm_target: bool = false;
                                                    unsafe {
                                                        core::arch::asm!(
                                                            "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                            in(reg) __x_4,
                                                            in(reg) __ptr as *mut __large_struct,
                                                            label {
                                                                __slate_asm_target = true;
                                                            },
                                                            options(nostack, att_syntax),
                                                        );
                                                    }
                                                    if !__slate_asm_target {
                                                        instrument_put_user__3!(__x_4, __ptr);
                                                        if true {
                                                            __x_3 = sstatus.audio_tstamp.tv_nsec as i64;
                                                            let __ptr: *mut i64 = unsafe {
                                                                core::ptr::addr_of_mut!((*__src).s.status.audio_tstamp.tv_nsec)
                                                            };
                                                            __chk_user_ptr!();
                                                            let mut __slate_asm_target: bool = false;
                                                            unsafe {
                                                                core::arch::asm!(
                                                                    "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                                    in(reg) __x_3,
                                                                    in(reg) __ptr as *mut __large_struct,
                                                                    label {
                                                                        __slate_asm_target = true;
                                                                    },
                                                                    options(nostack, att_syntax),
                                                                );
                                                            }
                                                            if !__slate_asm_target {
                                                                instrument_put_user__3!(__x_3, __ptr);
                                                                if true {
                                                                    __x_2 = scontrol.appl_ptr as u64;
                                                                    let __ptr: *mut u64 = unsafe {
                                                                        core::ptr::addr_of_mut!((*__src).c.control.appl_ptr)
                                                                    };
                                                                    __chk_user_ptr!();
                                                                    let mut __slate_asm_target: bool = false;
                                                                    unsafe {
                                                                        core::arch::asm!(
                                                                            "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                                            in(reg) __x_2,
                                                                            in(reg) __ptr as *mut __large_struct,
                                                                            label {
                                                                                __slate_asm_target = true;
                                                                            },
                                                                            options(nostack, att_syntax),
                                                                        );
                                                                    }
                                                                    if !__slate_asm_target {
                                                                        instrument_put_user__4!(__x_2, __ptr);
                                                                        if true {
                                                                            __x_1 = scontrol.avail_min as u64;
                                                                            let __ptr: *mut u64 = unsafe {
                                                                                core::ptr::addr_of_mut!((*__src).c.control.avail_min)
                                                                            };
                                                                            __chk_user_ptr!();
                                                                            let mut __slate_asm_target: bool = false;
                                                                            unsafe {
                                                                                core::arch::asm!(
                                                                                    "\n1:\tmovq {0:r},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                                                    in(reg) __x_1,
                                                                                    in(reg) __ptr as *mut __large_struct,
                                                                                    label {
                                                                                        __slate_asm_target = true;
                                                                                    },
                                                                                    options(nostack, att_syntax),
                                                                                );
                                                                            }
                                                                            if !__slate_asm_target {
                                                                                instrument_put_user__4!(__x_1, __ptr);
                                                                                if true {
                                                                                    __err_1 = 0;
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __uaccess_end!();
        }
        __v1 = __err_1;
    }
    if __v1 != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct snd_pcm_mmap_status32 {
    state: i32,
    pad1: i32,
    hw_ptr: u32,
    tstamp: __snd_timespec,
    suspended_state: i32,
    audio_tstamp: __snd_timespec,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_mmap_control32 {
    appl_ptr: u32,
    avail_min: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct snd_pcm_sync_ptr32 {
    flags: u32,
    s: __SlateRecord_pcm_native_c_3222,
    c: __SlateRecord_pcm_native_c_3226,
}

/// recalculate the boundary within 32bit
fn recalculate_boundary(runtime: *mut snd_pcm_runtime) -> u64 {
    let mut boundary: u64 = 0;
    let mut border: u64 = 0;
    let mut order: i32 = 0;
    if (unsafe { (*runtime).buffer_size }) == 0 {
        return 0;
    }
    border = 0x7fffffffu64.wrapping_sub(unsafe { (*runtime).buffer_size });
    if (unsafe { (*runtime).buffer_size }) > border {
        return unsafe { (*runtime).buffer_size };
    }
    order = __fls(border).wrapping_sub(__fls(unsafe { (*runtime).buffer_size })) as i32;
    boundary = (unsafe { (*runtime).buffer_size }) << order;
    if boundary <= border {
        return boundary;
    } else {
        return boundary / 2;
    }
}

fn snd_pcm_ioctl_sync_ptr_compat(
    substream: *mut snd_pcm_substream,
    src: *mut snd_pcm_sync_ptr32,
) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut status: *mut snd_pcm_mmap_status = core::ptr::null_mut();
    let mut control: *mut snd_pcm_mmap_control = core::ptr::null_mut();
    let mut sflags: u32 = 0;
    let mut scontrol: snd_pcm_mmap_control = snd_pcm_mmap_control::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(scontrol) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut sstatus: snd_pcm_mmap_status = snd_pcm_mmap_status::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sstatus) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 56usize) };
    }
    let mut boundary: u64 = 0;
    let mut err: i32 = 0;
    if snd_BUG_ON!(runtime.is_null()) != 0 {
        return EINVAL.wrapping_neg();
    }
    let mut __v1: i32;
    let mut __x_1: u32 = 0;
    let mut __x_2: u32 = 0;
    let mut __x_3: i32 = 0;
    let mut __x_4: i32 = 0;
    let mut __x_5: i32 = 0;
    let mut __x_6: i32 = 0;
    let mut __x_7: i32 = 0;
    let mut __x_8: u32 = 0;
    let mut __x: i32 = 0;
    let mut __err_1: i32 = 0;
    let mut __v2: i32 = 0;
    let mut scope: core::mem::MaybeUninit<__SlateRecord_pcm_h_677> = core::mem::MaybeUninit::uninit();
    let __slate_slot_3: *mut __SlateRecord_pcm_h_677 = core::ptr::addr_of_mut!(scope)
        as *mut __SlateRecord_pcm_h_677;
    let mut x_u8___1: u8 = 0;
    let mut __gu_val_1: u32 = 0;
    let mut x_u8___2: u8 = 0;
    let mut __gu_val_2: u32 = 0;
    let mut x_u8__: u8 = 0;
    let mut __gu_val: u32 = 0;
    let mut __err: i32 = 0;
    let __slate_cleanup_ptr_3 = __slate_slot_3;
    let __slate_cleanup_armed_3 = core::cell::Cell::new(false);
    let __slate_cleanup_3 = ::slate_support::Guard(
        &mut || {
            if __slate_cleanup_armed_3.get() {
                unsafe {
                    class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_3 as *mut _)
                };
            }
        },
    );
    __err = -14;
    let __src: *mut snd_pcm_sync_ptr32 = src;
    if user_access_begin(
        __src as *const (),
        core::mem::size_of::<snd_pcm_sync_ptr32>() as u64,
    ) {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val) as *mut u32)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
        __chk_user_ptr!();
        let mut __slate_asm_target: bool = false;
        unsafe {
            core::arch::asm!(
                "\n1:\tmovl ({1:r}),{0:e}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                lateout(reg) __gu_val,
                in(reg) core::ptr::addr_of_mut!((*__src).flags) as *mut __large_struct,
                label {
                    __slate_asm_target = true;
                },
                options(nostack, att_syntax),
            );
        }
        if !__slate_asm_target {
            instrument_get_user!(__gu_val);
            sflags = __gu_val as u32;
            if true {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val_2)
                    as *mut u32) as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize)
                };
                __chk_user_ptr!();
                let mut __slate_asm_target: bool = false;
                unsafe {
                    core::arch::asm!(
                        "\n1:\tmovl ({1:r}),{0:e}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                        lateout(reg) __gu_val_2,
                        in(reg) core::ptr::addr_of_mut!((*__src).c.control.appl_ptr)
                            as *mut __large_struct,
                        label {
                            __slate_asm_target = true;
                        },
                        options(nostack, att_syntax),
                    );
                }
                if !__slate_asm_target {
                    instrument_get_user!(__gu_val_2);
                    scontrol.appl_ptr = (__gu_val_2 as u32) as u64;
                    if true {
                        let __slate_auto_bytes = (core::ptr::addr_of_mut!(__gu_val_1)
                            as *mut u32) as *mut u8;
                        unsafe {
                            core::ptr::write_bytes(
                                __slate_auto_bytes.add(0usize),
                                0u8,
                                4usize,
                            )
                        };
                        __chk_user_ptr!();
                        let mut __slate_asm_target: bool = false;
                        unsafe {
                            core::arch::asm!(
                                "\n1:\tmovl ({1:r}),{0:e}\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                lateout(reg) __gu_val_1,
                                in(reg) core::ptr::addr_of_mut!((*__src).c.control.avail_min)
                                    as *mut __large_struct,
                                label {
                                    __slate_asm_target = true;
                                },
                                options(nostack, att_syntax),
                            );
                        }
                        if !__slate_asm_target {
                            instrument_get_user!(__gu_val_1);
                            scontrol.avail_min = (__gu_val_1 as u32) as u64;
                            if true {
                                __err = 0;
                            }
                        }
                    }
                }
            }
        }
        __uaccess_end!();
    }
    __v1 = __err;
    if __v1 != 0 {
        return EFAULT.wrapping_neg();
    } else {
        if sflags & (SNDRV_PCM_SYNC_PTR_HWSYNC as u32) != 0 {
            err = snd_pcm_hwsync(substream);
            if err < 0 {
                return err;
            }
        }
        status = unsafe { (*runtime).status };
        control = unsafe { (*runtime).control };
        boundary = recalculate_boundary(runtime);
        if boundary == 0 {
            boundary = 0x7fffffff;
        }
        unsafe {
            core::ptr::write(
                __slate_slot_3,
                class_pcm_stream_lock_irq_constructor(substream),
            )
        };
        __slate_cleanup_armed_3.set(true);
        if !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(unsafe { &(*__slate_slot_3) }),
        ) || !__is_cond_ptr__3!() {
            if true {
                // FIXME: we should consider the boundary for the sync from app
                if sflags & (SNDRV_PCM_SYNC_PTR_APPL as u32) == 0 {
                    err = unsafe {
                        pcm_lib_apply_appl_ptr(substream, scontrol.appl_ptr)
                    };
                    if err < 0 {
                        return err;
                    }
                } else {
                    scontrol.appl_ptr = (unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of!((*control).appl_ptr),
                        )
                    }) % boundary;
                }
                if sflags & (SNDRV_PCM_SYNC_PTR_AVAIL_MIN as u32) == 0 {
                    unsafe {
                        core::ptr::write_volatile(
                            core::ptr::addr_of_mut!((*control).avail_min),
                            scontrol.avail_min,
                        )
                    };
                } else {
                    scontrol.avail_min = unsafe {
                        core::ptr::read_volatile(
                            core::ptr::addr_of!((*control).avail_min),
                        )
                    };
                }
                sstatus.state = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).state))
                };
                sstatus.hw_ptr = (unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).hw_ptr))
                }) % boundary;
                sstatus.tstamp = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).tstamp))
                };
                sstatus.suspended_state = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of!((*status).suspended_state),
                    )
                };
                sstatus.audio_tstamp = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).audio_tstamp))
                };
            }
        }
        __slate_cleanup_armed_3.set(false);
        class_pcm_stream_lock_irq_destructor(__slate_slot_3 as *mut _);
        if sflags & (SNDRV_PCM_SYNC_PTR_APPL as u32) == 0 {
            snd_pcm_dma_buffer_sync(substream, SNDRV_DMA_SYNC_DEVICE);
        }
        __err_1 = -14;
        let __src: *mut snd_pcm_sync_ptr32 = src;
        if user_access_begin(
            __src as *const (),
            core::mem::size_of::<snd_pcm_sync_ptr32>() as u64,
        ) {
            __x = sstatus.state as i32;
            let __ptr: *mut i32 = unsafe {
                core::ptr::addr_of_mut!((*__src).s.status.state)
            };
            __chk_user_ptr!();
            let mut __slate_asm_target: bool = false;
            unsafe {
                core::arch::asm!(
                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                    in(reg) __x,
                    in(reg) __ptr as *mut __large_struct,
                    label {
                        __slate_asm_target = true;
                    },
                    options(nostack, att_syntax),
                );
            }
            if !__slate_asm_target {
                instrument_put_user!(__x, __ptr);
                if true {
                    __x_8 = sstatus.hw_ptr as u32;
                    let __ptr: *mut u32 = unsafe {
                        core::ptr::addr_of_mut!((*__src).s.status.hw_ptr)
                    };
                    __chk_user_ptr!();
                    let mut __slate_asm_target: bool = false;
                    unsafe {
                        core::arch::asm!(
                            "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                            in(reg) __x_8,
                            in(reg) __ptr as *mut __large_struct,
                            label {
                                __slate_asm_target = true;
                            },
                            options(nostack, att_syntax),
                        );
                    }
                    if !__slate_asm_target {
                        instrument_put_user__2!(__x_8, __ptr);
                        if true {
                            __x_7 = sstatus.tstamp.tv_sec as i32;
                            let __ptr: *mut i32 = unsafe {
                                core::ptr::addr_of_mut!((*__src).s.status.tstamp.tv_sec)
                            };
                            __chk_user_ptr!();
                            let mut __slate_asm_target: bool = false;
                            unsafe {
                                core::arch::asm!(
                                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                    in(reg) __x_7,
                                    in(reg) __ptr as *mut __large_struct,
                                    label {
                                        __slate_asm_target = true;
                                    },
                                    options(nostack, att_syntax),
                                );
                            }
                            if !__slate_asm_target {
                                instrument_put_user!(__x_7, __ptr);
                                if true {
                                    __x_6 = sstatus.tstamp.tv_nsec as i32;
                                    let __ptr: *mut i32 = unsafe {
                                        core::ptr::addr_of_mut!((*__src).s.status.tstamp.tv_nsec)
                                    };
                                    __chk_user_ptr!();
                                    let mut __slate_asm_target: bool = false;
                                    unsafe {
                                        core::arch::asm!(
                                            "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                            in(reg) __x_6,
                                            in(reg) __ptr as *mut __large_struct,
                                            label {
                                                __slate_asm_target = true;
                                            },
                                            options(nostack, att_syntax),
                                        );
                                    }
                                    if !__slate_asm_target {
                                        instrument_put_user!(__x_6, __ptr);
                                        if true {
                                            __x_5 = sstatus.suspended_state as i32;
                                            let __ptr: *mut i32 = unsafe {
                                                core::ptr::addr_of_mut!((*__src).s.status.suspended_state)
                                            };
                                            __chk_user_ptr!();
                                            let mut __slate_asm_target: bool = false;
                                            unsafe {
                                                core::arch::asm!(
                                                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                    in(reg) __x_5,
                                                    in(reg) __ptr as *mut __large_struct,
                                                    label {
                                                        __slate_asm_target = true;
                                                    },
                                                    options(nostack, att_syntax),
                                                );
                                            }
                                            if !__slate_asm_target {
                                                instrument_put_user!(__x_5, __ptr);
                                                if true {
                                                    __x_4 = sstatus.audio_tstamp.tv_sec as i32;
                                                    let __ptr: *mut i32 = unsafe {
                                                        core::ptr::addr_of_mut!((*__src).s.status.audio_tstamp.tv_sec)
                                                    };
                                                    __chk_user_ptr!();
                                                    let mut __slate_asm_target: bool = false;
                                                    unsafe {
                                                        core::arch::asm!(
                                                            "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                            in(reg) __x_4,
                                                            in(reg) __ptr as *mut __large_struct,
                                                            label {
                                                                __slate_asm_target = true;
                                                            },
                                                            options(nostack, att_syntax),
                                                        );
                                                    }
                                                    if !__slate_asm_target {
                                                        instrument_put_user!(__x_4, __ptr);
                                                        if true {
                                                            __x_3 = sstatus.audio_tstamp.tv_nsec as i32;
                                                            let __ptr: *mut i32 = unsafe {
                                                                core::ptr::addr_of_mut!((*__src).s.status.audio_tstamp.tv_nsec)
                                                            };
                                                            __chk_user_ptr!();
                                                            let mut __slate_asm_target: bool = false;
                                                            unsafe {
                                                                core::arch::asm!(
                                                                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                                    in(reg) __x_3,
                                                                    in(reg) __ptr as *mut __large_struct,
                                                                    label {
                                                                        __slate_asm_target = true;
                                                                    },
                                                                    options(nostack, att_syntax),
                                                                );
                                                            }
                                                            if !__slate_asm_target {
                                                                instrument_put_user!(__x_3, __ptr);
                                                                if true {
                                                                    __x_2 = scontrol.appl_ptr as u32;
                                                                    let __ptr: *mut u32 = unsafe {
                                                                        core::ptr::addr_of_mut!((*__src).c.control.appl_ptr)
                                                                    };
                                                                    __chk_user_ptr!();
                                                                    let mut __slate_asm_target: bool = false;
                                                                    unsafe {
                                                                        core::arch::asm!(
                                                                            "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                                            in(reg) __x_2,
                                                                            in(reg) __ptr as *mut __large_struct,
                                                                            label {
                                                                                __slate_asm_target = true;
                                                                            },
                                                                            options(nostack, att_syntax),
                                                                        );
                                                                    }
                                                                    if !__slate_asm_target {
                                                                        instrument_put_user__2!(__x_2, __ptr);
                                                                        if true {
                                                                            __x_1 = scontrol.avail_min as u32;
                                                                            let __ptr: *mut u32 = unsafe {
                                                                                core::ptr::addr_of_mut!((*__src).c.control.avail_min)
                                                                            };
                                                                            __chk_user_ptr!();
                                                                            let mut __slate_asm_target: bool = false;
                                                                            unsafe {
                                                                                core::arch::asm!(
                                                                                    "\n1:\tmovl {0:e},({1:r})\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long ({2}) - .\n .long 3 \n .popsection\n",
                                                                                    in(reg) __x_1,
                                                                                    in(reg) __ptr as *mut __large_struct,
                                                                                    label {
                                                                                        __slate_asm_target = true;
                                                                                    },
                                                                                    options(nostack, att_syntax),
                                                                                );
                                                                            }
                                                                            if !__slate_asm_target {
                                                                                instrument_put_user__2!(__x_1, __ptr);
                                                                                if true {
                                                                                    __err_1 = 0;
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __uaccess_end!();
        }
        __v2 = __err_1;
    }
    if __v2 != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn snd_pcm_tstamp(substream: *mut snd_pcm_substream, _arg: *mut i32) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut arg: i32 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") _arg as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    arg = __val_gu as i32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    if arg < 0 || arg > (SNDRV_PCM_TSTAMP_TYPE_LAST as i32) {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*runtime).tstamp_type = arg;
    }
    0
}

fn snd_pcm_xferi_frames_ioctl(
    substream: *mut snd_pcm_substream,
    _xferi: *mut snd_xferi,
) -> i32 {
    let mut xferi: snd_xferi = snd_xferi::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(xferi) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut result: i64 = 0;
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_OPEN {
        return EBADFD.wrapping_neg();
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i64 = 0;
    let mut __x: i64 = 0;
    let __ptr: *mut i64 = unsafe { core::ptr::addr_of_mut!((*_xferi).result) };
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t0,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t0 as i32;
    }
    instrument_put_user__3!(__x, __ptr);
    __v1 = __ret_pu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(xferi) as *mut (),
        _xferi as *const (),
        core::mem::size_of::<snd_xferi>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        result = snd_pcm_lib_write(substream, xferi.buf as *const (), xferi.frames);
    } else {
        result = snd_pcm_lib_read(substream, xferi.buf, xferi.frames);
    }
    let mut __v2: i64;
    might_fault();
    let mut __v3: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i64 = 0;
    let mut __x: i64 = result;
    let __ptr: *mut i64 = unsafe { core::ptr::addr_of_mut!((*_xferi).result) };
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t1,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t1 as i32;
    }
    instrument_put_user__3!(__x, __ptr);
    __v3 = __ret_pu as i64;
    __v2 = __v3;
    if __v2 != 0 {
        return EFAULT.wrapping_neg();
    }
    (if result < 0 { result } else { 0i64 }) as i32
}

fn snd_pcm_xfern_frames_ioctl(
    substream: *mut snd_pcm_substream,
    _xfern: *mut snd_xfern,
) -> i32 {
    let mut xfern: snd_xfern = snd_xfern::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(xfern) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut bufs: *mut () = core::ptr::null_mut::<()>();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(bufs) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut result: i64 = 0;
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_OPEN {
        return EBADFD.wrapping_neg();
    }
    if (unsafe { (*runtime).channels }) > 128 {
        return EINVAL.wrapping_neg();
    }
    let mut __v1: i64;
    might_fault();
    let mut __v2: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i64 = 0;
    let mut __x: i64 = 0;
    let __ptr: *mut i64 = unsafe { core::ptr::addr_of_mut!((*_xfern).result) };
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t0,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t0 as i32;
    }
    instrument_put_user__3!(__x, __ptr);
    __v2 = __ret_pu as i64;
    __v1 = __v2;
    if __v1 != 0 {
        return EFAULT.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(xfern) as *mut (),
        _xfern as *const (),
        core::mem::size_of::<snd_xfern>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    bufs = memdup_array_user(
        xfern.bufs as *const (),
        unsafe { (*runtime).channels as u64 },
        core::mem::size_of::<*mut ()>() as u64,
    );
    if IS_ERR(bufs as *const ()) {
        return PTR_ERR(bufs as *const ()) as i32;
    }
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        result = snd_pcm_lib_writev(substream, bufs as *mut *mut (), xfern.frames);
    } else {
        result = snd_pcm_lib_readv(substream, bufs as *mut *mut (), xfern.frames);
    }
    let mut __v3: i64;
    might_fault();
    let mut __v4: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i64 = 0;
    let mut __x: i64 = result;
    let __ptr: *mut i64 = unsafe { core::ptr::addr_of_mut!((*_xfern).result) };
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t1,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t1 as i32;
    }
    instrument_put_user__3!(__x, __ptr);
    __v4 = __ret_pu as i64;
    __v3 = __v4;
    if __v3 != 0 {
        return EFAULT.wrapping_neg();
    }
    (if result < 0 { result } else { 0i64 }) as i32
}

fn snd_pcm_rewind_ioctl(substream: *mut snd_pcm_substream, _frames: *mut u64) -> i32 {
    let mut frames: u64 = 0;
    let mut result: i64 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u64 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 8u64,
                inlateout("ax") _frames as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user__2!(__val_gu);
    frames = __val_gu as u64;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    let mut __v4: i64;
    might_fault();
    let mut __v5: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u64 = 0;
    let mut __x: u64 = 0;
    let __ptr: *mut u64 = _frames;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t1,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t1 as i32;
    }
    instrument_put_user__4!(__x, __ptr);
    __v5 = __ret_pu as i64;
    __v4 = __v5;
    if __v4 != 0 {
        return EFAULT.wrapping_neg();
    }
    result = snd_pcm_rewind(substream, frames);
    let mut __v6: i64;
    might_fault();
    let mut __v7: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u64 = 0;
    let mut __x: u64 = result as u64;
    let __ptr: *mut u64 = _frames;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t2: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t2,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t2 as i32;
    }
    instrument_put_user__4!(__x, __ptr);
    __v7 = __ret_pu as i64;
    __v6 = __v7;
    if __v6 != 0 {
        return EFAULT.wrapping_neg();
    }
    (if result < 0 { result } else { 0i64 }) as i32
}

fn snd_pcm_forward_ioctl(substream: *mut snd_pcm_substream, _frames: *mut u64) -> i32 {
    let mut frames: u64 = 0;
    let mut result: i64 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u64 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 8u64,
                inlateout("ax") _frames as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user__2!(__val_gu);
    frames = __val_gu as u64;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    let mut __v4: i64;
    might_fault();
    let mut __v5: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u64 = 0;
    let mut __x: u64 = 0;
    let __ptr: *mut u64 = _frames;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t1,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t1 as i32;
    }
    instrument_put_user__4!(__x, __ptr);
    __v5 = __ret_pu as i64;
    __v4 = __v5;
    if __v4 != 0 {
        return EFAULT.wrapping_neg();
    }
    result = snd_pcm_forward(substream, frames);
    let mut __v6: i64;
    might_fault();
    let mut __v7: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u64 = 0;
    let mut __x: u64 = result as u64;
    let __ptr: *mut u64 = _frames;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t2: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 8u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t2,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t2 as i32;
    }
    instrument_put_user__4!(__x, __ptr);
    __v7 = __ret_pu as i64;
    __v6 = __v7;
    if __v6 != 0 {
        return EFAULT.wrapping_neg();
    }
    (if result < 0 { result } else { 0i64 }) as i32
}

fn snd_pcm_common_ioctl(
    file: *mut file,
    substream: *mut snd_pcm_substream,
    cmd: u32,
    arg: *mut (),
) -> i32 {
    let pcm_file: *mut snd_pcm_file = unsafe {
        (*file).private_data as *mut snd_pcm_file
    };
    let mut res: i32 = 0;
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_DISCONNECTED {
        return EBADFD.wrapping_neg();
    }
    res = unsafe { snd_power_wait((*(*substream).pcm).card) };
    if res < 0 {
        return res;
    }
    match cmd {
        2147762432 => {
            let mut __v1: i64;
            might_fault();
            let mut __v2: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: i32 = 0;
            let mut __x: i32 = SNDRV_PCM_VERSION!();
            let __ptr: *mut i32 = arg as *mut i32;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t0: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 4u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t0,
                        in("ax") __val_pu,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t0 as i32;
            }
            instrument_put_user!(__x, __ptr);
            __v2 = __ret_pu as i64;
            __v1 = __v2;
            return if __v1 != 0 { EFAULT.wrapping_neg() } else { 0 };
        }
        2166374657 => {
            return snd_pcm_info_user(substream, arg as *mut snd_pcm_info);
        }
        1074020610 => {
            return 0; // just for compatibility
        }
        1074020611 => {
            return snd_pcm_tstamp(substream, arg as *mut i32);
        }
        1074020612 => {
            let mut __v3: i64;
            might_fault();
            let mut __v4: i64;
            let mut __ret_gu: i32 = 0;
            let mut __val_gu: u32 = 0;
            __chk_user_ptr!();
            {
                let __t1: u64;
                unsafe {
                    core::arch::asm!(
                        "call __get_user_{0}",
                        const 4u64,
                        inlateout("ax") (arg as *mut u32) as u64 => __t1,
                        lateout("dx") __val_gu,
                        options(att_syntax),
                    );
                }
                __ret_gu = __t1 as i32;
            }
            instrument_get_user!(__val_gu);
            unsafe {
                (*pcm_file).user_pversion = __val_gu as u32;
            }
            __v4 = __ret_gu as i64;
            __v3 = __v4;
            if __v3 != 0 {
                return EFAULT.wrapping_neg();
            }
            return 0;
        }
        3261088016 => {
            return snd_pcm_hw_refine_user(substream, arg as *mut snd_pcm_hw_params);
        }
        3261088017 => {
            return snd_pcm_hw_params_user(substream, arg as *mut snd_pcm_hw_params);
        }
        16658 => {
            return snd_pcm_hw_free(substream);
        }
        3230155027 => {
            return snd_pcm_sw_params_user(substream, arg as *mut snd_pcm_sw_params);
        }
        2154578208 => {
            return snd_pcm_status_user32(substream, arg as *mut snd_pcm_status32, false);
        }
        3228320036 => {
            return snd_pcm_status_user32(substream, arg as *mut snd_pcm_status32, true);
        }
        2157461792 => {
            return snd_pcm_status_user64(substream, arg as *mut snd_pcm_status64, false);
        }
        3231203620 => {
            return snd_pcm_status_user64(substream, arg as *mut snd_pcm_status64, true);
        }
        2149073202 => {
            return snd_pcm_channel_info_user(
                substream,
                arg as *mut snd_pcm_channel_info,
            );
        }
        16704 => {
            return snd_pcm_prepare(substream, file);
        }
        16705 => {
            return snd_pcm_reset(substream);
        }
        16706 => {
            return snd_pcm_start_lock_irq(substream);
        }
        1074020704 => {
            return snd_pcm_link(substream, (arg as u64) as i32);
        }
        16737 => {
            return snd_pcm_unlink(substream);
        }
        16711 => {
            return snd_pcm_resume(substream);
        }
        16712 => {
            return snd_pcm_xrun(substream);
        }
        16674 => {
            return snd_pcm_hwsync(substream);
        }
        2148024609 => {
            let mut delay: i64 = 0;
            let res: *mut i64 = arg as *mut i64;
            let mut err: i32 = 0;
            err = snd_pcm_delay(substream, core::ptr::addr_of_mut!(delay));
            if err != 0 {
                return err;
            }
            let mut __v7: i64;
            might_fault();
            let mut __v8: i64;
            let mut __ret_pu: i32 = 0;
            let mut __ptr_pu: *mut () = core::ptr::null_mut();
            let mut __val_pu: i64 = 0;
            let mut __x: i64 = delay;
            let __ptr: *mut i64 = res;
            __chk_user_ptr!();
            __ptr_pu = __ptr as *mut ();
            __val_pu = __x;
            {
                let __t2: u64;
                unsafe {
                    core::arch::asm!(
                        "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                        const 8u64,
                        out(reg) _,
                        inlateout("cx") __ptr_pu as u64 => __t2,
                        in("ax") __val_pu,
                        options(att_syntax),
                    );
                }
                __ret_pu = __t2 as i32;
            }
            instrument_put_user__3!(__x, __ptr);
            __v8 = __ret_pu as i64;
            __v7 = __v8;
            if __v7 != 0 {
                return EFAULT.wrapping_neg();
            }
            return 0;
        }
        3229892899 => {
            return snd_pcm_ioctl_sync_ptr_compat(
                substream,
                arg as *mut snd_pcm_sync_ptr32,
            );
        }
        3230155043 => {
            return snd_pcm_sync_ptr(substream, arg as *mut snd_pcm_sync_ptr);
        }
        16708 => {
            return snd_pcm_drain(substream, file);
        }
        16707 => {
            return snd_pcm_drop(substream);
        }
        1074020677 => {
            return snd_pcm_pause_lock_irq(substream, (arg as u64) != 0);
        }
        1075331408 | 2149073233 => {
            return snd_pcm_xferi_frames_ioctl(substream, arg as *mut snd_xferi);
        }
        1075331410 | 2149073235 => {
            return snd_pcm_xfern_frames_ioctl(substream, arg as *mut snd_xfern);
        }
        1074282822 => {
            return snd_pcm_rewind_ioctl(substream, arg as *mut u64);
        }
        1074282825 => {
            return snd_pcm_forward_ioctl(substream, arg as *mut u64);
        }
        _ => {}
    }
    unsafe {
        pcm_dbg__3!(
            (*substream).pcm,
            c"unknown ioctl = 0x%x\n".as_ptr() as *mut u8,
            cmd
        );
    }
    ENOTTY.wrapping_neg()
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_ioctl")]
extern "C" fn snd_pcm_ioctl(file: *mut file, cmd: u32, arg: u64) -> i64 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    if cmd >> 8i32 & 0xff != (b'A' as u32) {
        return ENOTTY.wrapping_neg() as i64;
    }
    snd_pcm_common_ioctl(file, unsafe { (*pcm_file).substream }, cmd, arg as *mut ())
        as i64
}

/// snd_pcm_kernel_ioctl - Execute PCM ioctl in the kernel-space
/// @substream: PCM substream
/// @cmd: IOCTL cmd
/// @arg: IOCTL argument
///
/// The function is provided primarily for OSS layer and USB gadget drivers,
/// and it allows only the limited set of ioctls (hw_params, sw_params,
/// prepare, start, drain, drop, forward).
///
/// Return: zero if successful, or a negative error code
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_kernel_ioctl")]
extern "C" fn snd_pcm_kernel_ioctl(
    substream: *mut snd_pcm_substream,
    cmd: u32,
    arg: *mut (),
) -> i32 {
    let frames: *mut u64 = arg as *mut u64;
    let mut result: i64 = 0;
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_DISCONNECTED {
        return EBADFD.wrapping_neg();
    }
    match cmd {
        1074282825 => {
            // provided only for OSS; capture-only and no value returned
            if (unsafe { (*substream).stream }) != (SNDRV_PCM_STREAM_CAPTURE as i32) {
                return EINVAL.wrapping_neg();
            }
            result = snd_pcm_forward(substream, unsafe { *frames });
            return (if result < 0 { result } else { 0i64 }) as i32;
        }
        3261088017 => {
            return snd_pcm_hw_params(substream, arg as *mut snd_pcm_hw_params);
        }
        3230155027 => {
            return snd_pcm_sw_params(substream, arg as *mut snd_pcm_sw_params);
        }
        16704 => {
            return snd_pcm_prepare(substream, core::ptr::null_mut::<file>());
        }
        16706 => {
            return snd_pcm_start_lock_irq(substream);
        }
        16708 => {
            return snd_pcm_drain(substream, core::ptr::null_mut::<file>());
        }
        16707 => {
            return snd_pcm_drop(substream);
        }
        2148024609 => {
            return snd_pcm_delay(substream, frames as *mut i64);
        }
        _ => {
            return EINVAL.wrapping_neg();
        }
    }
    unsafe { core::mem::zeroed() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_kernel_ioctl_570: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, u32, *mut ()) -> i32>, *mut ()>(
        Some(snd_pcm_kernel_ioctl),
    )
};

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_read")]
extern "C" fn snd_pcm_read(
    file: *mut file,
    buf: *mut u8,
    mut count: u64,
    offset: *mut i64,
) -> i64 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut result: i64 = 0;
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg() as i64;
    }
    runtime = unsafe { (*substream).runtime };
    if snd_pcm_state_open_or_disconnected(substream) {
        return EBADFD.wrapping_neg() as i64;
    }
    if frame_aligned(runtime, count as i64) == 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    count = bytes_to_frames(runtime, count as i64) as u64;
    result = snd_pcm_lib_read(substream, buf as *mut (), count);
    if result > 0 {
        result = frames_to_bytes(runtime, result);
    }
    result
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_write")]
extern "C" fn snd_pcm_write(
    file: *mut file,
    buf: *const u8,
    mut count: u64,
    offset: *mut i64,
) -> i64 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut result: i64 = 0;
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg() as i64;
    }
    runtime = unsafe { (*substream).runtime };
    if snd_pcm_state_open_or_disconnected(substream) {
        return EBADFD.wrapping_neg() as i64;
    }
    if frame_aligned(runtime, count as i64) == 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    count = bytes_to_frames(runtime, count as i64) as u64;
    result = snd_pcm_lib_write(substream, buf as *const (), count);
    if result > 0 {
        result = frames_to_bytes(runtime, result);
    }
    result
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_readv")]
extern "C" fn snd_pcm_readv(iocb: *mut kiocb, to: *mut iov_iter) -> i64 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut result: i64 = 0;
    let mut i: u64 = 0;
    let mut frames: u64 = 0;
    let mut iov: *const iovec = iter_iov(to as *const iov_iter);
    pcm_file = unsafe { (*(*iocb).ki_filp).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg() as i64;
    }
    runtime = unsafe { (*substream).runtime };
    if snd_pcm_state_open_or_disconnected(substream) {
        return EBADFD.wrapping_neg() as i64;
    }
    if !user_backed_iter(to as *const iov_iter) {
        return EINVAL.wrapping_neg() as i64;
    }
    if (unsafe { (*to).__slate_anon_5.nr_segs }) > 1024
        || unsafe { (*to).__slate_anon_5.nr_segs != ((*runtime).channels as u64) } {
        return EINVAL.wrapping_neg() as i64;
    }
    if frame_aligned(runtime, unsafe { (*iov).iov_len as i64 }) == 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    frames = bytes_to_samples(runtime, unsafe { (*iov).iov_len as i64 }) as u64;
    let mut bufs: *mut *mut () = core::ptr::null_mut();
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(bufs) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __v2: *mut ();
    let mut __v3: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            _kmalloc_array_noprof(
                (*to).__slate_anon_5.nr_segs,
                core::mem::size_of::<*mut ()>() as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                *{
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                },
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            _kmalloc_array_noprof(
                (*to).__slate_anon_5.nr_segs,
                core::mem::size_of::<*mut ()>() as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                *{
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                },
            )
        };
    }
    __v3 = _res;
    __v2 = __v3;
    bufs = __v2 as *mut *mut ();
    if ::slate_support::opaque_is_null(bufs) {
        return ENOMEM.wrapping_neg() as i64;
    }
    i = 0;
    while i < unsafe { (*to).__slate_anon_5.nr_segs } {
        unsafe {
            *bufs.wrapping_offset(i as isize) = (*iov).iov_base;
        }
        iov = iov.wrapping_offset(1 as isize);
        i = i.wrapping_add(1);
    }
    result = snd_pcm_lib_readv(substream, bufs, frames);
    if result > 0 {
        result = frames_to_bytes(runtime, result);
    }
    result
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_writev")]
extern "C" fn snd_pcm_writev(iocb: *mut kiocb, from: *mut iov_iter) -> i64 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut result: i64 = 0;
    let mut i: u64 = 0;
    let mut frames: u64 = 0;
    let mut iov: *const iovec = iter_iov(from as *const iov_iter);
    pcm_file = unsafe { (*(*iocb).ki_filp).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg() as i64;
    }
    runtime = unsafe { (*substream).runtime };
    if snd_pcm_state_open_or_disconnected(substream) {
        return EBADFD.wrapping_neg() as i64;
    }
    if !user_backed_iter(from as *const iov_iter) {
        return EINVAL.wrapping_neg() as i64;
    }
    if (unsafe { (*from).__slate_anon_5.nr_segs }) > 128
        || unsafe { (*from).__slate_anon_5.nr_segs != ((*runtime).channels as u64) }
        || frame_aligned(runtime, unsafe { (*iov).iov_len as i64 }) == 0 {
        return EINVAL.wrapping_neg() as i64;
    }
    frames = bytes_to_samples(runtime, unsafe { (*iov).iov_len as i64 }) as u64;
    let mut bufs: *mut *mut () = core::ptr::null_mut();
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(bufs) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_1 as *mut _),
    );
    let mut __v2: *mut ();
    let mut __v3: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = unsafe {
            _kmalloc_array_noprof(
                (*from).__slate_anon_5.nr_segs,
                core::mem::size_of::<*mut ()>() as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                *{
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
                },
            )
        };
        alloc_tag_restore!();
    } else {
        _res = unsafe {
            _kmalloc_array_noprof(
                (*from).__slate_anon_5.nr_segs,
                core::mem::size_of::<*mut ()>() as u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                *{
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                },
            )
        };
    }
    __v3 = _res;
    __v2 = __v3;
    bufs = __v2 as *mut *mut ();
    if ::slate_support::opaque_is_null(bufs) {
        return ENOMEM.wrapping_neg() as i64;
    }
    i = 0;
    while i < unsafe { (*from).__slate_anon_5.nr_segs } {
        unsafe {
            *bufs.wrapping_offset(i as isize) = (*iov).iov_base;
        }
        iov = iov.wrapping_offset(1 as isize);
        i = i.wrapping_add(1);
    }
    result = snd_pcm_lib_writev(substream, bufs, frames);
    if result > 0 {
        result = frames_to_bytes(runtime, result);
    }
    result
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_poll")]
extern "C" fn snd_pcm_poll(file: *mut file, wait: *mut poll_table_struct) -> u32 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut mask: u32 = 0;
    let mut ok: u32 = 0;
    let mut avail: u64 = 0;
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        ok = EPOLLOUT | EPOLLWRNORM;
    } else {
        ok = EPOLLIN | EPOLLRDNORM;
    }
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ok | EPOLLERR;
    }
    runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_DISCONNECTED {
        return ok | EPOLLERR;
    }
    poll_wait(file, unsafe { core::ptr::addr_of_mut!((*runtime).sleep) }, wait);
    mask = 0;
    let mut __UNIQUE_ID_guard_571: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
        substream,
    );
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_571) as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_1 as *mut _),
    );
    avail = snd_pcm_avail(substream);
    match unsafe { (*runtime).state } {
        2 | 3 | 6 => {
            if avail >= unsafe { (*(*runtime).control).avail_min } {
                mask = ok;
            }
        }
        5 => {
            if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_CAPTURE as i32) {
                mask = ok;
                if avail == 0 {
                    mask |= EPOLLERR;
                }
            }
        }
        _ => {
            mask = ok | EPOLLERR;
        }
    }
    mask
}

// mmap support
/// Only on coherent architectures, we can mmap the status and the control records
/// for effcient data transfer.  On others, we have to use HWSYNC ioctl...
///
/// mmap status record
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap_status_fault")]
extern "C" fn snd_pcm_mmap_status_fault(vmf: *mut vm_fault) -> u32 {
    let substream: *mut snd_pcm_substream = unsafe {
        (*(*vmf).__slate_anon_0.vma).vm_private_data as *mut snd_pcm_substream
    };
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(substream) {
        return VM_FAULT_SIGBUS;
    }
    runtime = unsafe { (*substream).runtime };
    unsafe {
        (*vmf).page = virt_to_page!((*runtime).status);
    }
    get_page(unsafe { (*vmf).page });
    0
}

static snd_pcm_vm_ops_status: __SlateConst<vm_operations_struct> = __SlateConst(
    vm_operations_struct {
        fault: Some(snd_pcm_mmap_status_fault),
        ..vm_operations_struct::ZERO
    },
);

fn snd_pcm_mmap_status(
    substream: *mut snd_pcm_substream,
    file: *mut file,
    area: *mut vm_area_struct,
) -> i32 {
    let mut size: i64 = 0;
    if (unsafe { (*area).__slate_anon_3.vm_flags }) & VM_READ!() == 0 {
        return EINVAL.wrapping_neg();
    }
    size = unsafe {
        (*area).__slate_anon_0.__slate_anon_0.vm_end
            .wrapping_sub((*area).__slate_anon_0.__slate_anon_0.vm_start) as i64
    };
    if (size as u64) != PAGE_ALIGN!(core::mem::size_of::<snd_pcm_mmap_status>() as u64) {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*area).vm_ops = core::ptr::addr_of!(snd_pcm_vm_ops_status.0);
        (*area).vm_private_data = substream as *mut ();
    }
    vm_flags_mod(area, VM_DONTEXPAND!() | VM_DONTDUMP!(), VM_WRITE!() | VM_MAYWRITE!());
    0
}

/// mmap control record
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap_control_fault")]
extern "C" fn snd_pcm_mmap_control_fault(vmf: *mut vm_fault) -> u32 {
    let substream: *mut snd_pcm_substream = unsafe {
        (*(*vmf).__slate_anon_0.vma).vm_private_data as *mut snd_pcm_substream
    };
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(substream) {
        return VM_FAULT_SIGBUS;
    }
    runtime = unsafe { (*substream).runtime };
    unsafe {
        (*vmf).page = virt_to_page!((*runtime).control);
    }
    get_page(unsafe { (*vmf).page });
    0
}

static snd_pcm_vm_ops_control: __SlateConst<vm_operations_struct> = __SlateConst(
    vm_operations_struct {
        fault: Some(snd_pcm_mmap_control_fault),
        ..vm_operations_struct::ZERO
    },
);

fn snd_pcm_mmap_control(
    substream: *mut snd_pcm_substream,
    file: *mut file,
    area: *mut vm_area_struct,
) -> i32 {
    let mut size: i64 = 0;
    if (unsafe { (*area).__slate_anon_3.vm_flags }) & VM_READ!() == 0 {
        return EINVAL.wrapping_neg();
    }
    size = unsafe {
        (*area).__slate_anon_0.__slate_anon_0.vm_end
            .wrapping_sub((*area).__slate_anon_0.__slate_anon_0.vm_start) as i64
    };
    if (size as u64)
        != PAGE_ALIGN!(core::mem::size_of::<snd_pcm_mmap_control>() as u64) {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*area).vm_ops = core::ptr::addr_of!(snd_pcm_vm_ops_control.0);
        (*area).vm_private_data = substream as *mut ();
    }
    vm_flags_set(area, VM_DONTEXPAND!() | VM_DONTDUMP!());
    0
}

fn pcm_status_mmap_allowed(pcm_file: *mut snd_pcm_file) -> bool {
    // If drivers require the explicit sync (typically for non-coherent
    // pages), we have to disable the mmap of status and control data
    // to enforce the control via SYNC_PTR ioctl.
    if (unsafe { (*(*(*pcm_file).substream).runtime).hw.info })
        & (SNDRV_PCM_INFO_EXPLICIT_SYNC as u32) != 0 {
        return false;
    }
    // See pcm_control_mmap_allowed() below.
    // Since older alsa-lib requires both status and control mmaps to be
    // coupled, we have to disable the status mmap for old alsa-lib, too.
    if (unsafe { (*pcm_file).user_pversion })
        < (SNDRV_PROTOCOL_VERSION!(2i32, 0i32, 14i32) as u32)
        && (unsafe { (*(*(*pcm_file).substream).runtime).hw.info })
            & (SNDRV_PCM_INFO_SYNC_APPLPTR as u32) != 0 {
        return false;
    }
    true
}

fn pcm_control_mmap_allowed(pcm_file: *mut snd_pcm_file) -> bool {
    if (unsafe { (*pcm_file).no_compat_mmap }) != 0 {
        return false;
    }
    // see above
    if (unsafe { (*(*(*pcm_file).substream).runtime).hw.info })
        & (SNDRV_PCM_INFO_EXPLICIT_SYNC as u32) != 0 {
        return false;
    }
    // Disallow the control mmap when SYNC_APPLPTR flag is set;
    // it enforces the user-space to fall back to snd_pcm_sync_ptr(),
    // thus it effectively assures the manual update of appl_ptr.
    if (unsafe { (*(*(*pcm_file).substream).runtime).hw.info })
        & (SNDRV_PCM_INFO_SYNC_APPLPTR as u32) != 0 {
        return false;
    }
    true
}

/// snd_pcm_mmap_data_open - increase the mmap counter
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap_data_open")]
extern "C" fn snd_pcm_mmap_data_open(area: *mut vm_area_struct) {
    let substream: *mut snd_pcm_substream = unsafe {
        (*area).vm_private_data as *mut snd_pcm_substream
    };
    atomic_inc(unsafe { core::ptr::addr_of_mut!((*substream).mmap_count) });
}

/// snd_pcm_mmap_data_close - decrease the mmap counter
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap_data_close")]
extern "C" fn snd_pcm_mmap_data_close(area: *mut vm_area_struct) {
    let substream: *mut snd_pcm_substream = unsafe {
        (*area).vm_private_data as *mut snd_pcm_substream
    };
    atomic_dec(unsafe { core::ptr::addr_of_mut!((*substream).mmap_count) });
}

/// fault callback for mmapping a RAM page
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap_data_fault")]
extern "C" fn snd_pcm_mmap_data_fault(vmf: *mut vm_fault) -> u32 {
    let substream: *mut snd_pcm_substream = unsafe {
        (*(*vmf).__slate_anon_0.vma).vm_private_data as *mut snd_pcm_substream
    };
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut offset: u64 = 0;
    let mut page: *mut page = core::ptr::null_mut();
    let mut dma_bytes: u64 = 0;
    if ::slate_support::opaque_is_null(substream) {
        return VM_FAULT_SIGBUS;
    }
    runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_DISCONNECTED {
        return VM_FAULT_SIGBUS;
    }
    offset = (unsafe { (*vmf).__slate_anon_0.pgoff }) << PAGE_SHIFT;
    dma_bytes = unsafe { PAGE_ALIGN!((*runtime).dma_bytes) };
    if offset > dma_bytes.wrapping_sub(PAGE_SIZE!()) {
        return VM_FAULT_SIGBUS;
    }
    if (unsafe { (*(*substream).ops).page }) != None {
        page = unsafe { (*(*substream).ops).page.unwrap()(substream, offset) };
    } else {
        if ::slate_support::opaque_is_null(snd_pcm_get_dma_buf!(substream)) {
            let mut __v0: i64;
            let __ret_warn_on: i32 = ::slate_support::opaque_is_null(
                unsafe { (*runtime).dma_area },
            ) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
                unsafe {
                    core::arch::asm!(
                        "572: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 572b - ., 3; .popsection\n# {0}",
                        const 572i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_snd_pcm_mmap_data_fault_1,
                        sym __slate_asm_string_snd_pcm_mmap_data_fault_2,
                        const 3930i32,
                        const 2307i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "573: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 573b - ., 4; .popsection\n# {0}",
                        const 573i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            __v0 = (__ret_warn_on != 0) as i64;
            if __v0 != 0 {
                return VM_FAULT_SIGBUS;
            }
            page = unsafe {
                virt_to_page!((*runtime).dma_area.wrapping_offset(offset as isize))
            };
        } else {
            page = unsafe {
                snd_sgbuf_get_page(snd_pcm_get_dma_buf!(substream), offset)
            };
        }
    }
    if ::slate_support::opaque_is_null(page) {
        return VM_FAULT_SIGBUS;
    }
    get_page(page);
    unsafe {
        (*vmf).page = page;
    }
    0
}

static snd_pcm_vm_ops_data: __SlateConst<vm_operations_struct> = __SlateConst(
    vm_operations_struct {
        open: Some(snd_pcm_mmap_data_open),
        close: Some(snd_pcm_mmap_data_close),
        ..vm_operations_struct::ZERO
    },
);

static snd_pcm_vm_ops_data_fault: __SlateConst<vm_operations_struct> = __SlateConst(
    vm_operations_struct {
        open: Some(snd_pcm_mmap_data_open),
        close: Some(snd_pcm_mmap_data_close),
        fault: Some(snd_pcm_mmap_data_fault),
        ..vm_operations_struct::ZERO
    },
);

// mmap the DMA buffer on RAM
/// snd_pcm_lib_default_mmap - Default PCM data mmap function
/// @substream: PCM substream
/// @area: VMA
///
/// This is the default mmap handler for PCM data.  When mmap pcm_ops is NULL,
/// this function is invoked implicitly.
///
/// Return: zero if successful, or a negative error code
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_lib_default_mmap")]
extern "C" fn snd_pcm_lib_default_mmap(
    substream: *mut snd_pcm_substream,
    area: *mut vm_area_struct,
) -> i32 {
    vm_flags_set(area, VM_DONTEXPAND!() | VM_DONTDUMP!());
    if (unsafe { (*(*substream).ops).page }) == None
        && (unsafe { snd_dma_buffer_mmap(snd_pcm_get_dma_buf!(substream), area) }) == 0 {
        return 0;
    }
    // mmap with fault handler
    unsafe {
        (*area).vm_ops = core::ptr::addr_of!(snd_pcm_vm_ops_data_fault.0);
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_lib_default_mmap_574: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut vm_area_struct) -> i32>, *mut ()>(
        Some(snd_pcm_lib_default_mmap),
    )
};

/// mmap the DMA buffer on I/O memory area
///
/// snd_pcm_lib_mmap_iomem - Default PCM data mmap function for I/O mem
/// @substream: PCM substream
/// @area: VMA
///
/// When your hardware uses the iomapped pages as the hardware buffer and
/// wants to mmap it, pass this function as mmap pcm_ops.  Note that this
/// is supposed to work only on limited architectures.
///
/// Return: zero if successful, or a negative error code
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_lib_mmap_iomem")]
extern "C" fn snd_pcm_lib_mmap_iomem(
    substream: *mut snd_pcm_substream,
    area: *mut vm_area_struct,
) -> i32 {
    let mut __slate_compound_1: pgprot = unsafe { core::mem::zeroed() };
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let __v0: pgprot = if (unsafe {
        boot_cpu_data.__slate_anon_0.__slate_anon_0.x86 as i32
    }) > 3 {
        unsafe {
            *{
                __slate_compound_1 = pgprot {
                    pgprot: pgprot_val!((*area).vm_page_prot)
                        | cachemode2protval(_PAGE_CACHE_MODE_UC_MINUS),
                };
                core::ptr::addr_of_mut!(__slate_compound_1)
            }
        }
    } else {
        unsafe { (*area).vm_page_prot }
    };
    unsafe {
        (*area).vm_page_prot = __v0;
    }
    unsafe { vm_iomap_memory(area, (*runtime).dma_addr, (*runtime).dma_bytes) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_lib_mmap_iomem_575: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut vm_area_struct) -> i32>, *mut ()>(
        Some(snd_pcm_lib_mmap_iomem),
    )
};

/// mmap DMA buffer
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap_data")]
extern "C" fn snd_pcm_mmap_data(
    substream: *mut snd_pcm_substream,
    file: *mut file,
    area: *mut vm_area_struct,
) -> i32 {
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut size: i64 = 0;
    let mut offset: u64 = 0;
    let mut dma_bytes: u64 = 0;
    let mut err: i32 = 0;
    if (unsafe { (*substream).stream }) == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        if (unsafe { (*area).__slate_anon_3.vm_flags }) & (VM_WRITE!() | VM_READ!())
            == 0 {
            return EINVAL.wrapping_neg();
        }
    } else {
        if (unsafe { (*area).__slate_anon_3.vm_flags }) & VM_READ!() == 0 {
            return EINVAL.wrapping_neg();
        }
    }
    runtime = unsafe { (*substream).runtime };
    // don't race with buffer reallocation in hw_params/hw_free
    if !atomic_inc_unless_negative(
        unsafe { core::ptr::addr_of_mut!((*runtime).buffer_accessing) },
    ) {
        return EBUSY.wrapping_neg();
    }
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_OPEN {
        err = EBADFD.wrapping_neg();
    } else {
        if (unsafe { (*runtime).info }) & (SNDRV_PCM_INFO_MMAP as u32) == 0 {
            err = ENXIO.wrapping_neg();
        } else {
            if (unsafe { (*runtime).access }) == SNDRV_PCM_ACCESS_RW_INTERLEAVED
                || (unsafe { (*runtime).access }) == SNDRV_PCM_ACCESS_RW_NONINTERLEAVED {
                err = EINVAL.wrapping_neg();
            } else {
                size = unsafe {
                    (*area).__slate_anon_0.__slate_anon_0.vm_end
                        .wrapping_sub((*area).__slate_anon_0.__slate_anon_0.vm_start)
                        as i64
                };
                offset = (unsafe { (*area).vm_pgoff }) << PAGE_SHIFT;
                dma_bytes = unsafe { PAGE_ALIGN!((*runtime).dma_bytes) };
                if (size as u64) > dma_bytes {
                    err = EINVAL.wrapping_neg();
                } else {
                    if offset > dma_bytes.wrapping_sub(size as u64) {
                        err = EINVAL.wrapping_neg();
                    } else {
                        unsafe {
                            (*area).vm_ops = core::ptr::addr_of!(snd_pcm_vm_ops_data.0);
                            (*area).vm_private_data = substream as *mut ();
                        }
                        if (unsafe { (*(*substream).ops).mmap }) != None {
                            err = unsafe {
                                (*(*substream).ops).mmap.unwrap()(substream, area)
                            };
                        } else {
                            err = snd_pcm_lib_default_mmap(substream, area);
                        }
                        if err == 0 {
                            atomic_inc(
                                unsafe { core::ptr::addr_of_mut!((*substream).mmap_count) },
                            );
                        }
                    }
                }
            }
        }
    }
    atomic_dec(unsafe { core::ptr::addr_of_mut!((*runtime).buffer_accessing) });
    err
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_snd_pcm_mmap_data_576: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut snd_pcm_substream, *mut file, *mut vm_area_struct) -> i32>, *mut ()>(
        Some(snd_pcm_mmap_data),
    )
};

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_mmap")]
extern "C" fn snd_pcm_mmap(file: *mut file, area: *mut vm_area_struct) -> i32 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut offset: u64 = 0;
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    if (unsafe { (*(*substream).runtime).state }) == SNDRV_PCM_STATE_DISCONNECTED {
        return EBADFD.wrapping_neg();
    }
    offset = (unsafe { (*area).vm_pgoff }) << PAGE_SHIFT;
    match offset {
        2147483648 => {
            if (unsafe { (*pcm_file).no_compat_mmap }) != 0 || IS_ENABLED__2!() == 0 {
                return ENXIO.wrapping_neg();
            }
            if !pcm_status_mmap_allowed(pcm_file) {
                return ENXIO.wrapping_neg();
            }
            return snd_pcm_mmap_status(substream, file, area);
        }
        2181038080 => {
            if !pcm_status_mmap_allowed(pcm_file) {
                return ENXIO.wrapping_neg();
            }
            return snd_pcm_mmap_status(substream, file, area);
        }
        2164260864 => {
            if (unsafe { (*pcm_file).no_compat_mmap }) != 0 || IS_ENABLED__2!() == 0 {
                return ENXIO.wrapping_neg();
            }
            if !pcm_control_mmap_allowed(pcm_file) {
                return ENXIO.wrapping_neg();
            }
            return snd_pcm_mmap_control(substream, file, area);
        }
        2197815296 => {
            if !pcm_control_mmap_allowed(pcm_file) {
                return ENXIO.wrapping_neg();
            }
            return snd_pcm_mmap_control(substream, file, area);
        }
        _ => {
            return snd_pcm_mmap_data(substream, file, area);
        }
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_fasync")]
extern "C" fn snd_pcm_fasync(fd: i32, file: *mut file, on: i32) -> i32 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    substream = unsafe { (*pcm_file).substream };
    if PCM_RUNTIME_CHECK!(substream) != 0 {
        return ENXIO.wrapping_neg();
    }
    runtime = unsafe { (*substream).runtime };
    if (unsafe { (*runtime).state }) == SNDRV_PCM_STATE_DISCONNECTED {
        return EBADFD.wrapping_neg();
    }
    unsafe {
        snd_fasync_helper(fd, file, on, core::ptr::addr_of_mut!((*runtime).fasync))
    }
}

fn snd_pcm_ioctl_delay_compat(substream: *mut snd_pcm_substream, src: *mut i32) -> i32 {
    let mut delay: i64 = 0;
    let mut err: i32 = 0;
    err = snd_pcm_delay(substream, core::ptr::addr_of_mut!(delay));
    if err != 0 {
        return err;
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i32 = 0;
    let mut __x: i32 = delay as i32;
    let __ptr: *mut i32 = src;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 4u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t0,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t0 as i32;
    }
    instrument_put_user!(__x, __ptr);
    __v1 = __ret_pu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn snd_pcm_ioctl_rewind_compat(substream: *mut snd_pcm_substream, src: *mut u32) -> i32 {
    let mut frames: u64 = 0;
    let mut err: i32 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") src as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    frames = (__val_gu as u32) as u64;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    err = snd_pcm_rewind(substream, frames) as i32;
    let mut __v4: i64;
    might_fault();
    let mut __v5: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u32 = 0;
    let mut __x: u32 = err as u32;
    let __ptr: *mut u32 = src;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 4u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t1,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t1 as i32;
    }
    instrument_put_user__2!(__x, __ptr);
    __v5 = __ret_pu as i64;
    __v4 = __v5;
    if __v4 != 0 {
        return EFAULT.wrapping_neg();
    }
    if err < 0 { err } else { 0 }
}

fn snd_pcm_ioctl_forward_compat(
    substream: *mut snd_pcm_substream,
    src: *mut u32,
) -> i32 {
    let mut frames: u64 = 0;
    let mut err: i32 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") src as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    frames = (__val_gu as u32) as u64;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    err = snd_pcm_forward(substream, frames) as i32;
    let mut __v4: i64;
    might_fault();
    let mut __v5: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u32 = 0;
    let mut __x: u32 = err as u32;
    let __ptr: *mut u32 = src;
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t1: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 4u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t1,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t1 as i32;
    }
    instrument_put_user__2!(__x, __ptr);
    __v5 = __ret_pu as i64;
    __v4 = __v5;
    if __v4 != 0 {
        return EFAULT.wrapping_neg();
    }
    if err < 0 { err } else { 0 }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_hw_params32 {
    flags: u32,
    masks: [snd_mask; 3],
    mres: [snd_mask; 5],
    intervals: [snd_interval; 12],
    ires: [snd_interval; 9],
    rmask: u32,
    cmask: u32,
    info: u32,
    msbits: u32,
    rate_num: u32,
    rate_den: u32,
    fifo_size: u32,
    reserved: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_sw_params32 {
    tstamp_mode: i32,
    period_step: u32,
    sleep_min: u32,
    avail_min: u32,
    xfer_align: u32,
    start_threshold: u32,
    stop_threshold: u32,
    silence_threshold: u32,
    silence_size: u32,
    boundary: u32,
    proto: u32,
    tstamp_type: u32,
    reserved: [u8; 56],
}

fn snd_pcm_ioctl_sw_params_compat(
    substream: *mut snd_pcm_substream,
    src: *mut snd_pcm_sw_params32,
) -> i32 {
    let mut params: snd_pcm_sw_params = snd_pcm_sw_params::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(params) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 136usize) };
    }
    let mut boundary: u64 = 0;
    let mut err: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(params) as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_sw_params>() as u64,
        )
    };
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") core::ptr::addr_of_mut!((*src).tstamp_mode)
                    as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    params.tstamp_mode = __val_gu as i32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    let __v4: bool = if __v0 != 0 {
        true
    } else {
        let mut __v5: i64;
        might_fault();
        let mut __v6: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t1: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).period_step)
                        as u64 => __t1,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t1 as i32;
        }
        instrument_get_user!(__val_gu);
        params.period_step = __val_gu as u32;
        __v6 = __ret_gu as i64;
        __v5 = __v6;
        __v5 != 0
    };
    let __v9: bool = if __v4 {
        true
    } else {
        let mut __v10: i64;
        might_fault();
        let mut __v11: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t2: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).sleep_min)
                        as u64 => __t2,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t2 as i32;
        }
        instrument_get_user!(__val_gu);
        params.sleep_min = __val_gu as u32;
        __v11 = __ret_gu as i64;
        __v10 = __v11;
        __v10 != 0
    };
    let __v14: bool = if __v9 {
        true
    } else {
        let mut __v15: i64;
        might_fault();
        let mut __v16: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t3: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).avail_min)
                        as u64 => __t3,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t3 as i32;
        }
        instrument_get_user!(__val_gu);
        params.avail_min = (__val_gu as u32) as u64;
        __v16 = __ret_gu as i64;
        __v15 = __v16;
        __v15 != 0
    };
    let __v19: bool = if __v14 {
        true
    } else {
        let mut __v20: i64;
        might_fault();
        let mut __v21: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t4: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).xfer_align)
                        as u64 => __t4,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t4 as i32;
        }
        instrument_get_user!(__val_gu);
        params.xfer_align = (__val_gu as u32) as u64;
        __v21 = __ret_gu as i64;
        __v20 = __v21;
        __v20 != 0
    };
    let __v24: bool = if __v19 {
        true
    } else {
        let mut __v25: i64;
        might_fault();
        let mut __v26: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t5: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).start_threshold)
                        as u64 => __t5,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t5 as i32;
        }
        instrument_get_user!(__val_gu);
        params.start_threshold = (__val_gu as u32) as u64;
        __v26 = __ret_gu as i64;
        __v25 = __v26;
        __v25 != 0
    };
    let __v29: bool = if __v24 {
        true
    } else {
        let mut __v30: i64;
        might_fault();
        let mut __v31: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t6: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).stop_threshold)
                        as u64 => __t6,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t6 as i32;
        }
        instrument_get_user!(__val_gu);
        params.stop_threshold = (__val_gu as u32) as u64;
        __v31 = __ret_gu as i64;
        __v30 = __v31;
        __v30 != 0
    };
    let __v34: bool = if __v29 {
        true
    } else {
        let mut __v35: i64;
        might_fault();
        let mut __v36: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t7: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).silence_threshold)
                        as u64 => __t7,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t7 as i32;
        }
        instrument_get_user!(__val_gu);
        params.silence_threshold = (__val_gu as u32) as u64;
        __v36 = __ret_gu as i64;
        __v35 = __v36;
        __v35 != 0
    };
    let __v39: bool = if __v34 {
        true
    } else {
        let mut __v40: i64;
        might_fault();
        let mut __v41: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t8: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).silence_size)
                        as u64 => __t8,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t8 as i32;
        }
        instrument_get_user!(__val_gu);
        params.silence_size = (__val_gu as u32) as u64;
        __v41 = __ret_gu as i64;
        __v40 = __v41;
        __v40 != 0
    };
    let __v44: bool = if __v39 {
        true
    } else {
        let mut __v45: i64;
        might_fault();
        let mut __v46: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t9: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).tstamp_type)
                        as u64 => __t9,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t9 as i32;
        }
        instrument_get_user!(__val_gu);
        params.tstamp_type = __val_gu as u32;
        __v46 = __ret_gu as i64;
        __v45 = __v46;
        __v45 != 0
    };
    let __v49: bool = if __v44 {
        true
    } else {
        let mut __v50: i64;
        might_fault();
        let mut __v51: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t10: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).proto)
                        as u64 => __t10,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t10 as i32;
        }
        instrument_get_user!(__val_gu);
        params.proto = __val_gu as u32;
        __v51 = __ret_gu as i64;
        __v50 = __v51;
        __v50 != 0
    };
    if __v49 {
        return EFAULT.wrapping_neg();
    }
    // Check silent_size parameter.  Since we have 64bit boundary,
    // silence_size must be compared with the 32bit boundary.
    boundary = recalculate_boundary(unsafe { (*substream).runtime });
    if boundary != 0 && params.silence_size >= boundary {
        params.silence_size = unsafe { (*(*substream).runtime).boundary };
    }
    err = snd_pcm_sw_params(substream, core::ptr::addr_of_mut!(params));
    if err < 0 {
        return err;
    }
    let __v54: bool = if boundary != 0 {
        let mut __v55: i64;
        might_fault();
        let mut __v56: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: u32 = 0;
        let mut __x: u32 = boundary as u32;
        let __ptr: *mut u32 = unsafe { core::ptr::addr_of_mut!((*src).boundary) };
        __chk_user_ptr!();
        __ptr_pu = __ptr as *mut ();
        __val_pu = __x;
        {
            let __t11: u64;
            unsafe {
                core::arch::asm!(
                    "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                    const 4u64,
                    out(reg) _,
                    inlateout("cx") __ptr_pu as u64 => __t11,
                    in("ax") __val_pu,
                    options(att_syntax),
                );
            }
            __ret_pu = __t11 as i32;
        }
        instrument_put_user__2!(__x, __ptr);
        __v56 = __ret_pu as i64;
        __v55 = __v56;
        __v55 != 0
    } else {
        false
    };
    if __v54 {
        return EFAULT.wrapping_neg();
    }
    err
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_pcm_channel_info32 {
    channel: u32,
    offset: u32,
    first: u32,
    step: u32,
}

fn snd_pcm_ioctl_channel_info_compat(
    substream: *mut snd_pcm_substream,
    src: *mut snd_pcm_channel_info32,
) -> i32 {
    let mut info: snd_pcm_channel_info = snd_pcm_channel_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut err: i32 = 0;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") core::ptr::addr_of_mut!((*src).channel) as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    info.channel = __val_gu as u32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    let __v4: bool = if __v0 != 0 {
        true
    } else {
        let mut __v5: i64;
        might_fault();
        let mut __v6: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t1: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).offset)
                        as u64 => __t1,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t1 as i32;
        }
        instrument_get_user!(__val_gu);
        info.offset = (__val_gu as u32) as i64;
        __v6 = __ret_gu as i64;
        __v5 = __v6;
        __v5 != 0
    };
    let __v9: bool = if __v4 {
        true
    } else {
        let mut __v10: i64;
        might_fault();
        let mut __v11: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t2: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).first) as u64 => __t2,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t2 as i32;
        }
        instrument_get_user!(__val_gu);
        info.first = __val_gu as u32;
        __v11 = __ret_gu as i64;
        __v10 = __v11;
        __v10 != 0
    };
    let __v14: bool = if __v9 {
        true
    } else {
        let mut __v15: i64;
        might_fault();
        let mut __v16: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t3: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).step) as u64 => __t3,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t3 as i32;
        }
        instrument_get_user!(__val_gu);
        info.step = __val_gu as u32;
        __v16 = __ret_gu as i64;
        __v15 = __v16;
        __v15 != 0
    };
    if __v14 {
        return EFAULT.wrapping_neg();
    }
    err = snd_pcm_channel_info(substream, core::ptr::addr_of_mut!(info));
    if err < 0 {
        return err;
    }
    let mut __v19: i64;
    might_fault();
    let mut __v20: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: u32 = 0;
    let mut __x: u32 = info.channel;
    let __ptr: *mut u32 = unsafe { core::ptr::addr_of_mut!((*src).channel) };
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t4: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 4u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t4,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t4 as i32;
    }
    instrument_put_user__2!(__x, __ptr);
    __v20 = __ret_pu as i64;
    __v19 = __v20;
    let __v21: bool = if __v19 != 0 {
        true
    } else {
        let mut __v22: i64;
        might_fault();
        let mut __v23: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: u32 = 0;
        let mut __x: u32 = info.offset as u32;
        let __ptr: *mut u32 = unsafe { core::ptr::addr_of_mut!((*src).offset) };
        __chk_user_ptr!();
        __ptr_pu = __ptr as *mut ();
        __val_pu = __x;
        {
            let __t5: u64;
            unsafe {
                core::arch::asm!(
                    "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                    const 4u64,
                    out(reg) _,
                    inlateout("cx") __ptr_pu as u64 => __t5,
                    in("ax") __val_pu,
                    options(att_syntax),
                );
            }
            __ret_pu = __t5 as i32;
        }
        instrument_put_user__2!(__x, __ptr);
        __v23 = __ret_pu as i64;
        __v22 = __v23;
        __v22 != 0
    };
    let __v24: bool = if __v21 {
        true
    } else {
        let mut __v25: i64;
        might_fault();
        let mut __v26: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: u32 = 0;
        let mut __x: u32 = info.first;
        let __ptr: *mut u32 = unsafe { core::ptr::addr_of_mut!((*src).first) };
        __chk_user_ptr!();
        __ptr_pu = __ptr as *mut ();
        __val_pu = __x;
        {
            let __t6: u64;
            unsafe {
                core::arch::asm!(
                    "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                    const 4u64,
                    out(reg) _,
                    inlateout("cx") __ptr_pu as u64 => __t6,
                    in("ax") __val_pu,
                    options(att_syntax),
                );
            }
            __ret_pu = __t6 as i32;
        }
        instrument_put_user__2!(__x, __ptr);
        __v26 = __ret_pu as i64;
        __v25 = __v26;
        __v25 != 0
    };
    let __v27: bool = if __v24 {
        true
    } else {
        let mut __v28: i64;
        might_fault();
        let mut __v29: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: u32 = 0;
        let mut __x: u32 = info.step;
        let __ptr: *mut u32 = unsafe { core::ptr::addr_of_mut!((*src).step) };
        __chk_user_ptr!();
        __ptr_pu = __ptr as *mut ();
        __val_pu = __x;
        {
            let __t7: u64;
            unsafe {
                core::arch::asm!(
                    "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                    const 4u64,
                    out(reg) _,
                    inlateout("cx") __ptr_pu as u64 => __t7,
                    in("ax") __val_pu,
                    options(att_syntax),
                );
            }
            __ret_pu = __t7 as i32;
        }
        instrument_put_user__2!(__x, __ptr);
        __v29 = __ret_pu as i64;
        __v28 = __v29;
        __v28 != 0
    };
    if __v27 {
        return EFAULT.wrapping_neg();
    }
    err
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct compat_snd_pcm_status64 {
    state: i32,
    rsvd: [u8; 4],
    trigger_tstamp_sec: i64,
    trigger_tstamp_nsec: i64,
    tstamp_sec: i64,
    tstamp_nsec: i64,
    appl_ptr: u32,
    hw_ptr: u32,
    delay: i32,
    avail: u32,
    avail_max: u32,
    overrange: u32,
    suspended_state: i32,
    audio_tstamp_data: u32,
    audio_tstamp_sec: i64,
    audio_tstamp_nsec: i64,
    driver_tstamp_sec: i64,
    driver_tstamp_nsec: i64,
    audio_tstamp_accuracy: u32,
    reserved: [u8; 20],
}

impl compat_snd_pcm_status64 {
    const ZERO: Self = Self {
        state: 0i32,
        rsvd: [0u8; 4],
        trigger_tstamp_sec: 0i64,
        trigger_tstamp_nsec: 0i64,
        tstamp_sec: 0i64,
        tstamp_nsec: 0i64,
        appl_ptr: 0u32,
        hw_ptr: 0u32,
        delay: 0i32,
        avail: 0u32,
        avail_max: 0u32,
        overrange: 0u32,
        suspended_state: 0i32,
        audio_tstamp_data: 0u32,
        audio_tstamp_sec: 0i64,
        audio_tstamp_nsec: 0i64,
        driver_tstamp_sec: 0i64,
        driver_tstamp_nsec: 0i64,
        audio_tstamp_accuracy: 0u32,
        reserved: [0u8; 20],
    };
}

fn snd_pcm_status_user_compat64(
    substream: *mut snd_pcm_substream,
    src: *mut compat_snd_pcm_status64,
    ext: bool,
) -> i32 {
    let mut __slate_compound_5: compat_snd_pcm_status64 = unsafe { core::mem::zeroed() };
    let mut status: snd_pcm_status64 = snd_pcm_status64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(status) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 152usize) };
    }
    let mut compat_status64: compat_snd_pcm_status64 = compat_snd_pcm_status64::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(compat_status64) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 128usize) };
    }
    let mut err: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(status) as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_status64>() as u64,
        )
    };
    unsafe {
        memset(
            core::ptr::addr_of_mut!(compat_status64) as *mut (),
            0i32,
            core::mem::size_of::<compat_snd_pcm_status64>() as u64,
        )
    };
    // with extension, parameters are read/write,
    // get audio_tstamp_data from user,
    // ignore rest of status structure
    let __v0: bool = if ext {
        let mut __v1: i64;
        might_fault();
        let mut __v2: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t0: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*src).audio_tstamp_data)
                        as u64 => __t0,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t0 as i32;
        }
        instrument_get_user!(__val_gu);
        status.audio_tstamp_data = __val_gu as u32;
        __v2 = __ret_gu as i64;
        __v1 = __v2;
        __v1 != 0
    } else {
        false
    };
    if __v0 {
        return EFAULT.wrapping_neg();
    }
    err = snd_pcm_status64(substream, core::ptr::addr_of_mut!(status));
    if err < 0 {
        return err;
    }
    if clear_user(src as *mut (), core::mem::size_of::<compat_snd_pcm_status64>() as u64)
        != 0 {
        return EFAULT.wrapping_neg();
    }
    compat_status64 = unsafe {
        *{
            __slate_compound_5 = compat_snd_pcm_status64 {
                state: status.state,
                trigger_tstamp_sec: status.trigger_tstamp_sec,
                trigger_tstamp_nsec: status.trigger_tstamp_nsec,
                tstamp_sec: status.tstamp_sec,
                tstamp_nsec: status.tstamp_nsec,
                appl_ptr: status.appl_ptr as u32,
                hw_ptr: status.hw_ptr as u32,
                delay: status.delay as i32,
                avail: status.avail as u32,
                avail_max: status.avail_max as u32,
                overrange: status.overrange as u32,
                suspended_state: status.suspended_state,
                audio_tstamp_data: status.audio_tstamp_data,
                audio_tstamp_sec: status.audio_tstamp_sec,
                audio_tstamp_nsec: status.audio_tstamp_nsec,
                driver_tstamp_sec: status.audio_tstamp_sec,
                driver_tstamp_nsec: status.audio_tstamp_nsec,
                audio_tstamp_accuracy: status.audio_tstamp_accuracy,
                ..compat_snd_pcm_status64::ZERO
            };
            core::ptr::addr_of_mut!(__slate_compound_5)
        }
    };
    if copy_to_user(
        src as *mut (),
        core::ptr::addr_of_mut!(compat_status64) as *const (),
        core::mem::size_of::<compat_snd_pcm_status64>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    err
}

fn snd_pcm_ioctl_hw_params_compat(
    substream: *mut snd_pcm_substream,
    refine: i32,
    data32: *mut snd_pcm_hw_params32,
) -> i32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut runtime: *mut snd_pcm_runtime = core::ptr::null_mut();
    let mut err: i32 = 0;
    runtime = unsafe { (*substream).runtime };
    if ::slate_support::opaque_is_null(runtime) {
        return ENOTTY.wrapping_neg();
    }
    let mut data: *mut snd_pcm_hw_params = core::ptr::null_mut();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(data) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __v1: *mut snd_pcm_hw_params;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<snd_pcm_hw_params>() as u64,
        1u64,
    );
    let mut __v2: *mut ();
    let mut __v3: *mut ();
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
                    __slate_compound_4 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_4)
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
                    __slate_compound_5 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_5)
                }
            },
        );
    }
    __v3 = _res;
    __v2 = __v3;
    __v1 = __v2 as *mut snd_pcm_hw_params;
    data = __v1;
    if ::slate_support::opaque_is_null(data) {
        return ENOMEM.wrapping_neg();
    }
    // only fifo_size (RO from userspace) is different, so just copy all
    if copy_from_user(
        data as *mut (),
        data32 as *const (),
        core::mem::size_of::<snd_pcm_hw_params32>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    if refine != 0 {
        err = snd_pcm_hw_refine(substream, data);
        if err < 0 {
            return err;
        }
        err = fixup_unreferenced_params(substream, data);
    } else {
        err = snd_pcm_hw_params(substream, data);
    }
    if err < 0 {
        return err;
    }
    let __v6: bool = if copy_to_user(
        data32 as *mut (),
        data as *const (),
        core::mem::size_of::<snd_pcm_hw_params32>() as u64,
    ) != 0 {
        true
    } else {
        let mut __v7: i64;
        might_fault();
        let mut __v8: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: u32 = 0;
        let mut __x: u32 = unsafe { (*data).fifo_size as u32 };
        let __ptr: *mut u32 = unsafe { core::ptr::addr_of_mut!((*data32).fifo_size) };
        __chk_user_ptr!();
        __ptr_pu = __ptr as *mut ();
        __val_pu = __x;
        {
            let __t0: u64;
            unsafe {
                core::arch::asm!(
                    "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                    const 4u64,
                    out(reg) _,
                    inlateout("cx") __ptr_pu as u64 => __t0,
                    in("ax") __val_pu,
                    options(att_syntax),
                );
            }
            __ret_pu = __t0 as i32;
        }
        instrument_put_user__2!(__x, __ptr);
        __v8 = __ret_pu as i64;
        __v7 = __v8;
        __v7 != 0
    };
    if __v6 {
        return EFAULT.wrapping_neg();
    }
    if refine == 0 {
        let new_boundary: u32 = recalculate_boundary(runtime) as u32;
        if new_boundary != 0 {
            unsafe {
                (*runtime).boundary = new_boundary as u64;
            }
        }
    }
    err
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_xferi32 {
    result: i32,
    buf: u32,
    frames: u32,
}

fn snd_pcm_ioctl_xferi_compat(
    substream: *mut snd_pcm_substream,
    dir: i32,
    data32: *mut snd_xferi32,
) -> i32 {
    let mut buf: u32 = 0;
    let mut frames: u32 = 0;
    let mut err: i32 = 0;
    if ::slate_support::opaque_is_null(unsafe { (*substream).runtime }) {
        return ENOTTY.wrapping_neg();
    }
    if (unsafe { (*substream).stream }) != dir {
        return EINVAL.wrapping_neg();
    }
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_OPEN {
        return EBADFD.wrapping_neg();
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") core::ptr::addr_of_mut!((*data32).buf) as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    buf = __val_gu as u32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    let __v4: bool = if __v0 != 0 {
        true
    } else {
        let mut __v5: i64;
        might_fault();
        let mut __v6: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t1: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*data32).frames)
                        as u64 => __t1,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t1 as i32;
        }
        instrument_get_user!(__val_gu);
        frames = __val_gu as u32;
        __v6 = __ret_gu as i64;
        __v5 = __v6;
        __v5 != 0
    };
    if __v4 {
        return EFAULT.wrapping_neg();
    }
    if dir == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        err = snd_pcm_lib_write(substream, compat_ptr(buf) as *const (), frames as u64)
            as i32;
    } else {
        err = snd_pcm_lib_read(substream, compat_ptr(buf), frames as u64) as i32;
    }
    if err < 0 {
        return err;
    }
    // copy the result
    let mut __v9: i64;
    might_fault();
    let mut __v10: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i32 = 0;
    let mut __x: i32 = err;
    let __ptr: *mut i32 = unsafe { core::ptr::addr_of_mut!((*data32).result) };
    __chk_user_ptr!();
    __ptr_pu = __ptr as *mut ();
    __val_pu = __x;
    {
        let __t2: u64;
        unsafe {
            core::arch::asm!(
                "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                const 4u64,
                out(reg) _,
                inlateout("cx") __ptr_pu as u64 => __t2,
                in("ax") __val_pu,
                options(att_syntax),
            );
        }
        __ret_pu = __t2 as i32;
    }
    instrument_put_user!(__x, __ptr);
    __v10 = __ret_pu as i64;
    __v9 = __v10;
    if __v9 != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct snd_xfern32 {
    result: i32,
    bufs: u32,
    frames: u32,
}

fn snd_pcm_ioctl_xfern_compat(
    substream: *mut snd_pcm_substream,
    dir: i32,
    data32: *mut snd_xfern32,
) -> i32 {
    let mut __slate_compound_12: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_13: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut buf: u32 = 0;
    let mut bufptr: *mut u32 = core::ptr::null_mut();
    let mut frames: u32 = 0;
    let mut err: i32 = 0;
    let mut ch: i32 = 0;
    let mut i: i32 = 0;
    if ::slate_support::opaque_is_null(unsafe { (*substream).runtime }) {
        return ENOTTY.wrapping_neg();
    }
    if (unsafe { (*substream).stream }) != dir {
        return EINVAL.wrapping_neg();
    }
    if snd_pcm_get_state(substream) == SNDRV_PCM_STATE_OPEN {
        return EBADFD.wrapping_neg();
    }
    ch = unsafe { (*(*substream).runtime).channels as i32 };
    if ch > 128 {
        return EINVAL.wrapping_neg();
    }
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") core::ptr::addr_of_mut!((*data32).bufs) as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    buf = __val_gu as u32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    let __v4: bool = if __v0 != 0 {
        true
    } else {
        let mut __v5: i64;
        might_fault();
        let mut __v6: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t1: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") core::ptr::addr_of_mut!((*data32).frames)
                        as u64 => __t1,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t1 as i32;
        }
        instrument_get_user!(__val_gu);
        frames = __val_gu as u32;
        __v6 = __ret_gu as i64;
        __v5 = __v6;
        __v5 != 0
    };
    if __v4 {
        return EFAULT.wrapping_neg();
    }
    bufptr = compat_ptr(buf) as *mut u32;
    let mut bufs: *mut *mut () = core::ptr::null_mut();
    let __slate_cleanup_ptr_9 = core::ptr::addr_of_mut!(bufs) as *mut _;
    let __slate_cleanup_9 = ::slate_support::Guard(
        &mut || __free_kfree(__slate_cleanup_ptr_9 as *mut _),
    );
    let mut __v10: *mut ();
    let mut __v11: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_array_noprof(
            ch as u64,
            core::mem::size_of::<*mut ()>() as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_12 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_12)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kmalloc_array_noprof(
            ch as u64,
            core::mem::size_of::<*mut ()>() as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_13 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_13)
                }
            },
        );
    }
    __v11 = _res;
    __v10 = __v11;
    bufs = __v10 as *mut *mut ();
    if ::slate_support::opaque_is_null(bufs) {
        return ENOMEM.wrapping_neg();
    }
    i = 0;
    while i < ch {
        let mut ptr: u32 = 0;
        let mut __v14: i64;
        might_fault();
        let mut __v15: i64;
        let mut __ret_gu: i32 = 0;
        let mut __val_gu: u32 = 0;
        __chk_user_ptr!();
        {
            let __t2: u64;
            unsafe {
                core::arch::asm!(
                    "call __get_user_{0}",
                    const 4u64,
                    inlateout("ax") bufptr as u64 => __t2,
                    lateout("dx") __val_gu,
                    options(att_syntax),
                );
            }
            __ret_gu = __t2 as i32;
        }
        instrument_get_user!(__val_gu);
        ptr = __val_gu as u32;
        __v15 = __ret_gu as i64;
        __v14 = __v15;
        if __v14 != 0 {
            return EFAULT.wrapping_neg();
        }
        unsafe {
            *bufs.wrapping_offset(i as isize) = compat_ptr(ptr);
        }
        bufptr = bufptr.wrapping_offset(1 as isize);
        i = i.wrapping_add(1);
    }
    if dir == (SNDRV_PCM_STREAM_PLAYBACK as i32) {
        err = snd_pcm_lib_writev(substream, bufs, frames as u64) as i32;
    } else {
        err = snd_pcm_lib_readv(substream, bufs, frames as u64) as i32;
    }
    if err >= 0 {
        let mut __v19: i64;
        might_fault();
        let mut __v20: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: i32 = 0;
        let mut __x: i32 = err;
        let __ptr: *mut i32 = unsafe { core::ptr::addr_of_mut!((*data32).result) };
        __chk_user_ptr!();
        __ptr_pu = __ptr as *mut ();
        __val_pu = __x;
        {
            let __t3: u64;
            unsafe {
                core::arch::asm!(
                    "mov %rbx, {1:r}\ncall __put_user_{0}\nmov {1:r}, %rbx",
                    const 4u64,
                    out(reg) _,
                    inlateout("cx") __ptr_pu as u64 => __t3,
                    in("ax") __val_pu,
                    options(att_syntax),
                );
            }
            __ret_pu = __t3 as i32;
        }
        instrument_put_user!(__x, __ptr);
        __v20 = __ret_pu as i64;
        __v19 = __v20;
        if __v19 != 0 {
            return EFAULT.wrapping_neg();
        }
    }
    err
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __snd_pcm_mmap_control64_buggy {
    __pad1: [u8; 0],
    appl_ptr: u32,
    __pad2: [u8; 0],
    __pad3: [u8; 0],
    avail_min: u32,
    __pad4: [u8; 0],
}

fn snd_pcm_ioctl_sync_ptr_buggy(
    substream: *mut snd_pcm_substream,
    _sync_ptr: *mut snd_pcm_sync_ptr,
) -> i32 {
    let runtime: *mut snd_pcm_runtime = unsafe { (*substream).runtime };
    let mut sync_ptr: snd_pcm_sync_ptr = snd_pcm_sync_ptr::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sync_ptr) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 136usize) };
    }
    let mut sync_cp: *mut __snd_pcm_mmap_control64_buggy = core::ptr::null_mut();
    let mut status: *mut snd_pcm_mmap_status = core::ptr::null_mut();
    let mut control: *mut snd_pcm_mmap_control = core::ptr::null_mut();
    let mut err: i32 = 0;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(sync_ptr) as *mut (),
            0i32,
            core::mem::size_of::<snd_pcm_sync_ptr>() as u64,
        )
    };
    sync_cp = core::ptr::addr_of_mut!(sync_ptr.c.control)
        as *mut __snd_pcm_mmap_control64_buggy;
    let mut __v0: i64;
    might_fault();
    let mut __v1: i64;
    let mut __ret_gu: i32 = 0;
    let mut __val_gu: u32 = 0;
    __chk_user_ptr!();
    {
        let __t0: u64;
        unsafe {
            core::arch::asm!(
                "call __get_user_{0}",
                const 4u64,
                inlateout("ax") core::ptr::addr_of_mut!((*_sync_ptr).flags)
                    as u64 => __t0,
                lateout("dx") __val_gu,
                options(att_syntax),
            );
        }
        __ret_gu = __t0 as i32;
    }
    instrument_get_user!(__val_gu);
    sync_ptr.flags = __val_gu as u32;
    __v1 = __ret_gu as i64;
    __v0 = __v1;
    if __v0 != 0 {
        return EFAULT.wrapping_neg();
    }
    if copy_from_user(
        sync_cp as *mut (),
        unsafe { core::ptr::addr_of_mut!((*_sync_ptr).c.control) as *const () },
        core::mem::size_of::<__snd_pcm_mmap_control64_buggy>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    status = unsafe { (*runtime).status };
    control = unsafe { (*runtime).control };
    if sync_ptr.flags & (SNDRV_PCM_SYNC_PTR_HWSYNC as u32) != 0 {
        err = snd_pcm_hwsync(substream);
        if err < 0 {
            return err;
        }
    }
    {
        let mut scope: __SlateRecord_pcm_h_677 = class_pcm_stream_lock_irq_constructor(
            substream,
        );
        let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_4 = ::slate_support::Guard(
            &mut || class_pcm_stream_lock_irq_destructor(__slate_cleanup_ptr_4 as *mut _),
        );
        while !::slate_support::opaque_is_null(
            class_pcm_stream_lock_irq_lock_ptr(&scope),
        ) || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                if sync_ptr.flags & (SNDRV_PCM_SYNC_PTR_APPL as u32) == 0 {
                    err = unsafe {
                        pcm_lib_apply_appl_ptr(substream, (*sync_cp).appl_ptr as u64)
                    };
                    if err < 0 {
                        return err;
                    }
                } else {
                    unsafe {
                        (*sync_cp).appl_ptr = core::ptr::read_volatile(
                            core::ptr::addr_of!((*control).appl_ptr),
                        ) as u32;
                    }
                }
                if sync_ptr.flags & (SNDRV_PCM_SYNC_PTR_AVAIL_MIN as u32) == 0 {
                    unsafe {
                        core::ptr::write_volatile(
                            core::ptr::addr_of_mut!((*control).avail_min),
                            (*sync_cp).avail_min as u64,
                        )
                    };
                } else {
                    unsafe {
                        (*sync_cp).avail_min = core::ptr::read_volatile(
                            core::ptr::addr_of!((*control).avail_min),
                        ) as u32;
                    }
                }
                sync_ptr.s.status.state = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).state))
                };
                sync_ptr.s.status.hw_ptr = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).hw_ptr))
                };
                sync_ptr.s.status.tstamp = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).tstamp))
                };
                sync_ptr.s.status.suspended_state = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of!((*status).suspended_state),
                    )
                };
                sync_ptr.s.status.audio_tstamp = unsafe {
                    core::ptr::read_volatile(core::ptr::addr_of!((*status).audio_tstamp))
                };
            }
            break;
        }
    }
    if sync_ptr.flags & (SNDRV_PCM_SYNC_PTR_APPL as u32) == 0 {
        snd_pcm_dma_buffer_sync(substream, SNDRV_DMA_SYNC_DEVICE);
    }
    if copy_to_user(
        _sync_ptr as *mut (),
        core::ptr::addr_of_mut!(sync_ptr) as *const (),
        core::mem::size_of::<snd_pcm_sync_ptr>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.pcm_native.snd_pcm_ioctl_compat")]
extern "C" fn snd_pcm_ioctl_compat(file: *mut file, cmd: u32, arg: u64) -> i64 {
    let mut pcm_file: *mut snd_pcm_file = core::ptr::null_mut();
    let mut substream: *mut snd_pcm_substream = core::ptr::null_mut();
    let argp: *mut () = compat_ptr(arg as u32);
    pcm_file = unsafe { (*file).private_data as *mut snd_pcm_file };
    if ::slate_support::opaque_is_null(pcm_file) {
        return ENOTTY.wrapping_neg() as i64;
    }
    substream = unsafe { (*pcm_file).substream };
    if ::slate_support::opaque_is_null(substream) {
        return ENOTTY.wrapping_neg() as i64;
    }
    // When PCM is used on 32bit mode, we need to disable
    // mmap of the old PCM status/control records because
    // of the size incompatibility.
    unsafe {
        (*pcm_file).no_compat_mmap = 1;
    }
    match cmd {
        16658 | 16674 | 16704..=16708 | 16711 | 16712 | 16737 | 1074020610..=1074020612
            | 1074020677 | 1074020704 | 2147762432 | 2166374657 | 3229892899 => {
            return snd_pcm_common_ioctl(file, substream, cmd, argp) as i64;
        }
        3230155043 => {
            return snd_pcm_ioctl_sync_ptr_buggy(substream, argp as *mut snd_pcm_sync_ptr)
                as i64;
        }
        SNDRV_PCM_IOCTL_HW_REFINE32 => {
            return snd_pcm_ioctl_hw_params_compat(
                substream,
                1i32,
                argp as *mut snd_pcm_hw_params32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_HW_PARAMS32 => {
            return snd_pcm_ioctl_hw_params_compat(
                substream,
                0i32,
                argp as *mut snd_pcm_hw_params32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_SW_PARAMS32 => {
            return snd_pcm_ioctl_sw_params_compat(
                substream,
                argp as *mut snd_pcm_sw_params32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_STATUS_COMPAT32 => {
            return snd_pcm_status_user32(substream, argp as *mut snd_pcm_status32, false)
                as i64;
        }
        SNDRV_PCM_IOCTL_STATUS_EXT_COMPAT32 => {
            return snd_pcm_status_user32(substream, argp as *mut snd_pcm_status32, true)
                as i64;
        }
        SNDRV_PCM_IOCTL_CHANNEL_INFO32 => {
            return snd_pcm_ioctl_channel_info_compat(
                substream,
                argp as *mut snd_pcm_channel_info32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_WRITEI_FRAMES32 => {
            return snd_pcm_ioctl_xferi_compat(
                substream,
                SNDRV_PCM_STREAM_PLAYBACK as i32,
                argp as *mut snd_xferi32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_READI_FRAMES32 => {
            return snd_pcm_ioctl_xferi_compat(
                substream,
                SNDRV_PCM_STREAM_CAPTURE as i32,
                argp as *mut snd_xferi32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_WRITEN_FRAMES32 => {
            return snd_pcm_ioctl_xfern_compat(
                substream,
                SNDRV_PCM_STREAM_PLAYBACK as i32,
                argp as *mut snd_xfern32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_READN_FRAMES32 => {
            return snd_pcm_ioctl_xfern_compat(
                substream,
                SNDRV_PCM_STREAM_CAPTURE as i32,
                argp as *mut snd_xfern32,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_DELAY32 => {
            return snd_pcm_ioctl_delay_compat(substream, argp as *mut i32) as i64;
        }
        SNDRV_PCM_IOCTL_REWIND32 => {
            return snd_pcm_ioctl_rewind_compat(substream, argp as *mut u32) as i64;
        }
        SNDRV_PCM_IOCTL_FORWARD32 => {
            return snd_pcm_ioctl_forward_compat(substream, argp as *mut u32) as i64;
        }
        SNDRV_PCM_IOCTL_STATUS_COMPAT64 => {
            return snd_pcm_status_user_compat64(
                substream,
                argp as *mut compat_snd_pcm_status64,
                false,
            ) as i64;
        }
        SNDRV_PCM_IOCTL_STATUS_EXT_COMPAT64 => {
            return snd_pcm_status_user_compat64(
                substream,
                argp as *mut compat_snd_pcm_status64,
                true,
            ) as i64;
        }
        _ => {}
    }
    ENOIOCTLCMD.wrapping_neg() as i64
}

// ioctl32 compat
// To be removed helpers to keep binary compatibility
// Register section
#[unsafe(no_mangle)]
static snd_pcm_f_ops: __SlateAlign16<[file_operations; 2]> = __SlateAlign16(
    [
        {
            let mut __t0: file_operations = unsafe { core::mem::zeroed() };
            __t0.owner = core::ptr::null_mut::<module>();
            __t0.write = Some(snd_pcm_write);
            __t0.write_iter = Some(snd_pcm_writev);
            __t0.poll = Some(snd_pcm_poll);
            __t0.unlocked_ioctl = Some(snd_pcm_ioctl);
            __t0.compat_ioctl = Some(snd_pcm_ioctl_compat);
            __t0.mmap = Some(snd_pcm_mmap);
            __t0.open = Some(snd_pcm_playback_open);
            __t0.release = Some(snd_pcm_release);
            __t0.fasync = Some(snd_pcm_fasync);
            __t0.get_unmapped_area = None;
            __t0
        },
        {
            let mut __t1: file_operations = unsafe { core::mem::zeroed() };
            __t1.owner = core::ptr::null_mut::<module>();
            __t1.read = Some(snd_pcm_read);
            __t1.read_iter = Some(snd_pcm_readv);
            __t1.poll = Some(snd_pcm_poll);
            __t1.unlocked_ioctl = Some(snd_pcm_ioctl);
            __t1.compat_ioctl = Some(snd_pcm_ioctl_compat);
            __t1.mmap = Some(snd_pcm_mmap);
            __t1.open = Some(snd_pcm_capture_open);
            __t1.release = Some(snd_pcm_release);
            __t1.fasync = Some(snd_pcm_fasync);
            __t1.get_unmapped_area = None;
            __t1
        },
    ],
);

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_get_page_1: [u8; 1] = *b"\0";

static __slate_asm_string_get_page_2: [u8; 48] = *b"/home/takashi/c-corpus/linux/include/linux/mm.h\0";

static __slate_asm_string_get_page_4: [u8; 1] = *b"\0";

static __slate_asm_string_get_page_5: [u8; 48] = *b"/home/takashi/c-corpus/linux/include/linux/mm.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_rwsem_assert_held_write_nolockdep_0: [u8; 1] = *b"\0";

static __slate_asm_string_rwsem_assert_held_write_nolockdep_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/include/linux/rwsem.h\0";

static __slate_asm_string_snd_pcm_mmap_data_fault_1: [u8; 1] = *b"\0";

static __slate_asm_string_snd_pcm_mmap_data_fault_2: [u8; 53] = *b"/home/takashi/c-corpus/linux/sound/core/pcm_native.c\0";
