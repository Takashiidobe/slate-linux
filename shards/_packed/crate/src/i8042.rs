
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
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! i8042 keyboard and mouse controller driver for Linux
//!
//! Copyright (c) 1999-2004 Vojtech Pavlik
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
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
//! New user namespace
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
//! This counts to 15. Any more, it will return 16th argument.
//! # chars in a path name including nul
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
//! These are for everybody (although not all archs will actually
//! discard it in modules)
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
//! Defines x86 CPU feature bits
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! virt_to_page(kaddr) returns a valid pointer if and only if
//! virt_addr_valid(kaddr) returns true.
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
//! An exchange-type operation, which takes a value and a pointer, and
//! returns the old value.
//! @a is a power of 2 value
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
//! number of env pointers
//! Generic info of form tag = "info"
//! Generate SD flag indexes
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! define the enumeration of all cgroup subsystems
//! To avoid confusing the compiler (and generating warnings) with code
//! that attempts to access what would be a 0-element array (i.e. sized
//! to a potentially empty array when CGROUP_SUBSYS_COUNT == 0), this
//! constant expression can be added.
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! 31 pointers + header align the folio_batch structure to a power of two
//! See the comment in asm-generic/io.h about ioremap_np().
//! This macro is used to tag functions as "printf-like" because
//! some compilers (like GCC) can catch printf format string problems.
//! Value returned by acpi_os_get_thread_id. There is no standard "thread_id"
//! across operating systems or even the various UNIX systems. Since ACPICA
//! only needs the thread ID as a unique thread identifier, we use a u64
//! as the only common data type - it will accommodate any type of pointer or
//! any type of integer. It is up to the host-dependent OSL to cast the
//! native thread ID type to a u64 (in acpi_os_get_thread_id).
//! For values, see Producer/Consumer above
//! The maximum expected number of CSI-2 data lanes.
//!
//! This number is not expected to ever have to be equal to or greater than the
//! number of bits in an unsigned long variable, but if it needs to be increased
//! above that limit, code will need to be adjusted accordingly.
//! DWORD 3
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
// round_down - round down to next specified power of 2
// @x: the value to round
// @y: multiple to round down to (must be a power of 2)
//
// Rounds @x down to next multiple of @y (which must be a power of 2).
// To perform arbitrary rounding down, use rounddown() below.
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
// SCHED_ISO: reserved but not implemented yet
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
// Concatenate two parameters, but allow them to be expanded beforehand.
// objtool annotation to ignore the alternatives and only consider the original
// instruction(s).
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
// reg := -EIO
// reg := -EIO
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
// modpost check for section mismatches during the kernel build.
// A section mismatch happens when there are references from a
// code or data section to an init section (both code or data).
// The init sections are (for most archs) discarded by the kernel
// when early init has completed so all such references are potential bugs.
// For exit sections the same issue exists.
//
// The following markers are used for the cases where the reference to
// the *init / *exit section (code or data) is valid and will teach
// modpost not to issue a warning.  Intended semantics is that a code or
// data tagged __ref* can reference code or data from init section without
// producing a warning (of course, no warning does not mean code is
// correct, so optimally document why the __ref is needed and why it's OK).
//
// The markers follow same syntax rules as __init / __initdata.
// Format: <modname>__<counter>_<line>_<fn>
// Format: __<prefix>__<iid><id>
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
// informational
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// pr_err - Print an error-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_ERR loglevel. It uses pr_fmt() to
// generate the format string.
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "apic" Onboard APIC
// "acpi" ACPI via MSR
// "sse"
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "monitor" MONITOR/MWAIT support
// "est" Enhanced SpeedStep
// "popcnt" POPCNT instruction
// "3dnowprefetch" 3DNow prefetch instructions
// "pti" Kernel Page Table Isolation enabled
// "ibpb" Indirect Branch Prediction Barrier without a guaranteed RSB flush
// Xen paravirtual guest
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
// "hwp" Intel Hardware P-states
// "ospke" OS Protection Keys Enable
// Shadow stack
// "la57" 5-level page tables
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "apic_c1e" AMD Erratum 400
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
// Bad address
// Text file busy
// No space left on device
// Operation not supported on transport endpoint
// Memory page has hardware error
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
// min_t - return minimum of two values, using the specified type
// @type: data type to use
// @x: first value
// @y: second value
// in_range - Determine if a value lies within a range.
// @val: Value to test.
// @start: First value in range.
// @len: Number of values in range.
//
// This is more efficient than "if (start <= val && val < (start + len))".
// It also gives a different answer if @start + @len overflows the size of
// the type by a sufficient amount to encompass @val.  Decide for yourself
// which behaviour you want, or prove that start + len never overflow.
// Do not blindly replace one form with the other.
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
// signal notifications exist
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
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
// Generate SD flag bits
// hlist_nulls_next_rcu - returns the element of the list after @node.
// @node: element of the list.
// hlist_nulls_pprev_rcu - returns the dereferenced pprev of @node.
// @node: element of the list.
// task_css_check - obtain css for (task, subsys) w/ extra access conds
// @task: the target task
// @subsys_id: the target subsystem ID
// @__c: extra condition expression to be passed to rcu_dereference_check()
//
// Return the cgroup_subsys_state for the (@task, @subsys_id) pair.  The
// synchronization rules are the same as task_css_set_check().
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Flexible array members are not allowed to be part of a union under
// C99, but this is not for any technical reason. Work around the
// limitation.
// Fixed by ACPI spec
// DWORD 5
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
macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

const DELAY_CONST_MAX: i32 = 20000i32;

const EBUSY: i32 = 16i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const ENODEV: i32 = 19i32;

const ENOMEM: i32 = 12i32;

const EPROBE_DEFER: i32 = 517i32;

const HZ: i32 = 1000i32;

const I8042_AUX_PORT_NO: i32 = 1i32;

const I8042_BUFFER_SIZE: i32 = 16i32;

const I8042_CMD_AUX_DISABLE: i32 = 0x00a7i32;

const I8042_CMD_AUX_ENABLE: i32 = 0x00a8i32;

const I8042_CMD_AUX_LOOP: i32 = 0x11d3i32;

const I8042_CMD_AUX_SEND: i32 = 0x10d4i32;

const I8042_CMD_AUX_TEST: i32 = 0x01a9i32;

const I8042_CMD_CTL_RCTR: i32 = 0x0120i32;

const I8042_CMD_CTL_TEST: i32 = 0x01aai32;

const I8042_CMD_CTL_WCTR: i32 = 0x1060i32;

const I8042_CMD_MUX_PFX: i32 = 0x0090i32;

const I8042_CMD_MUX_SEND: i32 = 0x1090i32;

const I8042_CTL_TIMEOUT: i32 = 10000i32;

const I8042_CTR_AUXDIS: i32 = 0x20i32;

const I8042_CTR_AUXINT: i32 = 0x02i32;

const I8042_CTR_IGNKEYLOCK: i32 = 0x08i32;

const I8042_CTR_KBDDIS: i32 = 0x10i32;

const I8042_CTR_KBDINT: i32 = 0x01i32;

const I8042_CTR_XLATE: i32 = 0x40i32;

const I8042_KBD_PORT_NO: i32 = 0i32;

macro_rules! I8042_MAP_IRQ {
    ($x:expr) => {
        $x
    };
}

const I8042_MUX_PORT_NO: i32 = 2i32;

const I8042_NUM_MUX_PORTS: i32 = 4i32;

macro_rules! I8042_NUM_PORTS {
    () => {
        4i32.wrapping_add(2i32)
    };
}

macro_rules! I8042_RESET_DEFAULT {
    () => {
        I8042_RESET_ON_S2RAM as i32
    };
}

const I8042_RET_CTL_TEST: i32 = 0x55i32;

const I8042_STR_AUXDATA: i32 = 0x20i32;

const I8042_STR_IBF: i32 = 0x02i32;

const I8042_STR_KEYLOCK: i32 = 0x10i32;

const I8042_STR_MUXERR: i32 = 0x04i32;

const I8042_STR_OBF: i32 = 0x01i32;

const I8042_STR_PARITY: i32 = 0x80i32;

const I8042_STR_TIMEOUT: i32 = 0x40i32;

const IORESOURCE_IO: i32 = 0x00000100i32;

const IORESOURCE_IRQ: i32 = 0x00000400i32;

const IRQF_COND_ONESHOT: i32 = 0x00200000i32;

const IRQF_SHARED: i32 = 0x00000080i32;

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

const MSEC_PER_SEC: i64 = 1000i64;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

macro_rules! PM_SUSPEND_FLAG_FW_RESUME {
    () => {
        BIT!(1i32)
    };
}

macro_rules! PM_SUSPEND_FLAG_FW_SUSPEND {
    () => {
        BIT!(0i32)
    };
}

const SERIO_8042_XL: i32 = 0x06i32;

const SERIO_8042: i32 = 0x01i32;

macro_rules! SERIO_PARITY {
    () => {
        _BITUL!(1i32)
    };
}

macro_rules! SERIO_QUIRK_DIRECT {
    () => {
        BIT!(8i32)
    };
}

macro_rules! SERIO_QUIRK_DRITEK {
    () => {
        BIT!(13i32)
    };
}

macro_rules! SERIO_QUIRK_DUMBKBD {
    () => {
        BIT!(9i32)
    };
}

macro_rules! SERIO_QUIRK_FORCEMUX {
    () => {
        BIT!(3i32)
    };
}

macro_rules! SERIO_QUIRK_FORCENORESTORE {
    () => {
        BIT!(15i32)
    };
}

macro_rules! SERIO_QUIRK_KBDRESET {
    () => {
        BIT!(12i32)
    };
}

macro_rules! SERIO_QUIRK_NOAUX {
    () => {
        BIT!(1i32)
    };
}

macro_rules! SERIO_QUIRK_NOKBD {
    () => {
        BIT!(0i32)
    };
}

macro_rules! SERIO_QUIRK_NOLOOP {
    () => {
        BIT!(10i32)
    };
}

macro_rules! SERIO_QUIRK_NOMUX {
    () => {
        BIT!(2i32)
    };
}

macro_rules! SERIO_QUIRK_NOPNP {
    () => {
        BIT!(14i32)
    };
}

macro_rules! SERIO_QUIRK_NOTIMEOUT {
    () => {
        BIT!(11i32)
    };
}

macro_rules! SERIO_QUIRK_PROBE_DEFER {
    () => {
        BIT!(5i32)
    };
}

macro_rules! SERIO_QUIRK_RESET_ALWAYS {
    () => {
        BIT!(6i32)
    };
}

macro_rules! SERIO_QUIRK_RESET_NEVER {
    () => {
        BIT!(7i32)
    };
}

macro_rules! SERIO_QUIRK_UNLOCK {
    () => {
        BIT!(4i32)
    };
}

/// bit masks for use in "interrupt" flags (3rd argument)
macro_rules! SERIO_TIMEOUT {
    () => {
        _BITUL!(0i32)
    };
}

const SIZE_MAX: u64 = !(0i32 as u64);

/// The microseconds/nanosecond delay multiplicators are used to convert a
/// constant microseconds/nanoseconds value to a value which can be used by the
/// architectures specific implementation to transform it into loops.
macro_rules! UDELAY_CONST_MULT {
    () => {
        ((1u64 << 32i32).wrapping_add(1000000).wrapping_sub(1) / 1000000) as u64
    };
}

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

macro_rules! __is_cond_ptr__2 {
    () => {
        unsafe { class_spinlock_irq_is_conditional }
    };
}

macro_rules! __is_cond_ptr__3 {
    () => {
        unsafe { class_spinlock_irqsave_is_conditional }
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

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__2 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1341_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__6 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1339>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__17 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1341>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__18 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1377>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__19 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1370>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__20 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1340_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__23 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1369_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__24 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1377_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__28 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1340>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__29 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1370_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__33 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1371>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__34 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1339_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__35 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1371_2>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__37 {
    () => {
        core::mem::size_of::<__SlateRecord_i8042_c_1369>() as i32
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

macro_rules! dbg_init {
    () => {
        unsafe {
            i8042_start_time = core::ptr::read_volatile(core::ptr::addr_of!(jiffies));
        }
    };
}

macro_rules! dev_fwnode {
    ($dev:expr) => {
        unsafe { __dev_fwnode($dev) }
    };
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

/// mdelay - Inserting a delay based on milliseconds with busy waiting
/// @n:	requested delay in milliseconds
///
/// See udelay() for basic information about mdelay() and it's variants.
///
/// Please double check, whether mdelay() is the right way to go or whether a
/// refactoring of the code is the better variant to be able to use msleep()
/// instead.
macro_rules! mdelay {
    ($n:expr) => {
        if 1i32 != 0i32 && ($n) <= 5 {
            udelay($n.wrapping_mul(1000) as u64);
        } else {
            let mut __ms: u64 = ($n) as u64;
            loop {
                let __v: u64 = __ms;
                __ms = __v.wrapping_sub(1);
                if __v == 0 {
                    break;
                }
                udelay(1000u64);
            }
        }
    };
}

/// Dummy printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! no_printk {
    ($fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        if 0i32 != 0i32 {
            unsafe { _printk(($fmt) as *const u8, $($__VA_ARGS__,)*) };
        }
        __v = 0;
    };
}

macro_rules! offsetof__2 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, dev) as u64
    };
}

/// use a macro to avoid include chaining to get THIS_MODULE
macro_rules! platform_driver_register__2 {
    ($drv:expr) => {
        unsafe {
            __platform_driver_register(
                $drv,
                core::ptr::null_mut::<module>(),
                c"i8042".as_ptr() as *const u8,
            )
        }
    };
}

macro_rules! pnp_dev_name {
    ($dev:expr) => {
        unsafe { (*$dev).name.as_mut_ptr() }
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
macro_rules! printk__6 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4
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
macro_rules! printk__2 {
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
macro_rules! printk__4 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1, $__VA_ARGS____2);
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
macro_rules! printk__9 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5,
            $__VA_ARGS____6,
            $__VA_ARGS____7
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
macro_rules! printk__5 {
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
macro_rules! printk__7 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr) => {
        printk_index_wrap!(
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1,
            $__VA_ARGS____2,
            $__VA_ARGS____3,
            $__VA_ARGS____4,
            $__VA_ARGS____5
        );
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

/// use a define to avoid include chaining to get THIS_MODULE
macro_rules! serio_register_port {
    ($serio:expr) => {
        unsafe { __serio_register_port($serio, core::ptr::null_mut::<module>()) };
    };
}

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release!();
        __acquire!();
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
macro_rules! strscpy__9 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__33!() as u64)
                    .wrapping_add(__must_be_cstr__35!() as u64),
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
macro_rules! strscpy__11 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__18!() as u64)
                    .wrapping_add(__must_be_cstr__24!() as u64),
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
macro_rules! strscpy__12 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__19!() as u64)
                    .wrapping_add(__must_be_cstr__29!() as u64),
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
macro_rules! strscpy__13 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__28!() as u64)
                    .wrapping_add(__must_be_cstr__20!() as u64),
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
macro_rules! strscpy__14 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__6!() as u64)
                    .wrapping_add(__must_be_cstr__34!() as u64),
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
macro_rules! strscpy__16 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__37!() as u64)
                    .wrapping_add(__must_be_cstr__23!() as u64),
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
macro_rules! strscpy__18 {
    ($dst:expr, $src:expr, $__VA_ARGS__:expr) => {
        unsafe {
            sized_strscpy(
                $dst,
                ($src) as *const u8,
                $__VA_ARGS__
                    .wrapping_add(__must_be_cstr__17!() as u64)
                    .wrapping_add(__must_be_cstr__2!() as u64),
            )
        };
    };
}

/// time_after - returns true if the time a is after time b.
/// @a: first comparable as unsigned long
/// @b: second comparable as unsigned long
///
/// Do this with "<0" and ">=0" to only test the sign of the result. A
/// good compiler would generate better code (and a really good compiler
/// wouldn't care). Gcc is currently neither.
///
/// Return: %true is time a is after time b, otherwise %false.
macro_rules! time_after {
    ($a:expr, $b:expr) => {
        {
            let mut __v: i32;
            let mut __dummy: u64 = 0u64;
            let mut __dummy2: u64 = 0u64;
            core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
            __v = 1i32;
            let __v2: bool = if __v != 0 {
                typecheck__2!(u64) != 0
            } else {
                false
            };
            __v2 && ($b.wrapping_sub($a) as i64) < 0
        }
    };
}

/// time_before - returns true if the time a is before time b.
/// @a: first comparable as unsigned long
/// @b: second comparable as unsigned long
///
/// Return: %true is time a is before time b, otherwise %false.
macro_rules! time_before {
    ($a:expr, $b:expr) => {
        time_after!($b, $a)
    };
}

macro_rules! to_serio_port {
    ($d:expr) => {
        {
            let mut __v: *mut serio;
            __v = unsafe {
                (((($d) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__2!(serio) as isize)) as *mut ())
                    as *mut serio
            };
            __v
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

/// Check at compile time that something is of a particular type.
/// Always evaluates to 1 so you may use it easily in comparisons.
macro_rules! typecheck__2 {
    ($type:ty) => {
        {
            let mut __v: i32;
            let mut __dummy: $type = 0u64;
            let mut __dummy2: $type = 0u64;
            core::ptr::addr_of_mut!(__dummy) == core::ptr::addr_of_mut!(__dummy2);
            __v = 1i32;
            __v
        }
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

unsafe extern "C" {
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut panic_blink: Option<unsafe extern "C" fn(i32) -> i64>;
    static kmsg_fops: file_operations;
    static cpuinfo_op: seq_operations;
    static mut jiffies: u64;
    static mut x86_platform: x86_platform_ops;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static param_ops_bool: kernel_param_ops;
    static serio_bus: bus_type;
    static mut kstat: kernel_stat;
    static mut pm_suspend_global_flags: u32;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn _printk(arg0: *const u8, ...) -> i32;
    fn strlen(arg0: *const u8) -> u64;
    fn sized_strscpy(arg0: *mut u8, arg1: *const u8, arg2: u64) -> i64;
    fn kstrtobool(arg0: *const u8, arg1: *mut bool) -> i32;
    fn snprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn scnprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn __msecs_to_jiffies(arg0: u32) -> u64;
    fn __bad_udelay();
    fn __udelay(arg0: u64);
    fn __const_udelay(arg0: u64);
    fn msleep(arg0: u32);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn __init_swait_queue_head(
        arg0: *mut swait_queue_head,
        arg1: *const u8,
        arg2: *mut lock_class_key,
    );
    fn wait_for_completion_timeout(arg0: *mut completion, arg1: u64) -> u64;
    fn complete(arg0: *mut completion);
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn synchronize_irq(arg0: u32);
    fn request_threaded_irq(
        arg0: u32,
        arg1: Option<unsafe extern "C" fn(i32, *mut ()) -> u32>,
        arg2: Option<unsafe extern "C" fn(i32, *mut ()) -> u32>,
        arg3: u64,
        arg4: *const u8,
        arg5: *mut (),
    ) -> i32;
    fn free_irq(arg0: u32, arg1: *mut ()) -> *const ();
    fn irq_set_irq_wake(arg0: u32, arg1: u32) -> i32;
    fn bus_register_notifier(arg0: *const bus_type, arg1: *mut notifier_block) -> i32;
    fn bus_unregister_notifier(arg0: *const bus_type, arg1: *mut notifier_block) -> i32;
    fn device_set_wakeup_capable(arg0: *mut device, arg1: bool);
    fn device_set_wakeup_enable(arg0: *mut device, arg1: bool) -> i32;
    fn set_primary_fwnode(arg0: *mut device, arg1: *mut fwnode_handle);
    fn serio_interrupt(arg0: *mut serio, arg1: u8, arg2: u32) -> u32;
    fn __serio_register_port(arg0: *mut serio, arg1: *mut module);
    fn serio_unregister_port(arg0: *mut serio);
    fn platform_device_unregister(arg0: *mut platform_device);
    fn platform_device_alloc(arg0: *const u8, arg1: i32) -> *mut platform_device;
    fn platform_device_add(arg0: *mut platform_device) -> i32;
    fn platform_device_put(arg0: *mut platform_device);
    fn __platform_driver_register(
        arg0: *mut platform_driver,
        arg1: *mut module,
        arg2: *const u8,
    ) -> i32;
    fn platform_driver_unregister(arg0: *mut platform_driver);
    fn pm_suspend_default_s2idle() -> bool;
    fn __dev_fwnode_const(arg0: *const device) -> *const fwnode_handle;
    fn __dev_fwnode(arg0: *mut device) -> *mut fwnode_handle;
    fn seq_buf_printf(arg0: *mut seq_buf, arg1: *const u8, ...) -> i32;
    fn dmi_check_system(arg0: *const dmi_system_id) -> i32;
    fn dmi_first_match(arg0: *const dmi_system_id) -> *const dmi_system_id;
    fn pnp_get_resource(arg0: *mut pnp_dev, arg1: u64, arg2: u32) -> *mut resource;
    fn pnp_register_driver(arg0: *mut pnp_driver) -> i32;
    fn pnp_unregister_driver(arg0: *mut pnp_driver);
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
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

impl __SlateRecord_types_h_188 {
    const ZERO: Self = Self {
        counter: 0i32,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_types_h_200 {
    refcnt: __SlateRecord_types_h_188,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct cacheline_padding {
    x: [u8; 0],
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
struct io_bitmap {}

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

impl qspinlock {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_qspinlock_types_h_15::ZERO,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_qspinlock_types_h_15 {
    val: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_qspinlock_types_h_24,
    __slate_anon_2: __SlateRecord_qspinlock_types_h_28,
}

impl __SlateRecord_qspinlock_types_h_15 {
    const ZERO: Self = Self {
        val: __SlateRecord_types_h_188::ZERO,
    };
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
struct lockdep_map {}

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
struct raw_spinlock {
    raw_lock: qspinlock,
}

impl raw_spinlock {
    const ZERO: Self = Self {
        raw_lock: qspinlock::ZERO,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct fred_cs {
    __slate_bits_0: __slate_bits::__SlateBits94U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fred_ss {
    __slate_bits_0: __slate_bits::__SlateBits95U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pt_regs {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    bp: u64,
    bx: u64,
    r11: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    ax: u64,
    cx: u64,
    dx: u64,
    si: u64,
    di: u64,
    orig_ax: u64,
    ip: u64,
    __slate_anon_17: __SlateRecord_ptrace_h_144,
    flags: u64,
    sp: u64,
    __slate_anon_20: __SlateRecord_ptrace_h_156,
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
union __SlateRecord_ptrace_h_144 {
    cs: u16,
    csx: u64,
    fred_cs: fred_cs,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_ptrace_h_156 {
    ss: u16,
    ssx: u64,
    fred_ss: fred_ss,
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
    __slate_bits_0: __slate_bits::__SlateBits118U0,
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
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
    __slate_bits_0: __slate_bits::__SlateBits123U0,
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
    __slate_bits_0: __slate_bits::__SlateBits124U0,
    pkru: u32,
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

impl optimistic_spin_queue {
    const ZERO: Self = Self {
        tail: __SlateRecord_types_h_188::ZERO,
    };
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

impl mutex {
    const ZERO: Self = Self {
        owner: __SlateRecord_types_h_195::ZERO,
        wait_lock: raw_spinlock::ZERO,
        osq: optimistic_spin_queue::ZERO,
        first_waiter: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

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
struct futex_unlock_cs_range {
    start_ip: u64,
    len: u32,
    pop_size32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_ranges {
    cs_ranges: [futex_unlock_cs_range; 2],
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
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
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
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct sysv_sem {
    undo_list: *mut sem_undo_list,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sysv_shm {
    shm_clist: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
struct futex_private_hash {}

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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
struct task_cputime {
    stime: u64,
    utime: u64,
    sum_exec_runtime: u64,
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
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct k_sigaction {
    sa: sigaction,
}

// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
#[inline(always)]
fn spinlock_check(lock: *mut spinlock) -> *mut raw_spinlock {
    unsafe { core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock) }
}

#[inline(always)]
fn spin_lock_irq(lock: *mut spinlock) {
    unsafe {
        raw_spin_lock_irq!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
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

static class_spinlock_irq_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_620 {
    lock: *mut spinlock,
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

#[inline(always)]
fn class_spinlock_irq_destructor(_T: *mut __SlateRecord_spinlock_h_620) {
    spin_unlock_irq(unsafe { (*_T).lock });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_signal_types_h_13 {
    si_signo: i32,
    si_errno: i32,
    si_code: i32,
    _sifields: __sifields,
}

#[inline(always)]
fn class_spinlock_irq_lock_ptr(_T: &__SlateRecord_spinlock_h_620) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut spinlock) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_spinlock_irq_constructor(l: *mut spinlock) -> __SlateRecord_spinlock_h_620 {
    let mut _t: __SlateRecord_spinlock_h_620 = __SlateRecord_spinlock_h_620 {
        lock: l,
    };
    let _T: *mut __SlateRecord_spinlock_h_620 = core::ptr::addr_of_mut!(_t);
    spin_lock_irq(unsafe { (*_T).lock });
    return _t;
}

#[inline(always)]
fn __class_spinlock_irq_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_620) {}

static class_spinlock_irqsave_is_conditional: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_spinlock_h_642 {
    lock: *mut spinlock,
    flags: u64,
}

impl __SlateRecord_spinlock_h_642 {
    const ZERO: Self = Self {
        lock: core::ptr::null_mut(),
        flags: 0u64,
    };
}

#[inline(always)]
fn class_spinlock_irqsave_destructor(_T: *mut __SlateRecord_spinlock_h_642) {
    unsafe { spin_unlock_irqrestore((*_T).lock, (*_T).flags) };
}

#[inline(always)]
fn class_spinlock_irqsave_lock_ptr(_T: &__SlateRecord_spinlock_h_642) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut spinlock) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_spinlock_irqsave_constructor(l: *mut spinlock) -> __SlateRecord_spinlock_h_642 {
    let mut _t: __SlateRecord_spinlock_h_642 = __SlateRecord_spinlock_h_642 {
        lock: l,
        ..__SlateRecord_spinlock_h_642::ZERO
    };
    let _T: *mut __SlateRecord_spinlock_h_642 = core::ptr::addr_of_mut!(_t);
    unsafe {
        spin_lock_irqsave!((*_T).lock, (*_T).flags);
    }
    return _t;
}

#[inline(always)]
fn __class_spinlock_irqsave_cleanup_ctx(_T: *mut *mut __SlateRecord_spinlock_h_642) {}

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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimers {
    bases: [posix_cputimer_base; 3],
    timers_active: u32,
    expiry_active: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_cputimers_work {
    work: callback_head,
    mutex: mutex,
    scheduled: u32,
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
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uidgid_types_h_11 {
    val: u32,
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
struct unwind_cache {
    unwind_completed: u64,
    nr_entries: u32,
    entries: [u64; 0],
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
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
}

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
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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
    __slate_bits_0: __slate_bits::__SlateBits286U0,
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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_ipi_mask {
    __slate_anon_0: __SlateRecord_sched_h_826,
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
// This thread should not be frozen
// I am kswapd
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
struct files_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_restriction {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rt_mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

fn _msecs_to_jiffies(m: u32) -> u64 {
    ((m as i64).wrapping_add(MSEC_PER_SEC / (HZ as i64)).wrapping_sub(1)
        / (MSEC_PER_SEC / (HZ as i64))) as u64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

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
struct vm_struct {}

#[inline(always)]
fn udelay(usec: u64) {
    if unsafe { __slate_intrinsic_f217c4720f04f6db(usec) } {
        if usec >= (DELAY_CONST_MAX as u64) {
            unsafe { __bad_udelay() };
        } else {
            unsafe { __const_udelay(usec.wrapping_mul(UDELAY_CONST_MULT!())) };
        }
    } else {
        unsafe { __udelay(usec) };
    }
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
struct hlist_nulls_node {
    next: *mut hlist_nulls_node,
    pprev: *mut *mut hlist_nulls_node,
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
struct kref {
    refcount: refcount_struct,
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

fn init_completion(x: *mut completion) {
    unsafe {
        (*x).done = 0;
    }
    unsafe {
        __init_swait_queue_head(
            core::ptr::addr_of_mut!((*x).wait),
            c"&x->wait".as_ptr() as *const u8,
            core::ptr::addr_of_mut!(__key),
        )
    };
}

static mut __key: lock_class_key = unsafe { core::mem::zeroed() };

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
struct rcu_work {
    work: work_struct,
    rcu: callback_head,
    wq: *mut workqueue_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct srcu_ctr {
    srcu_locks: __SlateRecord_types_h_195,
    srcu_unlocks: __SlateRecord_types_h_195,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe {}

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

// Suits me
// Don't call further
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
struct uprobe_xol_ops {}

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
struct percpu_counter {
    lock: raw_spinlock,
    count: i64,
    list: list_head,
    counters: *mut i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_286 {
    val: u64,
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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mm_types_h_701 {
    v: u64,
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
struct vm_userfaultfd_ctx {}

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
struct pfnmap_track_ctx {
    kref: kref,
    pfn: u64,
    size: u64,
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
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits423U0,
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
struct x86_guest {
    enc_status_change_prepare: Option<unsafe extern "C" fn(u64, i32, bool) -> i32>,
    enc_status_change_finish: Option<unsafe extern "C" fn(u64, i32, bool) -> i32>,
    enc_tlb_flush_required: Option<unsafe extern "C" fn(bool) -> bool>,
    enc_cache_flush_required: Option<unsafe extern "C" fn() -> bool>,
    enc_kexec_begin: Option<unsafe extern "C" fn()>,
    enc_kexec_finish: Option<unsafe extern "C" fn()>,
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
struct x86_legacy_devices {
    pnpbios: i32,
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
struct x86_legacy_features {
    i8042: u32,
    rtc: i32,
    warm_reset: i32,
    no_vga: i32,
    reserve_bios_regions: i32,
    devices: x86_legacy_devices,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct x86_hyper_runtime {
    pin_vcpu: Option<unsafe extern "C" fn(i32)>,
    sev_es_hcall_prepare: Option<unsafe extern "C" fn(*mut ghcb, *mut pt_regs)>,
    sev_es_hcall_finish: Option<unsafe extern "C" fn(*mut ghcb, *mut pt_regs) -> bool>,
    is_private_mmio: Option<unsafe extern "C" fn(u64) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct x86_platform_ops {
    calibrate_cpu: Option<unsafe extern "C" fn() -> u64>,
    calibrate_tsc: Option<unsafe extern "C" fn() -> u64>,
    get_wallclock: Option<unsafe extern "C" fn(*mut timespec64)>,
    set_wallclock: Option<unsafe extern "C" fn(*const timespec64) -> i32>,
    iommu_shutdown: Option<unsafe extern "C" fn()>,
    is_untracked_pat_range: Option<unsafe extern "C" fn(u64, u64) -> bool>,
    nmi_init: Option<unsafe extern "C" fn()>,
    get_nmi_reason: Option<unsafe extern "C" fn() -> u8>,
    save_sched_clock_state: Option<unsafe extern "C" fn()>,
    restore_sched_clock_state: Option<unsafe extern "C" fn()>,
    apic_post_init: Option<unsafe extern "C" fn()>,
    legacy: x86_legacy_features,
    set_legacy_features: Option<unsafe extern "C" fn()>,
    realmode_reserve: Option<unsafe extern "C" fn()>,
    realmode_init: Option<unsafe extern "C" fn()>,
    hyper: x86_hyper_runtime,
    guest: x86_guest,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ghcb {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_poll {
    event: __SlateRecord_types_h_188,
    wait: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table {
    procname: *const u8,
    data: *mut (),
    maxlen: i32,
    mode: u16,
    proc_handler: Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>,
    poll: *mut ctl_table_poll,
    extra1: *mut (),
    extra2: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_node {
    node: rb_node,
    header: *mut ctl_table_header,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_header {
    __slate_anon_0: __SlateRecord_sysctl_h_254,
    unregistering: *mut completion,
    ctl_table_arg: *const ctl_table,
    root: *mut ctl_table_root,
    set: *mut ctl_table_set,
    parent: *mut ctl_dir,
    node: *mut ctl_node,
    inodes: hlist_head,
    r#type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_dir {
    header: ctl_table_header,
    root: rb_root,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_set {
    is_seen: Option<unsafe extern "C" fn(*mut ctl_table_set) -> i32>,
    dir: ctl_dir,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_table_root {
    default_set: ctl_table_set,
    lookup: Option<unsafe extern "C" fn(*mut ctl_table_root) -> *mut ctl_table_set>,
    set_ownership: Option<unsafe extern "C" fn(*mut ctl_table_header, *mut __SlateRecord_uidgid_types_h_7, *mut __SlateRecord_uidgid_types_h_11)>,
    permissions: Option<unsafe extern "C" fn(*mut ctl_table_header, *const ctl_table) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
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
union __SlateRecord_sysctl_h_254 {
    __slate_anon_0: __SlateRecord_sysctl_h_255,
    rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_sysctl_h_255 {
    ctl_table: *const ctl_table,
    ctl_table_size: i32,
    used: i32,
    count: i32,
    nreg: i32,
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
struct folio_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
// xas_for_each() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
// @max: Maximum index to retrieve from array.
//
// The loop body will be executed for each entry present in the xarray
// between the current xas position and @max.  @entry will be set to
// the entry retrieved from the xarray.  It is safe to delete entries
// from the array in the loop body.  You should hold either the RCU lock
// or the xa_lock while iterating.  If you need to drop the lock, call
// xas_pause() first.
#[repr(C)]
#[derive(Clone, Copy)]
struct list_lru_one {
    list: list_head,
    nr_items: i64,
    lock: spinlock,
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
struct keyring_index_key {
    hash: u64,
    __slate_anon_1: __SlateRecord_key_h_117,
    r#type: *mut key_type,
    domain_tag: *mut key_tag,
    description: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
struct mnt_idmap {}

#[repr(C)]
#[derive(Clone, Copy)]
struct group_info {
    usage: refcount_struct,
    ngroups: i32,
    gid: [__SlateRecord_uidgid_types_h_11; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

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
struct key_type {}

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

fn hrtimer_get_expires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer).node.expires }
}

fn hrtimer_get_softexpires(timer: *const hrtimer) -> i64 {
    unsafe { (*timer)._softexpires }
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

fn hrtimer_start_expires(timer: *mut hrtimer, mode: u32) {
    let mut soft: i64 = 0;
    let mut hard: i64 = 0;
    let mut delta: u64 = 0;
    soft = hrtimer_get_softexpires(timer as *const hrtimer);
    hard = hrtimer_get_expires(timer as *const hrtimer);
    delta = ktime_to_ns(ktime_sub!(hard, soft)) as u64;
    unsafe { hrtimer_start_range_ns(timer, soft, delta, mode) };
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

fn hrtimer_restart(timer: *mut hrtimer) {
    hrtimer_start_expires(timer, HRTIMER_MODE_ABS);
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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct core_state {
    nr_threads: __SlateRecord_types_h_188,
    dumper: core_thread,
    startup: completion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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
    __slate_bits_0: __slate_bits::__SlateBits289U0,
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
struct xattr_handler {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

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
struct path {
    mnt: *mut vfsmount,
    dentry: *mut dentry,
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
struct delayed_call {
    r#fn: Option<unsafe extern "C" fn(*mut ())>,
    arg: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct request_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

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
    __slate_bits_0: __slate_bits::__SlateBits602U0,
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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct poll_table_struct {}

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
struct fsnotify_mark_connector {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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

// XArray tags, for tagging dirty and writeback pages in the pagecache.
#[repr(C)]
#[derive(Clone, Copy)]
struct inode_state_flags {
    __state: u32,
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
struct io_uring_cmd {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
struct idr {
    idr_rt: xarray,
    idr_base: u32,
    idr_next: u32,
}

// The IDR API does not expose the tagging functionality of the radix tree
// to users.  Use tag 0 to track whether a node has free space below it.
// Set the IDR flag and the IDR_FREE tag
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
    __slate_bits_0: __slate_bits::__SlateBits671U0,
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
    __slate_bits_0: __slate_bits::__SlateBits614U0,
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
struct module_param_attrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kset {
    list: list_head,
    list_lock: spinlock,
    kobj: kobject,
    uevent_ops: *const kset_uevent_ops,
}

// One for each parameter, describing how to use it.  Some files do
// multiple of these per line, so can't just use MODULE_INFO.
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
struct proc_dir_entry {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kparam_array {
    max: u32,
    elemsize: u32,
    num: *mut u32,
    ops: *const kernel_param_ops,
    elem: *mut (),
}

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
// All the helper functions
//
// The macros to do compile-time type checking stolen from Jakub
// Jelinek, who IIRC came up with this idea for the 2.4 module init code.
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
struct wake_irq {}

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
struct dev_pm_qos {}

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

// module_init() - driver initialization entry point
// @x: function to be run at kernel boot time or module insertion
//
// module_init() will either be called during do_initcalls() (if
// builtin) or at module insertion time (if a module).  There can only
// be one per module.
// module_exit() - driver exit entry point
// @x: function to be run when driver is removed
//
// module_exit() will wrap the driver clean-up code
// with cleanup_module() when used with rmmod when
// the driver is a module.  If the driver is statically
// compiled into the kernel, module_exit() has no effect.
// There can only be one per module.
// The following license idents are currently accepted as indicating free
// software modules
//
// 	"GPL"				[GNU Public License v2]
// 	"GPL v2"			[GNU Public License v2]
// 	"GPL and additional rights"	[GNU Public License v2 rights and more]
// 	"Dual BSD/GPL"			[GNU Public License v2
// 					 or BSD license choice]
// 	"Dual MIT/GPL"			[GNU Public License v2
// 					 or MIT license choice]
// 	"Dual MPL/GPL"			[GNU Public License v2
// 					 or Mozilla license choice]
//
// The following other idents are available
//
// 	"Proprietary"			[Non free products]
//
// Both "GPL v2" and "GPL" (the latter also in dual licensed strings) are
// merely stating that the module is licensed under the GPL v2, but are not
// telling whether "GPL v2 only" or "GPL v2 or later". The reason why there
// are two variants is a historic and failed attempt to convey more
// information in the MODULE_LICENSE string. For module loading the
// "only/or later" distinction is completely irrelevant and does neither
// replace the proper license identifiers in the corresponding source file
// nor amends them in any way. The sole purpose is to make the
// 'Proprietary' flagging work and to refuse to bind symbols which are
// exported with EXPORT_SYMBOL_GPL when a non free module is loaded.
//
// In the same way "BSD" is not a clear license information. It merely
// states, that the module is licensed under one of the compatible BSD
// license variants. The detailed and correct license information is again
// to be found in the corresponding source files.
//
// There are dual licensed components, but when running with Linux it is the
// GPL that is relevant so this is a non issue. Similarly LGPL linked with GPL
// is a GPL combined work.
//
// This exists for several reasons
// 1.	So modinfo can show license info for users wanting to vet their setup
// 	is free
// 2.	So the community can ignore bug reports including proprietary modules
// 3.	So vendors can do likewise based on their own policies
// Author(s), use "Name <email>" or just "Name", for multiple
// authors use multiple MODULE_AUTHOR() statements/lines.
// What your module does.
// Format: __mod_device_table__kmod_<modname>__<type>__<name>
// Parts of the string `__kmod_` and `__` are used as delimiters when parsing
// a symbol in file2alias.c
// Creates an alias so file2alias.c can find device table.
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

fn request_irq(
    irq: u32,
    handler: Option<unsafe extern "C" fn(i32, *mut ()) -> u32>,
    flags: u64,
    name: *const u8,
    dev: *mut (),
) -> i32 {
    unsafe {
        request_threaded_irq(
            irq,
            handler,
            None,
            flags | (IRQF_COND_ONESHOT as u64),
            name,
            dev,
        )
    }
}

fn enable_irq_wake(irq: u32) -> i32 {
    unsafe { irq_set_irq_wake(irq, 1u32) }
}

fn disable_irq_wake(irq: u32) -> i32 {
    unsafe { irq_set_irq_wake(irq, 0u32) }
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
struct resource {
    start: u64,
    end: u64,
    name: *const u8,
    flags: u64,
    desc: u64,
    parent: *mut resource,
    sibling: *mut resource,
    child: *mut resource,
}

// Resource type
// Resource extended types
// No address assigned yet
fn resource_size(res: *const resource) -> u64 {
    unsafe { (*res).end.wrapping_sub((*res).start).wrapping_add(1) }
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

impl dev_pm_ops {
    const ZERO: Self = Self {
        prepare: None,
        complete: None,
        suspend: None,
        resume: None,
        freeze: None,
        thaw: None,
        poweroff: None,
        restore: None,
        suspend_late: None,
        resume_early: None,
        freeze_late: None,
        thaw_early: None,
        poweroff_late: None,
        restore_early: None,
        suspend_noirq: None,
        resume_noirq: None,
        freeze_noirq: None,
        thaw_noirq: None,
        poweroff_noirq: None,
        restore_noirq: None,
        runtime_suspend: None,
        runtime_resume: None,
        runtime_idle: None,
    };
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
    __slate_bits_0: __slate_bits::__SlateBits724U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits724U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits724U2,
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
    __slate_bits_3: __slate_bits::__SlateBits724U3,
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
struct mfd_cell {}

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
struct pdev_archdata {}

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
struct ipc_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct proc_ns_operations {}

#[repr(C)]
#[derive(Clone, Copy)]
struct time_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uts_namespace {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_ns_common_types_h_112 {
    __ns_ref: refcount_struct,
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
union __SlateRecord_user_namespace_h_26 {
    __slate_anon_0: __SlateRecord_user_namespace_h_27,
    __slate_anon_1: __SlateRecord_user_namespace_h_31,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_user_namespace_h_27 {
    extent: [uid_gid_extent; 5],
    nr_extents: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_user_namespace_h_31 {
    forward: *mut uid_gid_extent,
    reverse: *mut uid_gid_extent,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct binfmt_misc {}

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
    __slate_bits_0: __slate_bits::__SlateBits721U0,
}

fn device_may_wakeup(dev: *mut device) -> bool {
    (unsafe { (*dev).power.__slate_bits_0.__get_can_wakeup() })
        && !::slate_support::opaque_is_null(unsafe { (*dev).power.wakeup })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serio_device_id {
    r#type: u8,
    extra: u8,
    id: u8,
    proto: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct serio {
    port_data: *mut (),
    name: [u8; 32],
    phys: [u8; 32],
    firmware_id: [u8; 128],
    manual_bind: bool,
    id: serio_device_id,
    lock: spinlock,
    write: Option<unsafe extern "C" fn(*mut serio, u8) -> i32>,
    open: Option<unsafe extern "C" fn(*mut serio) -> i32>,
    close: Option<unsafe extern "C" fn(*mut serio)>,
    start: Option<unsafe extern "C" fn(*mut serio) -> i32>,
    stop: Option<unsafe extern "C" fn(*mut serio)>,
    parent: *mut serio,
    child_node: list_head,
    children: list_head,
    depth: u32,
    drv: *mut serio_driver,
    drv_mutex: mutex,
    dev: device,
    node: list_head,
    ps2_cmd_mutex: *mut mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_taskset {}

#[repr(C)]
#[derive(Clone, Copy)]
struct serio_driver {
    description: *const u8,
    id_table: *const serio_device_id,
    manual_bind: bool,
    write_wakeup: Option<unsafe extern "C" fn(*mut serio)>,
    interrupt: Option<unsafe extern "C" fn(*mut serio, u8, u32) -> u32>,
    connect: Option<unsafe extern "C" fn(*mut serio, *mut serio_driver) -> i32>,
    reconnect: Option<unsafe extern "C" fn(*mut serio) -> i32>,
    fast_reconnect: Option<unsafe extern "C" fn(*mut serio) -> i32>,
    disconnect: Option<unsafe extern "C" fn(*mut serio)>,
    cleanup: Option<unsafe extern "C" fn(*mut serio)>,
    driver: device_driver,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct platform_device_id {
    name: [u8; 24],
    driver_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct platform_device {
    name: *const u8,
    id: i32,
    id_auto: bool,
    dev: device,
    platform_dma_mask: u64,
    dma_parms: device_dma_parameters,
    num_resources: u32,
    resource: *mut resource,
    id_entry: *const platform_device_id,
    mfd_cell: *mut mfd_cell,
    archdata: pdev_archdata,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct platform_driver {
    probe: Option<unsafe extern "C" fn(*mut platform_device) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut platform_device)>,
    shutdown: Option<unsafe extern "C" fn(*mut platform_device)>,
    suspend: Option<unsafe extern "C" fn(*mut platform_device, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut platform_device) -> i32>,
    driver: device_driver,
    id_table: *const platform_device_id,
    prevent_deferred_probe: bool,
    driver_managed_dma: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {
    version: u16,
    ac_exitcode: u32,
    ac_flag: u8,
    ac_nice: u8,
    cpu_count: u64,
    cpu_delay_total: u64,
    blkio_count: u64,
    blkio_delay_total: u64,
    swapin_count: u64,
    swapin_delay_total: u64,
    cpu_run_real_total: u64,
    cpu_run_virtual_total: u64,
    ac_comm: [u8; 32],
    ac_sched: u8,
    ac_pad: [u8; 3],
    __slate_pad_15: [u8; 4],
    ac_uid: u32,
    ac_gid: u32,
    ac_pid: u32,
    ac_ppid: u32,
    ac_btime: u32,
    ac_etime: u64,
    ac_utime: u64,
    ac_stime: u64,
    ac_minflt: u64,
    ac_majflt: u64,
    coremem: u64,
    virtmem: u64,
    hiwater_rss: u64,
    hiwater_vm: u64,
    read_char: u64,
    write_char: u64,
    read_syscalls: u64,
    write_syscalls: u64,
    read_bytes: u64,
    write_bytes: u64,
    cancelled_write_bytes: u64,
    nvcsw: u64,
    nivcsw: u64,
    ac_utimescaled: u64,
    ac_stimescaled: u64,
    cpu_scaled_run_real_total: u64,
    freepages_count: u64,
    freepages_delay_total: u64,
    thrashing_count: u64,
    thrashing_delay_total: u64,
    ac_btime64: u64,
    compact_count: u64,
    compact_delay_total: u64,
    ac_tgid: u32,
    ac_tgetime: u64,
    ac_exe_dev: u64,
    ac_exe_inode: u64,
    wpcopy_count: u64,
    wpcopy_delay_total: u64,
    irq_count: u64,
    irq_delay_total: u64,
    cpu_delay_max: u64,
    cpu_delay_min: u64,
    blkio_delay_max: u64,
    blkio_delay_min: u64,
    swapin_delay_max: u64,
    swapin_delay_min: u64,
    freepages_delay_max: u64,
    freepages_delay_min: u64,
    thrashing_delay_max: u64,
    thrashing_delay_min: u64,
    compact_delay_max: u64,
    compact_delay_min: u64,
    wpcopy_delay_max: u64,
    wpcopy_delay_min: u64,
    irq_delay_max: u64,
    irq_delay_min: u64,
    cpu_delay_max_ts: __kernel_timespec,
    blkio_delay_max_ts: __kernel_timespec,
    swapin_delay_max_ts: __kernel_timespec,
    freepages_delay_max_ts: __kernel_timespec,
    thrashing_delay_max_ts: __kernel_timespec,
    compact_delay_max_ts: __kernel_timespec,
    wpcopy_delay_max_ts: __kernel_timespec,
    irq_delay_max_ts: __kernel_timespec,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cgroup_defs_h_644 {
    __slate_anon_0: __SlateRecord_cgroup_defs_h_645,
    __slate_anon_1: __SlateRecord_cgroup_defs_h_646,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_645 {
    __empty_ancestors: __SlateRecord_cgroup_defs_h_645_2,
    ancestors: [*mut cgroup; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_645_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_646 {
    _root_ancestor: *mut cgroup,
    __slate_anon_1: __SlateRecord_cgroup_defs_h_648,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_648 {
    __empty__low_ancestors: __SlateRecord_cgroup_defs_h_648_2,
    _low_ancestors: [*mut cgroup; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cgroup_defs_h_648_2 {}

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
struct ns_tree_root {
    ns_rb: rb_root,
    ns_list_head: list_head,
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
struct ns_tree_node {
    ns_node: rb_node,
    ns_list_entry: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_stats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_holder_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct partition_meta_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_cluster_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_tree {
    ns_id: u64,
    __ns_ref_active: __SlateRecord_types_h_188,
    ns_unified_node: ns_tree_node,
    ns_tree_node: ns_tree_node,
    ns_owner_node: ns_tree_node,
    ns_owner_root: ns_tree_root,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_common {
    __slate_anon_0: __SlateRecord_ns_common_types_h_112,
    ns_type: u32,
    stashed: *mut dentry,
    ops: *const proc_ns_operations,
    inum: u32,
    __slate_anon_5: ns_tree,
    ns_rcu: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct nsproxy {
    count: refcount_struct,
    uts_ns: *mut uts_namespace,
    ipc_ns: *mut ipc_namespace,
    mnt_ns: *mut mnt_namespace,
    pid_ns_for_children: *mut pid_namespace,
    net_ns: *mut net,
    time_ns: *mut time_namespace,
    time_ns_for_children: *mut time_namespace,
    cgroup_ns: *mut cgroup_namespace,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uid_gid_extent {
    first: u32,
    lower_first: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_34 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_34_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_34_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_34_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_34_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_34_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_38 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_38_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_38_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_38_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_38_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_38_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_42 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_42_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_42_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_42_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_42_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_42_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_46 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_46_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_46_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_46_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_46_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_46_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_50 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_50_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_50_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_50_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_50_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_50_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_84 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_84_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_84_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_84_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_84_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_84_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_88 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_88_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_88_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_88_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_88_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_88_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_92 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_92_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_92_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_92_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_92_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_92_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_96 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_96_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_96_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_96_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_96_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_96_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_100 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_100_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_100_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_100_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_100_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_100_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_104 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_104_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_104_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_104_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_104_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_104_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_109 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_109_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_109_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_109_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_109_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_109_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_115 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_115_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_115_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_115_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_115_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_115_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_120 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_120_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_120_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_120_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_120_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_120_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_126 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_126_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_126_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_126_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_126_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_126_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_130 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_130_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_130_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_130_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_130_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_130_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uid_gid_map {
    __slate_anon_0: __SlateRecord_user_namespace_h_26,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {
    uid_map: uid_gid_map,
    gid_map: uid_gid_map,
    projid_map: uid_gid_map,
    parent: *mut user_namespace,
    level: i32,
    owner: __SlateRecord_uidgid_types_h_7,
    group: __SlateRecord_uidgid_types_h_11,
    ns: ns_common,
    flags: u64,
    parent_could_setfcap: bool,
    keyring_name_list: list_head,
    user_keyring_register: *mut key,
    keyring_sem: rw_semaphore,
    work: work_struct,
    set: ctl_table_set,
    sysctls: *mut ctl_table_header,
    ucounts: *mut ucounts,
    ucount_max: [i64; 11],
    rlimit_max: [i64; 4],
    binfmt_misc: *mut binfmt_misc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ucounts {
    node: hlist_nulls_node,
    ns: *mut user_namespace,
    uid: __SlateRecord_uidgid_types_h_7,
    rcu: callback_head,
    count: __SlateRecord_types_h_200,
    ucount: [__SlateRecord_types_h_195; 11],
    rlimit: [__SlateRecord_types_h_195; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernel_stat {
    irqs_sum: u64,
    softirqs: [u32; 10],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pnp_h_21 {
    id: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct u64_stats_sync {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_bpf {}

#[repr(C)]
#[derive(Clone, Copy)]
struct psi_group {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_file {
    kn: *mut kernfs_node,
    notified_at: u64,
    notify_timer: timer_list,
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_subsys_state {
    cgroup: *mut cgroup,
    ss: *mut cgroup_subsys,
    refcnt: percpu_ref,
    rstat_cpu: *mut css_rstat_cpu,
    sibling: list_head,
    children: list_head,
    id: i32,
    flags: u32,
    serial_nr: u64,
    online_cnt: __SlateRecord_types_h_188,
    destroy_work: work_struct,
    destroy_rwork: rcu_work,
    parent: *mut cgroup_subsys_state,
    nr_descendants: i32,
    nr_populated_csets: i32,
    nr_populated_children: i32,
    kill_finish_work: work_struct,
    rstat_flush_next: *mut cgroup_subsys_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_set {
    subsys: [*mut cgroup_subsys_state; 14],
    refcount: refcount_struct,
    dom_cset: *mut css_set,
    dfl_cgrp: *mut cgroup,
    nr_tasks: i32,
    tasks: list_head,
    mg_tasks: list_head,
    dying_tasks: list_head,
    task_iters: list_head,
    e_cset_node: [list_head; 14],
    threaded_csets: list_head,
    threaded_csets_node: list_head,
    hlist: hlist_node,
    cgrp_links: list_head,
    mg_src_preload_node: list_head,
    mg_dst_preload_node: list_head,
    mg_node: list_head,
    mg_src_cgrp: *mut cgroup,
    mg_dst_cgrp: *mut cgroup,
    mg_dst_cset: *mut css_set,
    dead: bool,
    callback_head: callback_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_base_stat {
    cputime: task_cputime,
    ntime: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct css_rstat_cpu {
    updated_children: *mut cgroup_subsys_state,
    updated_next: *mut cgroup_subsys_state,
    lnode: llist_node,
    owner: *mut cgroup_subsys_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1339 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1339_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1340 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1340_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1341 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1341_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1369 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1369_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1370 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1370_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1371 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1371_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1377 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_i8042_c_1377_2 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const X86_LEGACY_I8042_PLATFORM_ABSENT: u32 = 0;

const X86_LEGACY_I8042_EXPECTED_PRESENT: u32 = 2;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const KERNEL_PARAM_OPS_FL_NOARG: u32 = 1;

const IRQ_NONE: u32 = 0;

const IRQ_HANDLED: u32 = 1;

const PROBE_FORCE_SYNCHRONOUS: u32 = 2;

const I8042_RESET_NEVER: u32 = 0;

const I8042_RESET_ALWAYS: u32 = 1;

const I8042_RESET_ON_S2RAM: u32 = 2;

const DMI_SYS_VENDOR: u32 = 6;

const DMI_PRODUCT_NAME: u32 = 7;

const DMI_PRODUCT_VERSION: u32 = 8;

const DMI_BOARD_VENDOR: u32 = 13;

const DMI_BOARD_NAME: u32 = 14;

const DMI_BOARD_VERSION: u32 = 15;

const DMI_CHASSIS_TYPE: u32 = 19;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits286U0 {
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
    pub struct __SlateBits570U0 {
        #[bits(1)]
        pub for_kupdate: u32,
        #[bits(1)]
        pub for_background: u32,
        #[bits(1)]
        pub tagged_writepages: u32,
        #[bits(1)]
        pub range_cyclic: u32,
        #[bits(1)]
        pub for_sync: u32,
        #[bits(1)]
        pub unpinned_netfs_wb: u32,
        #[bits(1)]
        pub no_cgroup_owner: u32,
        #[bits(1, access = na)]
        pub __slate_pad_7: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits602U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits724U0 {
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
    pub struct __SlateBits721U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits724U1 {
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
    pub struct __SlateBits724U2 {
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
    pub struct __SlateBits724U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits671U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits614U0 {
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
    pub struct __SlateBits123U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits423U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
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
    pub struct __SlateBits792U0 {
        #[bits(1)]
        pub early_init: bool,
        #[bits(1)]
        pub implicit_on_dfl: bool,
        #[bits(1)]
        pub threaded: bool,
        #[bits(5, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits289U0 {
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
    pub struct __SlateBits68U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits118U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits124U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits94U0 {
        #[bits(16)]
        pub cs: u64,
        #[bits(2)]
        pub sl: u64,
        #[bits(1)]
        pub wfe: u64,
        #[bits(45, access = na)]
        pub __slate_pad_3: u64,
    }
    #[bitfields::bitfield(u64, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits95U0 {
        #[bits(16)]
        pub ss: u64,
        #[bits(1)]
        pub sti: u64,
        #[bits(1)]
        pub swevent: u64,
        #[bits(1)]
        pub nmi: u64,
        #[bits(13, access = na)]
        pub __slate_pad_4: u16,
        #[bits(8)]
        pub vector: u64,
        #[bits(8, access = na)]
        pub __slate_pad_6: u8,
        #[bits(4)]
        pub r#type: u64,
        #[bits(4, access = na)]
        pub __slate_pad_8: u8,
        #[bits(1)]
        pub enclave: u64,
        #[bits(1)]
        pub l: u64,
        #[bits(1)]
        pub nested: u64,
        #[bits(1, access = na)]
        pub __slate_pad_12: u8,
        #[bits(4)]
        pub insnlen: u64,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits927U0 {
        #[bits(7)]
        pub slot: u8,
        #[bits(1)]
        pub exact_match: u8,
    }
}

impl __slate_bits::__SlateBits123U0 {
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

impl __slate_bits::__SlateBits118U0 {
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

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_rstat_base_cpu {
    bsync: u64_stats_sync,
    bstat: cgroup_base_stat,
    last_bstat: cgroup_base_stat,
    subtree_bstat: cgroup_base_stat,
    last_subtree_bstat: cgroup_base_stat,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_freezer_state {
    freeze: bool,
    e_freeze: bool,
    nr_frozen_descendants: i32,
    nr_frozen_tasks: i32,
    freeze_seq: seqcount_spinlock,
    freeze_start_nsec: u64,
    frozen_nsec: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup {
    self_: cgroup_subsys_state,
    flags: u64,
    level: i32,
    max_depth: i32,
    nr_descendants: i32,
    nr_dying_descendants: i32,
    max_descendants: i32,
    nr_populated_domain_children: i32,
    nr_populated_threaded_children: i32,
    nr_threaded_children: i32,
    kill_seq: u32,
    kn: *mut kernfs_node,
    procs_file: cgroup_file,
    events_file: cgroup_file,
    psi_files: [cgroup_file; 0],
    subtree_control: u32,
    subtree_ss_mask: u32,
    old_subtree_control: u32,
    old_subtree_ss_mask: u32,
    subsys: [*mut cgroup_subsys_state; 14],
    nr_dying_subsys: [i32; 14],
    root: *mut cgroup_root,
    cset_links: list_head,
    e_csets: [list_head; 14],
    dom_cgrp: *mut cgroup,
    old_dom_cgrp: *mut cgroup,
    rstat_base_cpu: *mut cgroup_rstat_base_cpu,
    _pad_: cacheline_padding,
    last_bstat: cgroup_base_stat,
    bstat: cgroup_base_stat,
    prev_cputime: prev_cputime,
    pidlists: list_head,
    pidlist_mutex: mutex,
    offline_waitq: wait_queue_head,
    release_agent_work: work_struct,
    psi: *mut psi_group,
    bpf: cgroup_bpf,
    freezer: cgroup_freezer_state,
    __slate_anon_38: __SlateRecord_cgroup_defs_h_644,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_root {
    kf_root: *mut kernfs_root,
    subsys_mask: u32,
    hierarchy_id: i32,
    root_list: list_head,
    rcu: callback_head,
    nr_cgrps: __SlateRecord_types_h_188,
    flags: u32,
    release_agent_path: [u8; 4096],
    name: [u8; 64],
    cgrp: cgroup,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cftype {
    name: [u8; 64],
    private: u64,
    max_write_len: u64,
    flags: u32,
    file_offset: u32,
    ss: *mut cgroup_subsys,
    node: list_head,
    kf_ops: *mut kernfs_ops,
    open: Option<unsafe extern "C" fn(*mut kernfs_open_file) -> i32>,
    release: Option<unsafe extern "C" fn(*mut kernfs_open_file)>,
    read_u64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype) -> u64>,
    read_s64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype) -> i64>,
    seq_show: Option<unsafe extern "C" fn(*mut seq_file, *mut ()) -> i32>,
    seq_start: Option<unsafe extern "C" fn(*mut seq_file, *mut i64) -> *mut ()>,
    seq_next: Option<unsafe extern "C" fn(*mut seq_file, *mut (), *mut i64) -> *mut ()>,
    seq_stop: Option<unsafe extern "C" fn(*mut seq_file, *mut ())>,
    write_u64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype, u64) -> i32>,
    write_s64: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, *mut cftype, i64) -> i32>,
    write: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut u8, u64, i64) -> i64>,
    poll: Option<unsafe extern "C" fn(*mut kernfs_open_file, *mut poll_table_struct) -> u32>,
    lockdep_key: lock_class_key,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_subsys {
    css_alloc: Option<unsafe extern "C" fn(*mut cgroup_subsys_state) -> *mut cgroup_subsys_state>,
    css_online: Option<unsafe extern "C" fn(*mut cgroup_subsys_state) -> i32>,
    css_offline: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_released: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_free: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_reset: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_killed: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    css_rstat_flush: Option<unsafe extern "C" fn(*mut cgroup_subsys_state, i32)>,
    css_extra_stat_show: Option<unsafe extern "C" fn(*mut seq_file, *mut cgroup_subsys_state) -> i32>,
    css_local_stat_show: Option<unsafe extern "C" fn(*mut seq_file, *mut cgroup_subsys_state) -> i32>,
    can_attach: Option<unsafe extern "C" fn(*mut cgroup_taskset) -> i32>,
    cancel_attach: Option<unsafe extern "C" fn(*mut cgroup_taskset)>,
    attach: Option<unsafe extern "C" fn(*mut cgroup_taskset)>,
    can_fork: Option<unsafe extern "C" fn(*mut task_struct, *mut css_set) -> i32>,
    cancel_fork: Option<unsafe extern "C" fn(*mut task_struct, *mut css_set)>,
    fork: Option<unsafe extern "C" fn(*mut task_struct)>,
    exit: Option<unsafe extern "C" fn(*mut task_struct)>,
    release: Option<unsafe extern "C" fn(*mut task_struct)>,
    bind: Option<unsafe extern "C" fn(*mut cgroup_subsys_state)>,
    __slate_bits_0: __slate_bits::__SlateBits792U0,
    id: i32,
    name: *const u8,
    legacy_name: *const u8,
    root: *mut cgroup_root,
    css_idr: idr,
    cfts: list_head,
    dfl_cftypes: *mut cftype,
    legacy_cftypes: *mut cftype,
    depends_on: u32,
    rstat_ss_lock: spinlock,
    lhead: *mut llist_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_namespace {
    ns: ns_common,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    root_cset: *mut css_set,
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
struct fprop_local_percpu {
    events: percpu_counter,
    period: u32,
    lock: raw_spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bdi_writeback {
    bdi: *mut backing_dev_info,
    state: u64,
    last_old_flush: u64,
    b_dirty: list_head,
    b_io: list_head,
    b_more_io: list_head,
    b_dirty_time: list_head,
    list_lock: spinlock,
    writeback_inodes: __SlateRecord_types_h_188,
    stat: [percpu_counter; 5],
    bw_time_stamp: u64,
    dirtied_stamp: u64,
    written_stamp: u64,
    write_bandwidth: u64,
    avg_write_bandwidth: u64,
    dirty_ratelimit: u64,
    balanced_dirty_ratelimit: u64,
    completions: fprop_local_percpu,
    dirty_exceeded: i32,
    start_all_reason: u32,
    work_lock: spinlock,
    work_list: list_head,
    dwork: delayed_work,
    bw_dwork: delayed_work,
    bdi_node: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {
    id: u64,
    rb_node: rb_node,
    bdi_list: list_head,
    ra_pages: u64,
    io_pages: u64,
    refcnt: kref,
    capabilities: u32,
    min_ratio: u32,
    max_ratio: u32,
    max_prop_frac: u32,
    tot_write_bandwidth: __SlateRecord_types_h_195,
    last_bdp_sleep: u64,
    wb: bdi_writeback,
    wb_list: list_head,
    wb_waitq: wait_queue_head,
    dev: *mut device,
    dev_name: [u8; 64],
    owner: *mut device,
    debug_dir: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_vec {
    bv_page: *mut page,
    bv_len: u32,
    bv_offset: u32,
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
struct folio_batch {
    nr: u8,
    i: u8,
    percpu_pvec_drained: bool,
    folios: [*mut folio; 31],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct writeback_control {
    nr_to_write: i64,
    pages_skipped: i64,
    range_start: i64,
    range_end: i64,
    sync_mode: u32,
    __slate_bits_0: __slate_bits::__SlateBits570U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_page_queue {
    folio: *mut folio,
    bit_nr: i32,
    wait: wait_queue_entry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct readahead_control {
    file: *mut file,
    mapping: *mut address_space,
    ra: *mut file_ra_state,
    _index: u64,
    _nr_pages: u32,
    _batch_count: u32,
    dropbehind: bool,
    _workingset: bool,
    _pflags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct reclaim_state {
    reclaimed: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_sequential_cluster {
    next: [u32; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {
    users: percpu_ref,
    flags: u64,
    prio: i16,
    list: plist_node,
    r#type: i8,
    max: u32,
    cluster_info: *mut swap_cluster_info,
    free_clusters: list_head,
    full_clusters: list_head,
    nonfull_clusters: [list_head; 1],
    frag_clusters: [list_head; 1],
    pages: u32,
    inuse_pages: __SlateRecord_types_h_195,
    global_cluster: *mut swap_sequential_cluster,
    global_cluster_lock: spinlock,
    swap_extent_root: rb_root,
    bdev: *mut block_device,
    swap_file: *mut file,
    comp: completion,
    lock: spinlock,
    discard_work: work_struct,
    reclaim_work: work_struct,
    discard_clusters: list_head,
    avail_list: plist_node,
    ops: *const swap_ops,
}

fn pm_suspend_via_firmware() -> bool {
    (unsafe { pm_suspend_global_flags as u64 }) & PM_SUSPEND_FLAG_FW_SUSPEND!() != 0
}

fn pm_resume_via_firmware() -> bool {
    (unsafe { pm_suspend_global_flags as u64 }) & PM_SUSPEND_FLAG_FW_RESUME!() != 0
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

#[inline(always)]
fn __outb(value: u8, port: u16) {
    unsafe {
        core::arch::asm!(
            "outb %al, %dx",
            in("ax") (value as u8) as u32,
            in("dx") port,
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn __inb(port: u16) -> u8 {
    let mut value: u8 = 0;
    {
        let __t0: u32;
        unsafe {
            core::arch::asm!(
                "inb %dx, %al",
                lateout("ax") __t0,
                in("dx") port,
                options(nostack, att_syntax),
            );
        }
        value = __t0 as u8;
    }
    value
}

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_620: [u8; 46] = *b"i8042.author=Vojtech Pavlik <vojtech@suse.cz>\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_621: [u8; 61] = *b"i8042.description=i8042 keyboard and mouse controller driver\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_622: [u8; 37] = *b"i8042.file=drivers/input/serio/i8042\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_623: [u8; 18] = *b"i8042.license=GPL\0";

static mut i8042_nokbd: bool = unsafe { core::mem::zeroed() };

fn __check_nokbd() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_nokbd)
}

static __param_str_nokbd: [u8; 12] = *b"i8042.nokbd\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_nokbd: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_nokbd) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_34>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_34_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_34_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_34_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_34_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_34_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_nokbd) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_624: [u8; 26] = *b"i8042.parmtype=nokbd:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_625: [u8; 47] = *b"i8042.parm=nokbd:Do not probe or use KBD port.\0";

static mut i8042_noaux: bool = unsafe { core::mem::zeroed() };

fn __check_noaux() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_noaux)
}

static __param_str_noaux: [u8; 12] = *b"i8042.noaux\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_noaux: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_noaux) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_38>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_38_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_38_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_38_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_38_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_38_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_noaux) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_626: [u8; 26] = *b"i8042.parmtype=noaux:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_627: [u8; 55] = *b"i8042.parm=noaux:Do not probe or use AUX (mouse) port.\0";

static mut i8042_nomux: bool = unsafe { core::mem::zeroed() };

fn __check_nomux() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_nomux)
}

static __param_str_nomux: [u8; 12] = *b"i8042.nomux\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_nomux: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_nomux) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_42>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_42_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_42_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_42_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_42_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_42_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_nomux) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_628: [u8; 26] = *b"i8042.parmtype=nomux:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_629: [u8; 84] = *b"i8042.parm=nomux:Do not check whether an active multiplexing controller is present.\0";

static mut i8042_unlock: bool = unsafe { core::mem::zeroed() };

fn __check_unlock() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_unlock)
}

static __param_str_unlock: [u8; 13] = *b"i8042.unlock\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_unlock: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_unlock) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_46>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_46_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_46_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_46_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_46_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_46_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_unlock) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_630: [u8; 27] = *b"i8042.parmtype=unlock:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_631: [u8; 40] = *b"i8042.parm=unlock:Ignore keyboard lock.\0";

static mut i8042_probe_defer: bool = unsafe { core::mem::zeroed() };

fn __check_probe_defer() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_probe_defer)
}

static __param_str_probe_defer: __SlateAlign16<[u8; 18]> = __SlateAlign16(
    *b"i8042.probe_defer\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_probe_defer: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_probe_defer.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_50>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_50_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_50_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_50_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_50_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_50_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_probe_defer) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_632: [u8; 32] = *b"i8042.parmtype=probe_defer:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_633: [u8; 47] = *b"i8042.parm=probe_defer:Allow deferred probing.\0";

static mut i8042_reset: u32 = I8042_RESET_ON_S2RAM;

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_set_reset")]
extern "C" fn i8042_set_reset(val: *const u8, kp: *const kernel_param) -> i32 {
    let arg: *mut u32 = unsafe { (*kp).__slate_anon_6.arg as *mut u32 };
    let mut error: i32 = 0;
    let mut reset: bool = false;
    if !::slate_support::opaque_is_null(val) {
        error = unsafe { kstrtobool(val, core::ptr::addr_of_mut!(reset)) };
        if error != 0 {
            return error;
        }
    } else {
        reset = true;
    }
    unsafe {
        *arg = (reset as i32) as u32;
    }
    0
}

static param_ops_reset_param: __SlateConst<kernel_param_ops> = __SlateConst(
    {
        let mut __t0: kernel_param_ops = unsafe { core::mem::zeroed() };
        __t0.flags = KERNEL_PARAM_OPS_FL_NOARG;
        __t0.set = Some(i8042_set_reset);
        __t0
    },
);

fn __check_reset() -> *mut u32 {
    core::ptr::addr_of_mut!(i8042_reset)
}

static __param_str_reset: [u8; 12] = *b"i8042.reset\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_reset: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_reset) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_reset_param.0);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_84>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_84_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_84_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_84_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_84_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_84_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_reset) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_634: [u8; 33] = *b"i8042.parmtype=reset:reset_param\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_635: [u8; 61] = *b"i8042.parm=reset:Reset controller on resume, cleanup or both\0";

static mut i8042_direct: bool = unsafe { core::mem::zeroed() };

fn __check_direct() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_direct)
}

static __param_str_direct: [u8; 13] = *b"i8042.direct\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_direct: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_direct) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_88>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_88_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_88_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_88_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_88_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_88_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_direct) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_636: [u8; 27] = *b"i8042.parmtype=direct:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_637: [u8; 62] = *b"i8042.parm=direct:Put keyboard port into non-translated mode.\0";

static mut i8042_dumbkbd: bool = unsafe { core::mem::zeroed() };

fn __check_dumbkbd() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_dumbkbd)
}

static __param_str_dumbkbd: [u8; 14] = *b"i8042.dumbkbd\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_dumbkbd: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_dumbkbd) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_92>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_92_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_92_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_92_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_92_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_92_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_dumbkbd) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_638: [u8; 28] = *b"i8042.parmtype=dumbkbd:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_639: [u8; 76] = *b"i8042.parm=dumbkbd:Pretend that controller can only read data from keyboard\0";

static mut i8042_noloop: bool = unsafe { core::mem::zeroed() };

fn __check_noloop() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_noloop)
}

static __param_str_noloop: [u8; 13] = *b"i8042.noloop\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_noloop: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_noloop) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_96>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_96_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_96_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_96_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_96_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_96_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_noloop) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_640: [u8; 27] = *b"i8042.parmtype=noloop:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_641: [u8; 82] = *b"i8042.parm=noloop:Disable the AUX Loopback command while probing for the AUX port\0";

static mut i8042_notimeout: bool = unsafe { core::mem::zeroed() };

fn __check_notimeout() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_notimeout)
}

static __param_str_notimeout: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    *b"i8042.notimeout\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_notimeout: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_notimeout.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_100>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_100_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_100_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_100_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_100_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_100_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_notimeout) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_642: [u8; 30] = *b"i8042.parmtype=notimeout:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_643: [u8; 56] = *b"i8042.parm=notimeout:Ignore timeouts signalled by i8042\0";

static mut i8042_kbdreset: bool = unsafe { core::mem::zeroed() };

fn __check_kbdreset() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_kbdreset)
}

static __param_str_kbdreset: [u8; 15] = *b"i8042.kbdreset\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_kbdreset: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_kbdreset) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_104>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_104_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_104_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_104_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_104_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_104_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_kbdreset) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_644: [u8; 29] = *b"i8042.parmtype=kbdreset:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_645: [u8; 55] = *b"i8042.parm=kbdreset:Reset device connected to KBD port\0";

static mut i8042_dritek: bool = unsafe { core::mem::zeroed() };

fn __check_dritek() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_dritek)
}

static __param_str_dritek: [u8; 13] = *b"i8042.dritek\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_dritek: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_dritek) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_109>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_109_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_109_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_109_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_109_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_109_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_dritek) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_646: [u8; 27] = *b"i8042.parmtype=dritek:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_647: [u8; 61] = *b"i8042.parm=dritek:Force enable the Dritek keyboard extension\0";

static mut i8042_nopnp: bool = unsafe { core::mem::zeroed() };

fn __check_nopnp() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_nopnp)
}

static __param_str_nopnp: [u8; 12] = *b"i8042.nopnp\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_nopnp: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_nopnp) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_115>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_115_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_115_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_115_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_115_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_115_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_nopnp) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_648: [u8; 26] = *b"i8042.parmtype=nopnp:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_649: [u8; 62] = *b"i8042.parm=nopnp:Do not use PNP to detect controller settings\0";

static mut i8042_forcenorestore: bool = unsafe { core::mem::zeroed() };

fn __check_forcenorestore() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_forcenorestore)
}

static __param_str_forcenorestore: __SlateAlign16<[u8; 21]> = __SlateAlign16(
    *b"i8042.forcenorestore\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_forcenorestore: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_forcenorestore.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_120>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_120_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_120_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_120_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_120_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_120_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_forcenorestore) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_650: [u8; 35] = *b"i8042.parmtype=forcenorestore:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_651: [u8; 82] = *b"i8042.parm=forcenorestore:Force no restore on s3 resume, copying s2idle behaviour\0";

static mut i8042_debug: bool = unsafe { core::mem::zeroed() };

fn __check_debug() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_debug)
}

static __param_str_debug: [u8; 12] = *b"i8042.debug\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_debug: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_debug) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_126>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_126_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_126_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_126_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_126_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_126_6>() as i32)
            .wrapping_add(0o600i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_debug) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_652: [u8; 26] = *b"i8042.parmtype=debug:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_653: [u8; 54] = *b"i8042.parm=debug:Turn i8042 debugging mode on and off\0";

static mut i8042_unmask_kbd_data: bool = unsafe { core::mem::zeroed() };

fn __check_unmask_kbd_data() -> *mut bool {
    core::ptr::addr_of_mut!(i8042_unmask_kbd_data)
}

static __param_str_unmask_kbd_data: __SlateAlign16<[u8; 22]> = __SlateAlign16(
    *b"i8042.unmask_kbd_data\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_unmask_kbd_data: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_unmask_kbd_data.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_i8042_c_130>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_130_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_130_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_130_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_130_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_i8042_c_130_6>() as i32)
            .wrapping_add(0o600i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(i8042_unmask_kbd_data) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_654: [u8; 36] = *b"i8042.parmtype=unmask_kbd_data:bool\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_655: [u8; 172] = *b"i8042.parm=unmask_kbd_data:Unconditional enable (may reveal sensitive data) of normally sanitize-filtered kbd data traffic debug log [pre-condition: i8042.debug=1 enabled]\0";

static mut i8042_present: bool = unsafe { core::mem::zeroed() };

static mut i8042_bypass_aux_irq_test: bool = unsafe { core::mem::zeroed() };

static mut i8042_kbd_firmware_id: __SlateAlign16<[u8; 128]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut i8042_aux_firmware_id: __SlateAlign16<[u8; 128]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut i8042_kbd_fwnode: *mut fwnode_handle = unsafe { core::mem::zeroed() };

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_buf {
    buffer: *mut u8,
    size: u64,
    len: u64,
}

impl seq_buf {
    const ZERO: Self = Self {
        buffer: core::ptr::null_mut(),
        size: 0u64,
        len: 0u64,
    };
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_i8042_lock_chip: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_i8042_unlock_chip: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_i8042_install_filter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_i8042_remove_filter: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_i8042_command: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section\t\".initcall6.init\", \"a\"\t\t\n__initcall__kmod_i8042__699_1663_i8042_init6:\t\t\t\n.long\t{5} - .\t\n.previous\t\t\t\t\t\n",
    sym i8042_lock_chip,
    sym i8042_unlock_chip,
    sym i8042_install_filter,
    sym i8042_remove_filter,
    sym i8042_command,
    sym i8042_init,
    options(att_syntax),
);

fn seq_buf_clear(s: *mut seq_buf) {
    unsafe {
        (*s).len = 0;
    }
    if (unsafe { (*s).size }) != 0 {
        unsafe {
            *(*s).buffer.wrapping_offset(0 as isize) = b'\0';
        }
    }
}

fn seq_buf_init(s: *mut seq_buf, buf: *mut u8, size: u32) {
    unsafe {
        (*s).buffer = buf;
        (*s).size = size as u64;
    }
    seq_buf_clear(s);
}

static mut i8042_kbd_irq: i32 = unsafe { core::mem::zeroed() };

static mut i8042_aux_irq: i32 = unsafe { core::mem::zeroed() };

static mut i8042_command_reg: i32 = 0x64;

static mut i8042_data_reg: i32 = 0x60;

fn i8042_read_data() -> i32 {
    __inb(unsafe { i8042_data_reg as u16 }) as i32
}

fn i8042_read_status() -> i32 {
    __inb(unsafe { i8042_command_reg as u16 }) as i32
}

fn i8042_write_data(val: i32) {
    __outb(val as u8, unsafe { i8042_data_reg as u16 });
}

fn i8042_write_command(val: i32) {
    __outb(val as u8, unsafe { i8042_command_reg as u16 });
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dmi_strmatch {
    __slate_bits_0: __slate_bits::__SlateBits927U0,
    substr: [u8; 79],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dmi_system_id {
    callback: Option<unsafe extern "C" fn(*const dmi_system_id) -> i32>,
    ident: *const u8,
    matches: [dmi_strmatch; 4],
    driver_data: *mut (),
}

#[unsafe(link_section = ".init.rodata")]
static i8042_dmi_quirk_table: __SlateAlign16<[dmi_system_id; 162]> = __SlateAlign16(
    [
        dmi_system_id {
            matches: {
                let mut __t0: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t0[0] = {
                    let mut __t1: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t1.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t1.substr = *b"ALIENWARE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t1
                };
                __t0[1] = {
                    let mut __t2: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t2.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t2.substr = *b"Sentia\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t2
                };
                __t0
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t3: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t3[0] = {
                    let mut __t4: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t4.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t4.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t4
                };
                __t3[1] = {
                    let mut __t5: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t5.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t5.substr = *b"X750LN\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t5
                };
                __t3
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t6: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t6[0] = {
                    let mut __t7: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t7.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t7.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t7
                };
                __t6[1] = {
                    let mut __t8: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t8.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t8.substr = *b"X450LCP\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t8
                };
                __t6
            },
            driver_data: (1u64 << 2i32 | 1u64 << 7i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t9: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t9[0] = {
                    let mut __t10: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t10.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t10.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t10
                };
                __t9[1] = {
                    let mut __t11: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t11.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t11.substr = *b"Zenbook UX425QA_UM425QA\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t11
                };
                __t9
            },
            driver_data: (1u64 << 5i32 | 1u64 << 7i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t12: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t12[0] = {
                    let mut __t13: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t13.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t13.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t13
                };
                __t12[1] = {
                    let mut __t14: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t14.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t14.substr = *b"ZenBook UX425\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t14
                };
                __t12
            },
            driver_data: (1u64 << 5i32 | 1u64 << 7i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t15: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t15[0] = {
                    let mut __t16: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t16.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t16.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t16
                };
                __t15[1] = {
                    let mut __t17: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t17.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t17.substr = *b"ZenBook UX325\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t17
                };
                __t15
            },
            driver_data: (1u64 << 5i32 | 1u64 << 7i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t18: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t18[0] = {
                    let mut __t19: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t19.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t19.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t19
                };
                __t18[1] = {
                    let mut __t20: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t20.__slate_bits_0.__set_slot(DMI_CHASSIS_TYPE as u8);
                    __t20.substr = *b"10\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t20
                };
                __t18
            },
            driver_data: (1u64 << 7i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t21: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t21[0] = {
                    let mut __t22: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t22.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t22.substr = *b"ASUSTeK COMPUTER INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t22
                };
                __t21[1] = {
                    let mut __t23: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t23.__slate_bits_0.__set_slot(DMI_CHASSIS_TYPE as u8);
                    __t23.substr = *b"31\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t23
                };
                __t21
            },
            driver_data: (1u64 << 7i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t24: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t24[0] = {
                    let mut __t25: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t25.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t25.substr = *b"ASUSTeK Computer INC.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t25
                };
                __t24[1] = {
                    let mut __t26: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t26.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t26.substr = *b"P/I-P65UP5\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t26
                };
                __t24[2] = {
                    let mut __t27: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t27.__slate_bits_0.__set_slot(DMI_BOARD_VERSION as u8);
                    __t27.substr = *b"REV 2.X\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t27
                };
                __t24
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t28: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t28[0] = {
                    let mut __t29: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t29.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t29.substr = *b"ASUSTeK Computer Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t29
                };
                __t28[1] = {
                    let mut __t30: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t30.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t30.substr = *b"G1S\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t30
                };
                __t28[2] = {
                    let mut __t31: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t31.__slate_bits_0.__set_slot(DMI_BOARD_VERSION as u8);
                    __t31.substr = *b"1.0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t31
                };
                __t28
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t32: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t32[0] = {
                    let mut __t33: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t33.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t33.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t33
                };
                __t32[1] = {
                    let mut __t34: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t34.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t34.substr = *b"Aspire 1360\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t34
                };
                __t32
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t35: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t35[0] = {
                    let mut __t36: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t36.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t36.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t36
                };
                __t35[1] = {
                    let mut __t37: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t37.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t37.substr = *b"Aspire 5710\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t37
                };
                __t35
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t38: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t38[0] = {
                    let mut __t39: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t39.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t39.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t39
                };
                __t38[1] = {
                    let mut __t40: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t40.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t40.substr = *b"Aspire 7738\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t40
                };
                __t38
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t41: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t41[0] = {
                    let mut __t42: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t42.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t42.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t42
                };
                __t41[1] = {
                    let mut __t43: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t43.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t43.substr = *b"Aspire 5536\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t43
                };
                __t41[2] = {
                    let mut __t44: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t44.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t44.substr = *b"0100\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t44
                };
                __t41
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t45: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t45[0] = {
                    let mut __t46: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t46.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t46.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t46
                };
                __t45[1] = {
                    let mut __t47: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t47.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t47.substr = *b"Aspire 5738\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t47
                };
                __t45
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t48: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t48[0] = {
                    let mut __t49: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t49.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t49.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t49
                };
                __t48[1] = {
                    let mut __t50: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t50.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t50.substr = *b"AOA150\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t50
                };
                __t48
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t51: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t51[0] = {
                    let mut __t52: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t52.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t52.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t52
                };
                __t51[1] = {
                    let mut __t53: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t53.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t53.substr = *b"AO532h\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t53
                };
                __t51
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t54: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t54[0] = {
                    let mut __t55: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t55.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t55.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t55
                };
                __t54[1] = {
                    let mut __t56: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t56.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t56.substr = *b"Aspire A114-31\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t56
                };
                __t54
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t57: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t57[0] = {
                    let mut __t58: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t58.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t58.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t58
                };
                __t57[1] = {
                    let mut __t59: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t59.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t59.substr = *b"Aspire A314-31\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t59
                };
                __t57
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t60: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t60[0] = {
                    let mut __t61: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t61.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t61.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t61
                };
                __t60[1] = {
                    let mut __t62: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t62.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t62.substr = *b"Aspire A315-31\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t62
                };
                __t60
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t63: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t63[0] = {
                    let mut __t64: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t64.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t64.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t64
                };
                __t63[1] = {
                    let mut __t65: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t65.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t65.substr = *b"Aspire AG15-42P\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t65
                };
                __t63
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t66: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t66[0] = {
                    let mut __t67: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t67.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t67.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t67
                };
                __t66[1] = {
                    let mut __t68: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t68.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t68.substr = *b"Aspire ES1-132\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t68
                };
                __t66
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t69: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t69[0] = {
                    let mut __t70: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t70.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t70.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t70
                };
                __t69[1] = {
                    let mut __t71: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t71.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t71.substr = *b"Aspire ES1-332\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t71
                };
                __t69
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t72: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t72[0] = {
                    let mut __t73: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t73.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t73.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t73
                };
                __t72[1] = {
                    let mut __t74: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t74.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t74.substr = *b"Aspire ES1-432\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t74
                };
                __t72
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t75: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t75[0] = {
                    let mut __t76: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t76.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t76.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t76
                };
                __t75[1] = {
                    let mut __t77: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t77.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t77.substr = *b"TravelMate Spin B118-RN\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t77
                };
                __t75
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t78: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t78[0] = {
                    let mut __t79: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t79.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t79.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t79
                };
                __t78[1] = {
                    let mut __t80: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t80.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t80.substr = *b"Aspire 5100\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t80
                };
                __t78
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t81: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t81[0] = {
                    let mut __t82: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t82.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t82.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t82
                };
                __t81[1] = {
                    let mut __t83: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t83.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t83.substr = *b"Aspire 5610\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t83
                };
                __t81
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t84: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t84[0] = {
                    let mut __t85: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t85.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t85.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t85
                };
                __t84[1] = {
                    let mut __t86: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t86.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t86.substr = *b"Aspire 5630\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t86
                };
                __t84
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t87: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t87[0] = {
                    let mut __t88: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t88.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t88.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t88
                };
                __t87[1] = {
                    let mut __t89: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t89.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t89.substr = *b"Aspire 5650\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t89
                };
                __t87
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t90: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t90[0] = {
                    let mut __t91: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t91.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t91.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t91
                };
                __t90[1] = {
                    let mut __t92: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t92.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t92.substr = *b"Aspire 5680\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t92
                };
                __t90
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t93: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t93[0] = {
                    let mut __t94: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t94.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t94.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t94
                };
                __t93[1] = {
                    let mut __t95: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t95.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t95.substr = *b"Aspire 5720\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t95
                };
                __t93
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t96: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t96[0] = {
                    let mut __t97: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t97.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t97.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t97
                };
                __t96[1] = {
                    let mut __t98: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t98.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t98.substr = *b"Aspire 9110\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t98
                };
                __t96
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t99: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t99[0] = {
                    let mut __t100: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t100.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t100.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t100
                };
                __t99[1] = {
                    let mut __t101: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t101.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t101.substr = *b"TravelMate 660\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t101
                };
                __t99
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t102: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t102[0] = {
                    let mut __t103: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t103.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t103.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t103
                };
                __t102[1] = {
                    let mut __t104: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t104.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t104.substr = *b"TravelMate 2490\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t104
                };
                __t102
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t105: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t105[0] = {
                    let mut __t106: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t106.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t106.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t106
                };
                __t105[1] = {
                    let mut __t107: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t107.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t107.substr = *b"TravelMate 4280\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t107
                };
                __t105
            },
            driver_data: (1u64 << 13i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t108: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t108[0] = {
                    let mut __t109: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t109.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t109.substr = *b"Acer\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t109
                };
                __t108[1] = {
                    let mut __t110: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t110.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t110.substr = *b"TravelMate P459-G2-M\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t110
                };
                __t108
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t111: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t111[0] = {
                    let mut __t112: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t112.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t112.substr = *b"Amoi Electronics CO.,LTD.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t112
                };
                __t111[1] = {
                    let mut __t113: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t113.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t113.substr = *b"M636/A737 platform\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t113
                };
                __t111
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t114: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t114[0] = {
                    let mut __t115: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t115.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t115.substr = *b"ByteSpeed LLC\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t115
                };
                __t114[1] = {
                    let mut __t116: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t116.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t116.substr = *b"ByteSpeed Laptop C15B\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t116
                };
                __t114
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t117: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t117[0] = {
                    let mut __t118: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t118.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t118.substr = *b"COMPAL\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t118
                };
                __t117[1] = {
                    let mut __t119: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t119.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t119.substr = *b"HEL80I\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t119
                };
                __t117
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t120: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t120[0] = {
                    let mut __t121: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t121.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t121.substr = *b"Compaq\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t121
                };
                __t120[1] = {
                    let mut __t122: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t122.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t122.substr = *b"ProLiant\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t122
                };
                __t120[2] = {
                    let mut __t123: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t123.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t123.substr = *b"8500\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t123
                };
                __t120
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t124: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t124[0] = {
                    let mut __t125: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t125.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t125.substr = *b"Compaq\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t125
                };
                __t124[1] = {
                    let mut __t126: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t126.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t126.substr = *b"ProLiant\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t126
                };
                __t124[2] = {
                    let mut __t127: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t127.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t127.substr = *b"DL760\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t127
                };
                __t124
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t128: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t128[0] = {
                    let mut __t129: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t129.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t129.substr = *b"DIXONSXP\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t129
                };
                __t128[1] = {
                    let mut __t130: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t130.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t130.substr = *b"Advent 4211\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t130
                };
                __t128
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t131: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t131[0] = {
                    let mut __t132: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t132.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t132.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t132
                };
                __t131[1] = {
                    let mut __t133: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t133.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t133.substr = *b"Embedded Box PC 3000\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t133
                };
                __t131
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t134: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t134[0] = {
                    let mut __t135: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t135.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t135.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t135
                };
                __t134[1] = {
                    let mut __t136: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t136.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t136.substr = *b"XPS M1530\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t136
                };
                __t134
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t137: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t137[0] = {
                    let mut __t138: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t138.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t138.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t138
                };
                __t137[1] = {
                    let mut __t139: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t139.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t139.substr = *b"Vostro1510\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t139
                };
                __t137
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t140: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t140[0] = {
                    let mut __t141: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t141.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t141.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t141
                };
                __t140[1] = {
                    let mut __t142: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t142.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t142.substr = *b"Vostro V13\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t142
                };
                __t140
            },
            driver_data: (1u64 << 2i32 | 1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t143: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t143[0] = {
                    let mut __t144: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t144.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t144.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t144
                };
                __t143[1] = {
                    let mut __t145: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t145.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t145.substr = *b"Vostro 1320\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t145
                };
                __t143
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t146: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t146[0] = {
                    let mut __t147: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t147.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t147.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t147
                };
                __t146[1] = {
                    let mut __t148: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t148.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t148.substr = *b"Vostro 1520\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t148
                };
                __t146
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t149: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t149[0] = {
                    let mut __t150: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t150.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t150.substr = *b"Dell Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t150
                };
                __t149[1] = {
                    let mut __t151: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t151.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t151.substr = *b"Vostro 1720\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t151
                };
                __t149
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t152: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t152[0] = {
                    let mut __t153: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t153.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t153.substr = *b"Entroware\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t153
                };
                __t152[1] = {
                    let mut __t154: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t154.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t154.substr = *b"Proteus\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t154
                };
                __t152[2] = {
                    let mut __t155: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t155.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t155.substr = *b"EL07R4\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t155
                };
                __t152
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t156: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t156[0] = {
                    let mut __t157: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t157.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t157.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t157
                };
                __t156[1] = {
                    let mut __t158: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t158.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t158.substr = *b"P7010\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t158
                };
                __t156
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t159: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t159[0] = {
                    let mut __t160: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t160.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t160.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t160
                };
                __t159[1] = {
                    let mut __t161: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t161.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t161.substr = *b"LifeBook P Series\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t161
                };
                __t159
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t162: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t162[0] = {
                    let mut __t163: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t163.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t163.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t163
                };
                __t162[1] = {
                    let mut __t164: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t164.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t164.substr = *b"LifeBook S Series\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t164
                };
                __t162
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t165: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t165[0] = {
                    let mut __t166: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t166.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t166.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t166
                };
                __t165[1] = {
                    let mut __t167: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t167.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t167.substr = *b"LifeBook S6230\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t167
                };
                __t165
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t168: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t168[0] = {
                    let mut __t169: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t169.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t169.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t169
                };
                __t168[1] = {
                    let mut __t170: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t170.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t170.substr = *b"LIFEBOOK T725\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t170
                };
                __t168
            },
            driver_data: (1u64 << 2i32 | 1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t171: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t171[0] = {
                    let mut __t172: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t172.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t172.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t172
                };
                __t171[1] = {
                    let mut __t173: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t173.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t173.substr = *b"LIFEBOOK U745\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t173
                };
                __t171
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t174: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t174[0] = {
                    let mut __t175: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t175.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t175.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t175
                };
                __t174[1] = {
                    let mut __t176: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t176.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t176.substr = *b"FMVLT70H\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t176
                };
                __t174
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t177: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t177[0] = {
                    let mut __t178: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t178.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t178.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t178
                };
                __t177[1] = {
                    let mut __t179: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t179.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t179.substr = *b"LIFEBOOK A544\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t179
                };
                __t177
            },
            driver_data: (1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t180: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t180[0] = {
                    let mut __t181: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t181.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t181.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t181
                };
                __t180[1] = {
                    let mut __t182: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t182.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t182.substr = *b"LIFEBOOK AH544\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t182
                };
                __t180
            },
            driver_data: (1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t183: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t183[0] = {
                    let mut __t184: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t184.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t184.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t184
                };
                __t183[1] = {
                    let mut __t185: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t185.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t185.substr = *b"LIFEBOOK U574\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t185
                };
                __t183
            },
            driver_data: (1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t186: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t186[0] = {
                    let mut __t187: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t187.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t187.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t187
                };
                __t186[1] = {
                    let mut __t188: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t188.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t188.substr = *b"LIFEBOOK UH544\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t188
                };
                __t186
            },
            driver_data: (1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t189: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t189[0] = {
                    let mut __t190: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t190.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t190.substr = *b"FUJITSU SIEMENS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t190
                };
                __t189[1] = {
                    let mut __t191: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t191.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t191.substr = *b"0000000000\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t191
                };
                __t189
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t192: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t192[0] = {
                    let mut __t193: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t193.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t193.substr = *b"FUJITSU SIEMENS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t193
                };
                __t192[1] = {
                    let mut __t194: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t194.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t194.substr = *b"LIFEBOOK T3010\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t194
                };
                __t192
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t195: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t195[0] = {
                    let mut __t196: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t196.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t196.substr = *b"FUJITSU SIEMENS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t196
                };
                __t195[1] = {
                    let mut __t197: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t197.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t197.substr = *b"LIFEBOOK E4010\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t197
                };
                __t195
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t198: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t198[0] = {
                    let mut __t199: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t199.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t199.substr = *b"FUJITSU SIEMENS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t199
                };
                __t198[1] = {
                    let mut __t200: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t200.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t200.substr = *b"AMILO Pro V2010\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t200
                };
                __t198
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t201: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t201[0] = {
                    let mut __t202: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t202.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t202.substr = *b"FUJITSU SIEMENS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t202
                };
                __t201[1] = {
                    let mut __t203: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t203.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t203.substr = *b"AMILO PRO V2030\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t203
                };
                __t201
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t204: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t204[0] = {
                    let mut __t205: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t205.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t205.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t205
                };
                __t204[1] = {
                    let mut __t206: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t206.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t206.substr = *b"FMVA0501PZ\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t206
                };
                __t204
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t207: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t207[0] = {
                    let mut __t208: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t208.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t208.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t208
                };
                __t207[1] = {
                    let mut __t209: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t209.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t209.substr = *b"LIFEBOOK E756\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t209
                };
                __t207
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t210: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t210[0] = {
                    let mut __t211: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t211.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t211.substr = *b"FUJITSU CLIENT COMPUTING LIMITED\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t211
                };
                __t210[1] = {
                    let mut __t212: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t212.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t212.substr = *b"LIFEBOOK E5411\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t212
                };
                __t210
            },
            driver_data: (1u64 << 1i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t213: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t213[0] = {
                    let mut __t214: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t214.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t214.substr = *b"FUJITSU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t214
                };
                __t213[1] = {
                    let mut __t215: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t215.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t215.substr = *b"LIFEBOOK U728\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t215
                };
                __t213
            },
            driver_data: (1u64 << 1i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t216: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t216[0] = {
                    let mut __t217: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t217.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t217.substr = *b"FUJITSU CLIENT COMPUTING LIMITED\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t217
                };
                __t216[1] = {
                    let mut __t218: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t218.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t218.substr = *b"LIFEBOOK U7410\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t218
                };
                __t216
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t219: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t219[0] = {
                    let mut __t220: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t220.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t220.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t220
                };
                __t219[1] = {
                    let mut __t221: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t221.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t221.substr = *b"M912\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t221
                };
                __t219[2] = {
                    let mut __t222: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t222.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t222.substr = *b"01\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t222
                };
                __t219
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t223: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t223[0] = {
                    let mut __t224: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t224.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t224.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t224
                };
                __t223[1] = {
                    let mut __t225: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t225.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t225.substr = *b"Spring Peak\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t225
                };
                __t223
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t226: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t226[0] = {
                    let mut __t227: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t227.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t227.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t227
                };
                __t226[1] = {
                    let mut __t228: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t228.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t228.substr = *b"T1005\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t228
                };
                __t226
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t229: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t229[0] = {
                    let mut __t230: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t230.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t230.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t230
                };
                __t229[1] = {
                    let mut __t231: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t231.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t231.substr = *b"T1005M/P\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t231
                };
                __t229
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t232: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t232[0] = {
                    let mut __t233: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t233.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t233.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t233
                };
                __t232[1] = {
                    let mut __t234: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t234.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t234.substr = *b"P35V2\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t234
                };
                __t232
            },
            driver_data: (1u64 << 12i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t235: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t235[0] = {
                    let mut __t236: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t236.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t236.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t236
                };
                __t235[1] = {
                    let mut __t237: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t237.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t237.substr = *b"X3\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t237
                };
                __t235
            },
            driver_data: (1u64 << 12i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t238: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t238[0] = {
                    let mut __t239: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t239.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t239.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t239
                };
                __t238[1] = {
                    let mut __t240: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t240.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t240.substr = *b"P34\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t240
                };
                __t238
            },
            driver_data: (1u64 << 12i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t241: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t241[0] = {
                    let mut __t242: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t242.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t242.substr = *b"GIGABYTE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t242
                };
                __t241[1] = {
                    let mut __t243: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t243.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t243.substr = *b"P57\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t243
                };
                __t241
            },
            driver_data: (1u64 << 12i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t244: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t244[0] = {
                    let mut __t245: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t245.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t245.substr = *b"Gericom\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t245
                };
                __t244[1] = {
                    let mut __t246: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t246.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t246.substr = *b"N34AS6\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t246
                };
                __t244
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t247: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t247[0] = {
                    let mut __t248: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t248.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t248.substr = *b"Gigabyte Technology Co.,Ltd.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t248
                };
                __t247[1] = {
                    let mut __t249: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t249.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t249.substr = *b"M1022E\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t249
                };
                __t247[2] = {
                    let mut __t250: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t250.__slate_bits_0.__set_slot(DMI_BOARD_VERSION as u8);
                    __t250.substr = *b"1.02\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t250
                };
                __t247
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t251: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t251[0] = {
                    let mut __t252: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t252.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t252.substr = *b"Hewlett-Packard\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t252
                };
                __t251[1] = {
                    let mut __t253: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t253.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t253.substr = *b"HP Pavilion dv9700\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t253
                };
                __t251[2] = {
                    let mut __t254: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t254.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t254.substr = *b"Rev 1\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t254
                };
                __t251
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t255: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t255[0] = {
                    let mut __t256: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t256.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t256.substr = *b"Hewlett-Packard\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t256
                };
                __t255[1] = {
                    let mut __t257: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t257.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t257.substr = *b"Pavilion dv4000 (EA032EA#ABF)\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t257
                };
                __t255
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t258: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t258[0] = {
                    let mut __t259: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t259.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t259.substr = *b"Hewlett-Packard\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t259
                };
                __t258[1] = {
                    let mut __t260: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t260.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t260.substr = *b"HP Pavilion Notebook PC\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t260
                };
                __t258[2] = {
                    let mut __t261: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t261.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t261.substr = *b"HP Pavilion Notebook ZT1000\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t261
                };
                __t258
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t262: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t262[0] = {
                    let mut __t263: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t263.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t263.substr = *b"Hewlett-Packard\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t263
                };
                __t262[1] = {
                    let mut __t264: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t264.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t264.substr = *b"Pavilion dv4000 (EH476UA#ABL)\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t264
                };
                __t262
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t265: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t265[0] = {
                    let mut __t266: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t266.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t266.substr = *b"Hewlett-Packard\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t266
                };
                __t265[1] = {
                    let mut __t267: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t267.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t267.substr = *b"HP Pavilion dv4 Notebook PC\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t267
                };
                __t265
            },
            driver_data: (1u64 << 2i32 | 1u64 << 11i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t268: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t268[0] = {
                    let mut __t269: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t269.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t269.substr = *b"IBM\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t269
                };
                __t268[1] = {
                    let mut __t270: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t270.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t270.substr = *b"2656\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t270
                };
                __t268
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t271: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t271[0] = {
                    let mut __t272: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t272.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t272.substr = *b"Intel\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t272
                };
                __t271[1] = {
                    let mut __t273: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t273.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t273.substr = *b"IC4I\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t273
                };
                __t271
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t274: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t274[0] = {
                    let mut __t275: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t275.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t275.substr = *b"Intel Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t275
                };
                __t274[1] = {
                    let mut __t276: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t276.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t276.substr = *b"D845PESV\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t276
                };
                __t274
            },
            driver_data: (1u64 << 14i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t277: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t277[0] = {
                    let mut __t278: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t278.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t278.substr = *b"Intel Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t278
                };
                __t277[1] = {
                    let mut __t279: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t279.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t279.substr = *b"D54250WYK\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t279
                };
                __t277
            },
            driver_data: (1u64 << 14i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t280: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t280[0] = {
                    let mut __t281: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t281.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t281.substr = *b"LENOVO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t281
                };
                __t280[1] = {
                    let mut __t282: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t282.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t282.substr = *b"076804U\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t282
                };
                __t280
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t283: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t283[0] = {
                    let mut __t284: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t284.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t284.substr = *b"LENOVO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t284
                };
                __t283[1] = {
                    let mut __t285: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t285.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t285.substr = *b"80UN\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t285
                };
                __t283
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t286: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t286[0] = {
                    let mut __t287: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t287.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t287.substr = *b"LENOVO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t287
                };
                __t286[1] = {
                    let mut __t288: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t288.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t288.substr = *b"Lenovo LaVie Z\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t288
                };
                __t286
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t289: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t289[0] = {
                    let mut __t290: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t290.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t290.substr = *b"LENOVO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t290
                };
                __t289[1] = {
                    let mut __t291: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t291.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t291.substr = *b"20046\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t291
                };
                __t289
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t292: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t292[0] = {
                    let mut __t293: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t293.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t293.substr = *b"LENOVO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t293
                };
                __t292[1] = {
                    let mut __t294: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t294.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t294.substr = *b"ThinkPad L460\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t294
                };
                __t292
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t295: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t295[0] = {
                    let mut __t296: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t296.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t296.substr = *b"LENOVO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t296
                };
                __t295[1] = {
                    let mut __t297: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t297.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t297.substr = *b"33474HU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t297
                };
                __t295
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t298: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t298[0] = {
                    let mut __t299: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t299.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t299.substr = *b"LG Electronics Inc.\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t299
                };
                __t298[1] = {
                    let mut __t300: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t300.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t300.substr = *b"X110\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t300
                };
                __t298
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t301: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t301[0] = {
                    let mut __t302: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t302.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t302.substr = *b"MEDION\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t302
                };
                __t301[1] = {
                    let mut __t303: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t303.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t303.substr = *b"E1210\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t303
                };
                __t301
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t304: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t304[0] = {
                    let mut __t305: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t305.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t305.substr = *b"MEDION\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t305
                };
                __t304[1] = {
                    let mut __t306: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t306.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t306.substr = *b"E122X\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t306
                };
                __t304
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t307: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t307[0] = {
                    let mut __t308: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t308.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t308.substr = *b"MICRO-STAR INTERNATIONAL CO., LTD\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t308
                };
                __t307[1] = {
                    let mut __t309: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t309.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t309.substr = *b"U-100\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t309
                };
                __t307
            },
            driver_data: (1u64 << 6i32 | 1u64 << 14i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t310: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t310[0] = {
                    let mut __t311: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t311.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t311.substr = *b"Matsushita\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t311
                };
                __t310[1] = {
                    let mut __t312: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t312.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t312.substr = *b"CF-29\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t312
                };
                __t310
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t313: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t313[0] = {
                    let mut __t314: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t314.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t314.substr = *b"Medion\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t314
                };
                __t313[1] = {
                    let mut __t315: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t315.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t315.substr = *b"Akoya E7225\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t315
                };
                __t313[2] = {
                    let mut __t316: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t316.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t316.substr = *b"1.0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t316
                };
                __t313
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t317: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t317[0] = {
                    let mut __t318: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t318.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t318.substr = *b"Microsoft Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t318
                };
                __t317[1] = {
                    let mut __t319: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t319.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t319.substr = *b"Virtual Machine\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t319
                };
                __t317[2] = {
                    let mut __t320: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t320.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t320.substr = *b"VS2005R2\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t320
                };
                __t317
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t321: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t321[0] = {
                    let mut __t322: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t322.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t322.substr = *b"Notebook\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t322
                };
                __t321[1] = {
                    let mut __t323: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t323.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t323.substr = *b"MAM 2070\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t323
                };
                __t321[2] = {
                    let mut __t324: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t324.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t324.substr = *b"5a\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t324
                };
                __t321
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t325: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t325[0] = {
                    let mut __t326: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t326.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t326.substr = *b"Notebook\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t326
                };
                __t325[1] = {
                    let mut __t327: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t327.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t327.substr = *b"N24_25BU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t327
                };
                __t325
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t328: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t328[0] = {
                    let mut __t329: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t329.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t329.substr = *b"OQO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t329
                };
                __t328[1] = {
                    let mut __t330: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t330.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t330.substr = *b"ZEPTO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t330
                };
                __t328[2] = {
                    let mut __t331: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t331.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t331.substr = *b"00\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t331
                };
                __t328
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t332: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t332[0] = {
                    let mut __t333: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t333.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t333.substr = *b"PEGATRON CORPORATION\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t333
                };
                __t332[1] = {
                    let mut __t334: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t334.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t334.substr = *b"C15B\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t334
                };
                __t332
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t335: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t335[0] = {
                    let mut __t336: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t336.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t336.substr = *b"PK\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t336
                };
                __t335[1] = {
                    let mut __t337: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t337.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t337.substr = *b"Grumpy_PK\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t337
                };
                __t335
            },
            driver_data: (1u64 << 14i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t338: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t338[0] = {
                    let mut __t339: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t339.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t339.substr = *b"ULI\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t339
                };
                __t338[1] = {
                    let mut __t340: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t340.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t340.substr = *b"EV4873\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t340
                };
                __t338[2] = {
                    let mut __t341: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t341.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t341.substr = *b"5a\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t341
                };
                __t338
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t342: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t342[0] = {
                    let mut __t343: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t343.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t343.substr = *b"RIOWORKS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t343
                };
                __t342[1] = {
                    let mut __t344: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t344.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t344.substr = *b"HDAMB\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t344
                };
                __t342[2] = {
                    let mut __t345: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t345.__slate_bits_0.__set_slot(DMI_BOARD_VERSION as u8);
                    __t345.substr = *b"Rev E\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t345
                };
                __t342
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t346: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t346[0] = {
                    let mut __t347: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t347.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t347.substr = *b"SHARP\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t347
                };
                __t346[1] = {
                    let mut __t348: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t348.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t348.substr = *b"PC-MM20 Series\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t348
                };
                __t346
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t349: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t349[0] = {
                    let mut __t350: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t350.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t350.substr = *b"Sony Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t350
                };
                __t349[1] = {
                    let mut __t351: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t351.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t351.substr = *b"VGN-FZ240E\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t351
                };
                __t349
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t352: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t352[0] = {
                    let mut __t353: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t353.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t353.substr = *b"Sony Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t353
                };
                __t352[1] = {
                    let mut __t354: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t354.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t354.substr = *b"VAIO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t354
                };
                __t352
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t355: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t355[0] = {
                    let mut __t356: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t356.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t356.substr = *b"Sony Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t356
                };
                __t355[1] = {
                    let mut __t357: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t357.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t357.substr = *b"VGN-FS115B\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t357
                };
                __t355
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t358: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t358[0] = {
                    let mut __t359: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t359.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t359.substr = *b"Sony Corporation\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t359
                };
                __t358[1] = {
                    let mut __t360: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t360.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t360.substr = *b"VGN-CS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t360
                };
                __t358
            },
            driver_data: (1u64 << 3i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t361: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t361[0] = {
                    let mut __t362: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t362.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t362.substr = *b"TOSHIBA\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t362
                };
                __t361[1] = {
                    let mut __t363: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t363.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t363.substr = *b"Satellite P10\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t363
                };
                __t361
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t364: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t364[0] = {
                    let mut __t365: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t365.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t365.substr = *b"TOSHIBA\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t365
                };
                __t364[1] = {
                    let mut __t366: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t366.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t366.substr = *b"EQUIUM A110\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t366
                };
                __t364
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t367: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t367[0] = {
                    let mut __t368: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t368.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t368.substr = *b"TOSHIBA\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t368
                };
                __t367[1] = {
                    let mut __t369: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t369.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t369.substr = *b"SATELLITE C850D\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t369
                };
                __t367
            },
            driver_data: (1u64 << 2i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t370: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t370[0] = {
                    let mut __t371: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t371.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t371.substr = *b"TUXEDO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t371
                };
                __t370[1] = {
                    let mut __t372: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t372.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t372.substr = *b"AURA1501\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t372
                };
                __t370
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t373: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t373[0] = {
                    let mut __t374: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t374.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t374.substr = *b"TUXEDO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t374
                };
                __t373[1] = {
                    let mut __t375: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t375.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t375.substr = *b"EDUBOOK1502\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t375
                };
                __t373
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t376: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t376[0] = {
                    let mut __t377: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t377.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t377.substr = *b"VIOOO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t377
                };
                __t376[1] = {
                    let mut __t378: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t378.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t378.substr = *b"N10\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t378
                };
                __t376
            },
            driver_data: (1u64 << 6i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t379: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t379[0] = {
                    let mut __t380: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t380.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t380.substr = *b"XMG\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t380
                };
                __t379[1] = {
                    let mut __t381: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t381.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t381.substr = *b"C504\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t381
                };
                __t379
            },
            driver_data: (1u64 << 12i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t382: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t382[0] = {
                    let mut __t383: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t383.__slate_bits_0.__set_slot(DMI_SYS_VENDOR as u8);
                    __t383.substr = *b"blue\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t383
                };
                __t382[1] = {
                    let mut __t384: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t384.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t384.substr = *b"FB5601\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t384
                };
                __t382[2] = {
                    let mut __t385: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t385.__slate_bits_0.__set_slot(DMI_PRODUCT_VERSION as u8);
                    __t385.substr = *b"M606\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t385
                };
                __t382
            },
            driver_data: (1u64 << 10i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t386: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t386[0] = {
                    let mut __t387: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t387.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t387.substr = *b"GM6XGxX\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t387
                };
                __t386
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t388: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t388[0] = {
                    let mut __t389: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t389.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t389.substr = *b"GMxXGxx\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t389
                };
                __t388
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t390: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t390[0] = {
                    let mut __t391: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t391.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t391.substr = *b"GMxXGxX\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t391
                };
                __t390
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t392: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t392[0] = {
                    let mut __t393: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t393.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t393.substr = *b"GMxHGxx\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t393
                };
                __t392
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t394: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t394[0] = {
                    let mut __t395: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t395.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t395.substr = *b"XxHP4NAx\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t395
                };
                __t394
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t396: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t396[0] = {
                    let mut __t397: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t397.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t397.substr = *b"XxKK4NAx_XxSP4NAx\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t397
                };
                __t396
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t398: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t398[0] = {
                    let mut __t399: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t399.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t399.substr = *b"X5KK45xS_X5SP45xS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t399
                };
                __t398
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t400: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t400[0] = {
                    let mut __t401: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t401.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t401.substr = *b"X6KK45xU_X6SP45xU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t401
                };
                __t400
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t402: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t402[0] = {
                    let mut __t403: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t403.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t403.substr = *b"WUJIE Series-X5SP4NAG\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t403
                };
                __t402
            },
            driver_data: (1u64 << 2i32 | 1u64 << 6i32 | 1u64 << 10i32 | 1u64 << 14i32)
                as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t404: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t404[0] = {
                    let mut __t405: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t405.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t405.substr = *b"LAPQC71A\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t405
                };
                __t404
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t406: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t406[0] = {
                    let mut __t407: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t407.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t407.substr = *b"LAPQC71B\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t407
                };
                __t406
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t408: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t408[0] = {
                    let mut __t409: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t409.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t409.substr = *b"N140CU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t409
                };
                __t408
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t410: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t410[0] = {
                    let mut __t411: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t411.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t411.substr = *b"N141CU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t411
                };
                __t410
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t412: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t412[0] = {
                    let mut __t413: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t413.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t413.substr = *b"N150CU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t413
                };
                __t412
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t414: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t414[0] = {
                    let mut __t415: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t415.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t415.substr = *b"NH5xAx\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t415
                };
                __t414
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t416: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t416[0] = {
                    let mut __t417: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t417.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t417.substr = *b"NHxxRZQ\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t417
                };
                __t416
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t418: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t418[0] = {
                    let mut __t419: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t419.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t419.substr = *b"NL5xRU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t419
                };
                __t418
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t420: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t420[0] = {
                    let mut __t421: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t421.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t421.substr = *b"NS50MU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t421
                };
                __t420
            },
            driver_data: (1u64 << 1i32 | 1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t422: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t422[0] = {
                    let mut __t423: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t423.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t423.substr = *b"NS50_70MU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t423
                };
                __t422
            },
            driver_data: (1u64 << 1i32 | 1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t424: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t424[0] = {
                    let mut __t425: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t425.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t425.substr = *b"NS5x_7xPU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t425
                };
                __t424
            },
            driver_data: (1u64 << 1i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t426: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t426[0] = {
                    let mut __t427: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t427.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t427.substr = *b"NJ50_70CU\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t427
                };
                __t426
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t428: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t428[0] = {
                    let mut __t429: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t429.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t429.substr = *b"P640RE\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t429
                };
                __t428
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t430: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t430[0] = {
                    let mut __t431: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t431.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t431.substr = *b"P65xH\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t431
                };
                __t430
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t432: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t432[0] = {
                    let mut __t433: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t433.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t433.substr = *b"P65xRP\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t433
                };
                __t432
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t434: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t434[0] = {
                    let mut __t435: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t435.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t435.substr = *b"P65_P67H\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t435
                };
                __t434
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t436: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t436[0] = {
                    let mut __t437: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t437.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t437.substr = *b"P65_67RP\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t437
                };
                __t436
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t438: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t438[0] = {
                    let mut __t439: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t439.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t439.substr = *b"P65_67RS\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t439
                };
                __t438
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t440: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t440[0] = {
                    let mut __t441: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t441.__slate_bits_0.__set_slot(DMI_PRODUCT_NAME as u8);
                    __t441.substr = *b"P67xRP\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t441
                };
                __t440
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t442: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t442[0] = {
                    let mut __t443: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t443.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t443.substr = *b"PB50_70DFx,DDx\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t443
                };
                __t442
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t444: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t444[0] = {
                    let mut __t445: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t445.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t445.substr = *b"PB51RF\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t445
                };
                __t444
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t446: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t446[0] = {
                    let mut __t447: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t447.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t447.substr = *b"PB71RD\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t447
                };
                __t446
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t448: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t448[0] = {
                    let mut __t449: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t449.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t449.substr = *b"PC70DR\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t449
                };
                __t448
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t450: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t450[0] = {
                    let mut __t451: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t451.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t451.substr = *b"PCX0DX\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t451
                };
                __t450
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t452: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t452[0] = {
                    let mut __t453: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t453.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t453.substr = *b"PCX0DX_GN20\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t453
                };
                __t452
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t454: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t454[0] = {
                    let mut __t455: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t455.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t455.substr = *b"PD5x_7xPNP_PNR_PNN_PNT\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t455
                };
                __t454
            },
            driver_data: (1u64 << 1i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t456: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t456[0] = {
                    let mut __t457: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t457.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t457.substr = *b"X170SM\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t457
                };
                __t456
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t458: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t458[0] = {
                    let mut __t459: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t459.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t459.substr = *b"X170KM-G\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t459
                };
                __t458
            },
            driver_data: (1u64 << 15i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t460: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t460[0] = {
                    let mut __t461: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t461.__slate_bits_0.__set_slot(DMI_BOARD_VENDOR as u8);
                    __t461.__slate_bits_0.__set_exact_match(1u8);
                    __t461.substr = *b"AYANEO\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t461
                };
                __t460[1] = {
                    let mut __t462: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t462.__slate_bits_0.__set_slot(DMI_BOARD_NAME as u8);
                    __t462.substr = *b"KUN\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t462
                };
                __t460
            },
            driver_data: (1u64 << 8i32) as *mut (),
            ..unsafe { core::mem::zeroed() }
        },
        {
            let mut __t463: dmi_system_id = unsafe { core::mem::zeroed() };
            __t463
        },
    ],
);

#[unsafe(link_section = ".init.rodata")]
static i8042_dmi_laptop_table: __SlateAlign16<[dmi_system_id; 5]> = __SlateAlign16(
    [
        dmi_system_id {
            matches: {
                let mut __t0: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t0[0] = {
                    let mut __t1: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t1.__slate_bits_0.__set_slot(DMI_CHASSIS_TYPE as u8);
                    __t1.substr = *b"8\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t1
                };
                __t0
            },
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t2: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t2[0] = {
                    let mut __t3: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t3.__slate_bits_0.__set_slot(DMI_CHASSIS_TYPE as u8);
                    __t3.substr = *b"9\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t3
                };
                __t2
            },
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t4: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t4[0] = {
                    let mut __t5: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t5.__slate_bits_0.__set_slot(DMI_CHASSIS_TYPE as u8);
                    __t5.substr = *b"10\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t5
                };
                __t4
            },
            ..unsafe { core::mem::zeroed() }
        },
        dmi_system_id {
            matches: {
                let mut __t6: [dmi_strmatch; 4] = unsafe { core::mem::zeroed() };
                __t6[0] = {
                    let mut __t7: dmi_strmatch = unsafe { core::mem::zeroed() };
                    __t7.__slate_bits_0.__set_slot(DMI_CHASSIS_TYPE as u8);
                    __t7.substr = *b"14\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
                    __t7
                };
                __t6
            },
            ..unsafe { core::mem::zeroed() }
        },
        {
            let mut __t8: dmi_system_id = unsafe { core::mem::zeroed() };
            __t8
        },
    ],
);

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_device_id {
    id: [u8; 8],
    driver_data: u64,
}

impl pnp_device_id {
    const ZERO: Self = Self {
        id: [0u8; 8],
        driver_data: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_card_device_id {
    id: [u8; 8],
    driver_data: u64,
    devs: [__SlateRecord_pnp_h_21; 8],
}

fn pnp_resource_valid(res: *mut resource) -> i32 {
    if !::slate_support::opaque_is_null(res) {
        return 1;
    }
    0
}

fn pnp_resource_len(res: *mut resource) -> u64 {
    if (unsafe { (*res).start }) == 0 && (unsafe { (*res).end }) == 0 {
        return 0;
    }
    resource_size(res as *const resource)
}

fn pnp_port_start(dev: *mut pnp_dev, bar: u32) -> u64 {
    let res: *mut resource = unsafe { pnp_get_resource(dev, IORESOURCE_IO as u64, bar) };
    if pnp_resource_valid(res) != 0 {
        return unsafe { (*res).start };
    }
    0
}

fn pnp_port_valid(dev: *mut pnp_dev, bar: u32) -> i32 {
    pnp_resource_valid(unsafe { pnp_get_resource(dev, IORESOURCE_IO as u64, bar) })
}

fn pnp_port_len(dev: *mut pnp_dev, bar: u32) -> u64 {
    let res: *mut resource = unsafe { pnp_get_resource(dev, IORESOURCE_IO as u64, bar) };
    if pnp_resource_valid(res) != 0 {
        return pnp_resource_len(res);
    }
    0
}

fn pnp_irq(dev: *mut pnp_dev, bar: u32) -> u64 {
    let res: *mut resource = unsafe {
        pnp_get_resource(dev, IORESOURCE_IRQ as u64, bar)
    };
    if pnp_resource_valid(res) != 0 {
        return unsafe { (*res).start };
    }
    18446744073709551615
}

fn pnp_irq_valid(dev: *mut pnp_dev, bar: u32) -> i32 {
    pnp_resource_valid(unsafe { pnp_get_resource(dev, IORESOURCE_IRQ as u64, bar) })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_card {
    dev: device,
    number: u8,
    global_list: list_head,
    protocol_list: list_head,
    devices: list_head,
    protocol: *mut pnp_protocol,
    id: *mut pnp_id,
    name: [u8; 50],
    pnpver: u8,
    productver: u8,
    serial: u32,
    checksum: u8,
    procdir: *mut proc_dir_entry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_card_link {
    card: *mut pnp_card,
    driver: *mut pnp_card_driver,
    driver_data: *mut (),
    pm_state: pm_message,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_dev {
    dev: device,
    dma_mask: u64,
    number: u32,
    status: i32,
    global_list: list_head,
    protocol_list: list_head,
    card_list: list_head,
    rdev_list: list_head,
    protocol: *mut pnp_protocol,
    card: *mut pnp_card,
    driver: *mut pnp_driver,
    card_link: *mut pnp_card_link,
    id: *mut pnp_id,
    active: i32,
    capabilities: i32,
    num_dependent_sets: u32,
    resources: list_head,
    options: list_head,
    name: [u8; 50],
    flags: i32,
    procent: *mut proc_dir_entry,
    data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_id {
    id: [u8; 8],
    next: *mut pnp_id,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_driver {
    name: *const u8,
    id_table: *const pnp_device_id,
    flags: u32,
    probe: Option<unsafe extern "C" fn(*mut pnp_dev, *const pnp_device_id) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut pnp_dev)>,
    shutdown: Option<unsafe extern "C" fn(*mut pnp_dev)>,
    suspend: Option<unsafe extern "C" fn(*mut pnp_dev, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut pnp_dev) -> i32>,
    driver: device_driver,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_card_driver {
    global_list: list_head,
    name: *mut u8,
    id_table: *const pnp_card_device_id,
    flags: u32,
    probe: Option<unsafe extern "C" fn(*mut pnp_card_link, *const pnp_card_device_id) -> i32>,
    remove: Option<unsafe extern "C" fn(*mut pnp_card_link)>,
    suspend: Option<unsafe extern "C" fn(*mut pnp_card_link, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut pnp_card_link) -> i32>,
    link: pnp_driver,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pnp_protocol {
    protocol_list: list_head,
    name: *mut u8,
    get: Option<unsafe extern "C" fn(*mut pnp_dev) -> i32>,
    set: Option<unsafe extern "C" fn(*mut pnp_dev) -> i32>,
    disable: Option<unsafe extern "C" fn(*mut pnp_dev) -> i32>,
    can_wakeup: Option<unsafe extern "C" fn(*mut pnp_dev) -> bool>,
    suspend: Option<unsafe extern "C" fn(*mut pnp_dev, pm_message) -> i32>,
    resume: Option<unsafe extern "C" fn(*mut pnp_dev) -> i32>,
    number: u8,
    dev: device,
    cards: list_head,
    devices: list_head,
}

static mut i8042_pnp_kbd_registered: bool = unsafe { core::mem::zeroed() };

static mut i8042_pnp_kbd_devices: u32 = unsafe { core::mem::zeroed() };

static mut i8042_pnp_aux_registered: bool = unsafe { core::mem::zeroed() };

static mut i8042_pnp_aux_devices: u32 = unsafe { core::mem::zeroed() };

static mut i8042_pnp_command_reg: i32 = unsafe { core::mem::zeroed() };

static mut i8042_pnp_data_reg: i32 = unsafe { core::mem::zeroed() };

static mut i8042_pnp_kbd_irq: i32 = unsafe { core::mem::zeroed() };

static mut i8042_pnp_aux_irq: i32 = unsafe { core::mem::zeroed() };

static mut i8042_pnp_kbd_name: __SlateAlign16<[u8; 32]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut i8042_pnp_aux_name: __SlateAlign16<[u8; 32]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

fn i8042_pnp_id_to_string(mut id: *mut pnp_id, dst: *mut u8, dst_size: i32) {
    let mut sb: seq_buf = seq_buf::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sb) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    seq_buf_init(core::ptr::addr_of_mut!(sb), dst, dst_size as u32);
    unsafe {
        seq_buf_printf(core::ptr::addr_of_mut!(sb), c"PNP:".as_ptr() as *const u8)
    };
    while !::slate_support::opaque_is_null(id) {
        unsafe {
            seq_buf_printf(
                core::ptr::addr_of_mut!(sb),
                c" %s".as_ptr() as *const u8,
                (*id).id.as_mut_ptr(),
            )
        };
        id = unsafe { (*id).next };
    }
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pnp_kbd_probe")]
extern "C" fn i8042_pnp_kbd_probe(dev: *mut pnp_dev, did: *const pnp_device_id) -> i32 {
    let name: *const u8 = pnp_dev_name!(dev) as *const u8;
    if pnp_port_valid(dev, 0u32) != 0 && pnp_port_len(dev, 0u32) == 1 {
        unsafe {
            i8042_pnp_data_reg = pnp_port_start(dev, 0u32) as i32;
        }
    }
    if pnp_port_valid(dev, 1u32) != 0 && pnp_port_len(dev, 1u32) == 1 {
        unsafe {
            i8042_pnp_command_reg = pnp_port_start(dev, 1u32) as i32;
        }
    }
    if pnp_irq_valid(dev, 0u32) != 0 {
        unsafe {
            i8042_pnp_kbd_irq = pnp_irq(dev, 0u32) as i32;
        }
    }
    unsafe {
        scnprintf(
            core::ptr::addr_of_mut!(i8042_pnp_kbd_name.0) as *mut u8,
            core::mem::size_of::<[u8; 32]>() as u64,
            c"%s%s%s".as_ptr() as *const u8,
            (*did).id.as_ptr(),
            if strlen(name) != 0 {
                c":".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            name,
        )
    };
    unsafe {
        i8042_pnp_id_to_string(
            (*dev).id,
            core::ptr::addr_of_mut!(i8042_kbd_firmware_id.0) as *mut u8,
            core::mem::size_of::<[u8; 128]>() as i32,
        )
    };
    unsafe {
        i8042_kbd_fwnode = dev_fwnode!(core::ptr::addr_of_mut!((*dev).dev));
    }
    // Keyboard ports are always supposed to be wakeup-enabled
    unsafe { device_set_wakeup_enable(core::ptr::addr_of_mut!((*dev).dev), true) };
    unsafe {
        i8042_pnp_kbd_devices = i8042_pnp_kbd_devices.wrapping_add(1);
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pnp_aux_probe")]
extern "C" fn i8042_pnp_aux_probe(dev: *mut pnp_dev, did: *const pnp_device_id) -> i32 {
    let name: *const u8 = pnp_dev_name!(dev) as *const u8;
    if pnp_port_valid(dev, 0u32) != 0 && pnp_port_len(dev, 0u32) == 1 {
        unsafe {
            i8042_pnp_data_reg = pnp_port_start(dev, 0u32) as i32;
        }
    }
    if pnp_port_valid(dev, 1u32) != 0 && pnp_port_len(dev, 1u32) == 1 {
        unsafe {
            i8042_pnp_command_reg = pnp_port_start(dev, 1u32) as i32;
        }
    }
    if pnp_irq_valid(dev, 0u32) != 0 {
        unsafe {
            i8042_pnp_aux_irq = pnp_irq(dev, 0u32) as i32;
        }
    }
    unsafe {
        scnprintf(
            core::ptr::addr_of_mut!(i8042_pnp_aux_name.0) as *mut u8,
            core::mem::size_of::<[u8; 32]>() as u64,
            c"%s%s%s".as_ptr() as *const u8,
            (*did).id.as_ptr(),
            if strlen(name) != 0 {
                c":".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            name,
        )
    };
    unsafe {
        i8042_pnp_id_to_string(
            (*dev).id,
            core::ptr::addr_of_mut!(i8042_aux_firmware_id.0) as *mut u8,
            core::mem::size_of::<[u8; 128]>() as i32,
        )
    };
    unsafe {
        i8042_pnp_aux_devices = i8042_pnp_aux_devices.wrapping_add(1);
    }
    0
}

static pnp_kbd_devids: __SlateAlign16<[pnp_device_id; 16]> = __SlateAlign16(
    [
        pnp_device_id {
            id: *b"PNP0300\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0301\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0302\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0303\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0304\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0305\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0306\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0309\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP030a\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP030b\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0320\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0343\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0344\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0345\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"CPQA0D7\0",
            ..pnp_device_id::ZERO
        },
        {
            let mut __t0: pnp_device_id = unsafe { core::mem::zeroed() };
            __t0
        },
    ],
);

static mut i8042_pnp_kbd_driver: pnp_driver = {
    let mut __t0: pnp_driver = unsafe { core::mem::zeroed() };
    __t0.name = c"i8042 kbd".as_ptr() as *const u8;
    __t0.id_table = core::ptr::addr_of!(pnp_kbd_devids.0) as *const pnp_device_id;
    __t0.probe = Some(i8042_pnp_kbd_probe);
    __t0.driver = {
        let mut __t1: device_driver = unsafe { core::mem::zeroed() };
        __t1.suppress_bind_attrs = true;
        __t1.probe_type = PROBE_FORCE_SYNCHRONOUS;
        __t1
    };
    __t0
};

static pnp_aux_devids: __SlateAlign16<[pnp_device_id; 12]> = __SlateAlign16(
    [
        pnp_device_id {
            id: *b"AUI0200\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"FJC6000\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"FJC6001\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f03\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f0b\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f0e\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f12\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f13\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f19\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"PNP0f1c\0",
            ..pnp_device_id::ZERO
        },
        pnp_device_id {
            id: *b"SYN0801\0",
            ..pnp_device_id::ZERO
        },
        {
            let mut __t0: pnp_device_id = unsafe { core::mem::zeroed() };
            __t0
        },
    ],
);

static mut i8042_pnp_aux_driver: pnp_driver = {
    let mut __t0: pnp_driver = unsafe { core::mem::zeroed() };
    __t0.name = c"i8042 aux".as_ptr() as *const u8;
    __t0.id_table = core::ptr::addr_of!(pnp_aux_devids.0) as *const pnp_device_id;
    __t0.probe = Some(i8042_pnp_aux_probe);
    __t0.driver = {
        let mut __t1: device_driver = unsafe { core::mem::zeroed() };
        __t1.suppress_bind_attrs = true;
        __t1.probe_type = PROBE_FORCE_SYNCHRONOUS;
        __t1
    };
    __t0
};

fn i8042_pnp_exit() {
    if unsafe { i8042_pnp_kbd_registered } {
        unsafe {
            i8042_pnp_kbd_registered = false;
        }
        unsafe { pnp_unregister_driver(core::ptr::addr_of_mut!(i8042_pnp_kbd_driver)) };
    }
    if unsafe { i8042_pnp_aux_registered } {
        unsafe {
            i8042_pnp_aux_registered = false;
        }
        unsafe { pnp_unregister_driver(core::ptr::addr_of_mut!(i8042_pnp_aux_driver)) };
    }
}

#[unsafe(link_section = ".init.text")]
fn i8042_pnp_init() -> i32 {
    let mut kbd_irq_str: [u8; 4] = [0u8; 4];
    let mut aux_irq_str: [u8; 4] = [0u8; 4];
    let mut pnp_data_busted: bool = false;
    let mut err: i32 = 0;
    if unsafe { i8042_nopnp } {
        printk!(c"\x016i8042: PNP detection disabled\n".as_ptr() as *mut u8);
        return 0;
    }
    err = unsafe { pnp_register_driver(core::ptr::addr_of_mut!(i8042_pnp_kbd_driver)) };
    if err == 0 {
        unsafe {
            i8042_pnp_kbd_registered = true;
        }
    }
    err = unsafe { pnp_register_driver(core::ptr::addr_of_mut!(i8042_pnp_aux_driver)) };
    if err == 0 {
        unsafe {
            i8042_pnp_aux_registered = true;
        }
    }
    if (unsafe { i8042_pnp_kbd_devices }) == 0
        && (unsafe { i8042_pnp_aux_devices }) == 0 {
        i8042_pnp_exit();
        printk!(c"\x016i8042: PNP: No PS/2 controller found.\n".as_ptr() as *mut u8);
        if (unsafe { x86_platform.legacy.i8042 }) != X86_LEGACY_I8042_EXPECTED_PRESENT {
            return ENODEV.wrapping_neg();
        }
        printk!(c"\x016i8042: Probing ports directly.\n".as_ptr() as *mut u8);
        return 0;
    }
    if (unsafe { i8042_pnp_kbd_devices }) != 0 {
        unsafe {
            snprintf(
                kbd_irq_str.as_mut_ptr(),
                core::mem::size_of::<[u8; 4]>() as u64,
                c"%d".as_ptr() as *const u8,
                i8042_pnp_kbd_irq,
            )
        };
    }
    if (unsafe { i8042_pnp_aux_devices }) != 0 {
        unsafe {
            snprintf(
                aux_irq_str.as_mut_ptr(),
                core::mem::size_of::<[u8; 4]>() as u64,
                c"%d".as_ptr() as *const u8,
                i8042_pnp_aux_irq,
            )
        };
    }
    unsafe {
        printk__9!(
            c"\x016i8042: PNP: PS/2 Controller [%s%s%s] at %#x,%#x irq %s%s%s\n".as_ptr()
                as *mut u8,
            core::ptr::addr_of_mut!(i8042_pnp_kbd_name.0) as *mut u8,
            if i8042_pnp_kbd_devices != 0 && i8042_pnp_aux_devices != 0 {
                c",".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            core::ptr::addr_of_mut!(i8042_pnp_aux_name.0) as *mut u8,
            i8042_pnp_data_reg,
            i8042_pnp_command_reg,
            kbd_irq_str.as_mut_ptr(),
            if i8042_pnp_kbd_devices != 0 && i8042_pnp_aux_devices != 0 {
                c",".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            aux_irq_str.as_mut_ptr()
        );
    }
    if (unsafe { i8042_pnp_data_reg }) & !0xf == (unsafe { i8042_data_reg }) & !0xf
        && unsafe { i8042_pnp_data_reg != i8042_data_reg }
        || (unsafe { i8042_pnp_data_reg }) == 0 {
        unsafe {
            printk__3!(
                c"\x014i8042: PNP: PS/2 controller has invalid data port %#x; using default %#x\n"
                    .as_ptr() as *mut u8,
                i8042_pnp_data_reg,
                i8042_data_reg
            );
            i8042_pnp_data_reg = i8042_data_reg;
        }
        pnp_data_busted = true;
    }
    if (unsafe { i8042_pnp_command_reg }) & !0xf == (unsafe { i8042_command_reg }) & !0xf
        && unsafe { i8042_pnp_command_reg != i8042_command_reg }
        || (unsafe { i8042_pnp_command_reg }) == 0 {
        unsafe {
            printk__3!(
                c"\x014i8042: PNP: PS/2 controller has invalid command port %#x; using default %#x\n"
                    .as_ptr() as *mut u8,
                i8042_pnp_command_reg,
                i8042_command_reg
            );
            i8042_pnp_command_reg = i8042_command_reg;
        }
        pnp_data_busted = true;
    }
    if !unsafe { i8042_nokbd } && (unsafe { i8042_pnp_kbd_irq }) == 0 {
        unsafe {
            printk__2!(
                c"\x014i8042: PNP: PS/2 controller doesn't have KBD irq; using default %d\n"
                    .as_ptr() as *mut u8,
                i8042_kbd_irq
            );
            i8042_pnp_kbd_irq = i8042_kbd_irq;
        }
        pnp_data_busted = true;
    }
    if !unsafe { i8042_noaux } && (unsafe { i8042_pnp_aux_irq }) == 0 {
        if !pnp_data_busted && (unsafe { i8042_pnp_kbd_irq }) != 0 {
            printk!(
                c"\x014i8042: PNP: PS/2 appears to have AUX port disabled, if this is incorrect please boot with i8042.nopnp\n"
                    .as_ptr() as *mut u8
            );
            unsafe {
                i8042_noaux = true;
            }
        } else {
            unsafe {
                printk__2!(
                    c"\x014i8042: PNP: PS/2 controller doesn't have AUX irq; using default %d\n"
                        .as_ptr() as *mut u8,
                    i8042_aux_irq
                );
                i8042_pnp_aux_irq = i8042_aux_irq;
            }
        }
    }
    unsafe {
        i8042_data_reg = i8042_pnp_data_reg;
        i8042_command_reg = i8042_pnp_command_reg;
        i8042_kbd_irq = i8042_pnp_kbd_irq;
        i8042_aux_irq = i8042_pnp_aux_irq;
        i8042_bypass_aux_irq_test = !pnp_data_busted
            && dmi_check_system(
                core::ptr::addr_of!(i8042_dmi_laptop_table.0) as *const dmi_system_id,
            ) != 0;
    }
    0
}

#[unsafe(link_section = ".init.text")]
fn i8042_check_quirks() {
    let mut device_quirk_info: *const dmi_system_id = core::ptr::null();
    let mut quirks: u64 = 0;
    device_quirk_info = unsafe {
        dmi_first_match(
            core::ptr::addr_of!(i8042_dmi_quirk_table.0) as *const dmi_system_id,
        )
    };
    if ::slate_support::opaque_is_null(device_quirk_info) {
        return;
    }
    quirks = unsafe { (*device_quirk_info).driver_data as u64 };
    if quirks & SERIO_QUIRK_NOKBD!() != 0 {
        unsafe {
            i8042_nokbd = true;
        }
    }
    if quirks & SERIO_QUIRK_NOAUX!() != 0 {
        unsafe {
            i8042_noaux = true;
        }
    }
    if quirks & SERIO_QUIRK_NOMUX!() != 0 {
        unsafe {
            i8042_nomux = true;
        }
    }
    if quirks & SERIO_QUIRK_FORCEMUX!() != 0 {
        unsafe {
            i8042_nomux = false;
        }
    }
    if quirks & SERIO_QUIRK_UNLOCK!() != 0 {
        unsafe {
            i8042_unlock = true;
        }
    }
    if quirks & SERIO_QUIRK_PROBE_DEFER!() != 0 {
        unsafe {
            i8042_probe_defer = true;
        }
    }
    // Honor module parameter when value is not default
    if (unsafe { i8042_reset }) == (I8042_RESET_DEFAULT!() as u32) {
        if quirks & SERIO_QUIRK_RESET_ALWAYS!() != 0 {
            unsafe {
                i8042_reset = I8042_RESET_ALWAYS;
            }
        }
        if quirks & SERIO_QUIRK_RESET_NEVER!() != 0 {
            unsafe {
                i8042_reset = I8042_RESET_NEVER;
            }
        }
    }
    if quirks & SERIO_QUIRK_DIRECT!() != 0 {
        unsafe {
            i8042_direct = true;
        }
    }
    if quirks & SERIO_QUIRK_DUMBKBD!() != 0 {
        unsafe {
            i8042_dumbkbd = true;
        }
    }
    if quirks & SERIO_QUIRK_NOLOOP!() != 0 {
        unsafe {
            i8042_noloop = true;
        }
    }
    if quirks & SERIO_QUIRK_NOTIMEOUT!() != 0 {
        unsafe {
            i8042_notimeout = true;
        }
    }
    if quirks & SERIO_QUIRK_KBDRESET!() != 0 {
        unsafe {
            i8042_kbdreset = true;
        }
    }
    if quirks & SERIO_QUIRK_DRITEK!() != 0 {
        unsafe {
            i8042_dritek = true;
        }
    }
    if quirks & SERIO_QUIRK_NOPNP!() != 0 {
        unsafe {
            i8042_nopnp = true;
        }
    }
    if quirks & SERIO_QUIRK_FORCENORESTORE!() != 0 {
        unsafe {
            i8042_forcenorestore = true;
        }
    }
}

#[unsafe(link_section = ".init.text")]
fn i8042_platform_init() -> i32 {
    let mut retval: i32 = 0;
    let mut a20_on: u8 = 223;
    // Just return if platform does not have i8042 controller
    if (unsafe { x86_platform.legacy.i8042 }) == X86_LEGACY_I8042_PLATFORM_ABSENT {
        return ENODEV.wrapping_neg();
    }
    // On ix86 platforms touching the i8042 data register region can do really
    // bad things. Because of this the region is always reserved on ix86 boxes.
    //
    // 	if (!request_region(I8042_DATA_REG, 16, "i8042"))
    // 		return -EBUSY;
    unsafe {
        i8042_kbd_irq = I8042_MAP_IRQ!(1i32);
        i8042_aux_irq = I8042_MAP_IRQ!(12i32);
    }
    i8042_check_quirks();
    no_printk!(
        c"\x017i8042: Active quirks (empty means none):%s%s%s%s%s%s%s%s%s%s%s%s%s%s\n"
            .as_ptr() as *mut u8,
        if unsafe { i8042_nokbd } {
            c" nokbd".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_noaux } {
            c" noaux".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_nomux } {
            c" nomux".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_unlock } {
            c" unlock".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_probe_defer } {
            c"probe_defer".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if (unsafe { i8042_reset }) == (I8042_RESET_DEFAULT!() as u32) {
            c"".as_ptr() as *mut u8
        } else if (unsafe { i8042_reset }) == I8042_RESET_ALWAYS {
            c" reset_always".as_ptr() as *mut u8
        } else {
            c" reset_never".as_ptr() as *mut u8
        },
        if unsafe { i8042_direct } {
            c" direct".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_dumbkbd } {
            c" dumbkbd".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_noloop } {
            c" noloop".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_notimeout } {
            c" notimeout".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_kbdreset } {
            c" kbdreset".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_dritek } {
            c" dritek".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_nopnp } {
            c" nopnp".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        },
        if unsafe { i8042_forcenorestore } {
            c" forcenorestore".as_ptr() as *mut u8
        } else {
            c"".as_ptr() as *mut u8
        }
    );
    retval = i8042_pnp_init();
    if retval != 0 {
        return retval;
    }
    // A20 was already enabled during early kernel init. But some buggy
    // BIOSes (in MSI Laptops) require A20 to be enabled using 8042 to
    // resume from S3. So we do it here and hope that nothing breaks.
    i8042_command(core::ptr::addr_of_mut!(a20_on), 0x10d1i32);
    i8042_command(
        core::ptr::null_mut::<u8>(),
        0x00ffi32,
    ); // Null command for SMM firmware
    retval
}

fn i8042_platform_exit() {
    i8042_pnp_exit();
}

static mut i8042_start_time: u64 = unsafe { core::mem::zeroed() };

/// i8042_lock protects serialization between i8042_command and
/// the interrupt handler.
static mut i8042_lock: spinlock = spinlock {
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

/// Writers to AUX and KBD ports as well as users issuing i8042_command
/// directly should acquire i8042_mutex (by means of calling
/// i8042_lock_chip() and i8042_unlock_chip() helpers) to ensure that
/// they do not disturb each other (unfortunately in many i8042
/// implementations write to one of the ports will immediately abort
/// command that is being processed by another port).
static mut i8042_mutex: mutex = mutex {
    owner: __SlateRecord_types_h_195 {
        counter: 0i64,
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
    first_waiter: core::ptr::null_mut::<mutex_waiter>(),
    ..mutex::ZERO
};

#[repr(C)]
#[derive(Clone, Copy)]
struct i8042_port {
    serio: *mut serio,
    irq: i32,
    exists: bool,
    driver_bound: bool,
    mux: i8,
}

static mut i8042_ports: __SlateAlign16<[i8042_port; 6]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut i8042_initial_ctr: u8 = unsafe { core::mem::zeroed() };

static mut i8042_ctr: u8 = unsafe { core::mem::zeroed() };

static mut i8042_mux_present: bool = unsafe { core::mem::zeroed() };

static mut i8042_kbd_irq_registered: bool = unsafe { core::mem::zeroed() };

static mut i8042_aux_irq_registered: bool = unsafe { core::mem::zeroed() };

static mut i8042_suppress_kbd_ack: u8 = unsafe { core::mem::zeroed() };

static mut i8042_platform_device: *mut platform_device = unsafe { core::mem::zeroed() };

static mut i8042_platform_filter: Option<unsafe extern "C" fn(u8, u8, *mut serio, *mut ()) -> bool> = unsafe {
    core::mem::zeroed()
};

static mut i8042_platform_filter_context: *mut () = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_lock_chip")]
extern "C" fn i8042_lock_chip() {
    unsafe { mutex_lock(core::ptr::addr_of_mut!(i8042_mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_i8042_lock_chip_672: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn()>, *mut ()>(
        Some(i8042_lock_chip),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_unlock_chip")]
extern "C" fn i8042_unlock_chip() {
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(i8042_mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_i8042_unlock_chip_673: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn()>, *mut ()>(
        Some(i8042_unlock_chip),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_install_filter")]
extern "C" fn i8042_install_filter(
    filter: Option<unsafe extern "C" fn(u8, u8, *mut serio, *mut ()) -> bool>,
    context: *mut (),
) -> i32 {
    let mut __UNIQUE_ID_guard_674: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_674) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_675: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_675)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if (unsafe { i8042_platform_filter }) != None {
        return EBUSY.wrapping_neg();
    }
    unsafe {
        i8042_platform_filter = filter;
        i8042_platform_filter_context = context;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_i8042_install_filter_676: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(Option<unsafe extern "C" fn(u8, u8, *mut serio, *mut ()) -> bool>, *mut ()) -> i32>, *mut ()>(
        Some(i8042_install_filter),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_remove_filter")]
extern "C" fn i8042_remove_filter(
    filter: Option<unsafe extern "C" fn(u8, u8, *mut serio, *mut ()) -> bool>,
) -> i32 {
    let mut __UNIQUE_ID_guard_677: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_677) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_678: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_678)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    if (unsafe { i8042_platform_filter }) != filter {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        i8042_platform_filter = None;
        i8042_platform_filter_context = core::ptr::null_mut::<()>();
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_i8042_remove_filter_679: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(Option<unsafe extern "C" fn(u8, u8, *mut serio, *mut ()) -> bool>) -> i32>, *mut ()>(
        Some(i8042_remove_filter),
    )
};

// The i8042_wait_read() and i8042_wait_write functions wait for the i8042 to
// be ready for reading values from it / writing values to it.
// Called always with i8042_lock held.
fn i8042_wait_read() -> i32 {
    let mut i: i32 = 0;
    while !i8042_read_status() & I8042_STR_OBF != 0 && i < I8042_CTL_TIMEOUT {
        udelay(50u64);
        i = i.wrapping_add(1);
    }
    ((i == I8042_CTL_TIMEOUT) as i32).wrapping_neg()
}

fn i8042_wait_write() -> i32 {
    let mut i: i32 = 0;
    while i8042_read_status() & I8042_STR_IBF != 0 && i < I8042_CTL_TIMEOUT {
        udelay(50u64);
        i = i.wrapping_add(1);
    }
    ((i == I8042_CTL_TIMEOUT) as i32).wrapping_neg()
}

// i8042_flush() flushes all data that may be in the keyboard and mouse buffers
// of the i8042 down the toilet.
fn i8042_flush() -> i32 {
    let mut data: u8 = 0;
    let mut str: u8 = 0;
    let mut count: i32 = 0;
    let mut __UNIQUE_ID_guard_680: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_680) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_681: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_681)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    loop {
        let __v4: u8 = i8042_read_status() as u8;
        str = __v4;
        if (__v4 as i32) & I8042_STR_OBF == 0 {
            break;
        }
        let __v2: i32 = count;
        count = __v2.wrapping_add(1);
        if __v2 >= I8042_BUFFER_SIZE {
            return EIO.wrapping_neg();
        }
        udelay(50u64);
        data = i8042_read_data() as u8;
        if unsafe { i8042_debug } {
            unsafe {
                printk__4!(
                    c"\x017i8042: [%d] %02x <- i8042 (flush, %s)\n".as_ptr() as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32,
                    data as i32,
                    if (str as i32) & I8042_STR_AUXDATA != 0 {
                        c"aux".as_ptr() as *mut u8
                    } else {
                        c"kbd".as_ptr() as *mut u8
                    }
                );
            }
        }
    }
    0
}

// i8042_command() executes a command on the i8042. It also sends the input
// parameter(s) of the commands to it, and receives the output value(s). The
// parameters are to be stored in the param array, and the output is placed
// into the same array. The number of the parameters and output values is
// encoded in bits 8-11 of the command number.
fn __i8042_command(param: *mut u8, command: i32) -> i32 {
    let mut error: i32 = 0;
    if (unsafe { i8042_noloop }) && command == I8042_CMD_AUX_LOOP {
        return -1;
    }
    error = i8042_wait_write();
    if error != 0 {
        return error;
    }
    if unsafe { i8042_debug } {
        unsafe {
            printk__3!(
                c"\x017i8042: [%d] %02x -> i8042 (command)\n".as_ptr() as *mut u8,
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_sub(i8042_start_time) as i32,
                command & 0xff
            );
        }
    }
    i8042_write_command(command & 0xff);
    for i in 0..(command >> 12i32 & 0xf) {
        error = i8042_wait_write();
        if error != 0 {
            if unsafe { i8042_debug } {
                unsafe {
                    printk__2!(
                        c"\x017i8042: [%d]      -- i8042 (wait write timeout)\n".as_ptr()
                            as *mut u8,
                        core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                            .wrapping_sub(i8042_start_time) as i32
                    );
                }
            }
            return error;
        }
        if unsafe { i8042_debug } {
            unsafe {
                printk__3!(
                    c"\x017i8042: [%d] %02x -> i8042 (parameter)\n".as_ptr() as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32,
                    *param.wrapping_offset(i as isize) as i32
                );
            }
        }
        i8042_write_data(unsafe { *param.wrapping_offset(i as isize) as i32 });
    }
    for i in 0..(command >> 8i32 & 0xf) {
        error = i8042_wait_read();
        if error != 0 {
            if unsafe { i8042_debug } {
                unsafe {
                    printk__2!(
                        c"\x017i8042: [%d]      -- i8042 (wait read timeout)\n".as_ptr()
                            as *mut u8,
                        core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                            .wrapping_sub(i8042_start_time) as i32
                    );
                }
            }
            return error;
        }
        if command == I8042_CMD_AUX_LOOP
            && i8042_read_status() & I8042_STR_AUXDATA == 0 {
            if unsafe { i8042_debug } {
                unsafe {
                    printk__2!(
                        c"\x017i8042: [%d]      -- i8042 (auxerr)\n".as_ptr() as *mut u8,
                        core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                            .wrapping_sub(i8042_start_time) as i32
                    );
                }
            }
            return -1;
        }
        unsafe {
            *param.wrapping_offset(i as isize) = i8042_read_data() as u8;
        }
        if unsafe { i8042_debug } {
            unsafe {
                printk__3!(
                    c"\x017i8042: [%d] %02x <- i8042 (return)\n".as_ptr() as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32,
                    *param.wrapping_offset(i as isize) as i32
                );
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_command")]
extern "C" fn i8042_command(param: *mut u8, command: i32) -> i32 {
    if !unsafe { i8042_present } {
        return -1;
    }
    let mut __UNIQUE_ID_guard_682: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_682) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_683: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_683)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    __i8042_command(param, command)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_i8042_command_684: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut u8, i32) -> i32>, *mut ()>(
        Some(i8042_command),
    )
};

// i8042_kbd_write() sends a byte out through the keyboard interface.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_kbd_write")]
extern "C" fn i8042_kbd_write(port: *mut serio, c: u8) -> i32 {
    let mut error: i32 = 0;
    let mut __UNIQUE_ID_guard_685: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_685) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_686: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_686)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    error = i8042_wait_write();
    if error != 0 {
        return error;
    }
    if unsafe { i8042_debug } {
        unsafe {
            printk__3!(
                c"\x017i8042: [%d] %02x -> i8042 (kbd-data)\n".as_ptr() as *mut u8,
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_sub(i8042_start_time) as i32,
                c as i32
            );
        }
    }
    i8042_write_data(c as i32);
    0
}

// i8042_aux_write() sends a byte out through the aux interface.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_aux_write")]
extern "C" fn i8042_aux_write(serio: *mut serio, mut c: u8) -> i32 {
    let port: *mut i8042_port = unsafe { (*serio).port_data as *mut i8042_port };
    i8042_command(
        core::ptr::addr_of_mut!(c),
        if (unsafe { (*port).mux as i32 }) == -1 {
            I8042_CMD_AUX_SEND
        } else {
            I8042_CMD_MUX_SEND.wrapping_add(unsafe { (*port).mux as i32 })
        },
    )
}

// i8042_port_close attempts to clear AUX or KBD port state by disabling
// and then re-enabling it.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_port_close")]
extern "C" fn i8042_port_close(serio: *mut serio) {
    let mut irq_bit: i32 = 0;
    let mut disable_bit: i32 = 0;
    let port_name: *const u8 = if serio
        == unsafe { i8042_ports.0[I8042_AUX_PORT_NO as usize].serio } {
        irq_bit = I8042_CTR_AUXINT;
        disable_bit = I8042_CTR_AUXDIS;
        c"AUX".as_ptr() as *const u8
    } else {
        irq_bit = I8042_CTR_KBDINT;
        disable_bit = I8042_CTR_KBDDIS;
        c"KBD".as_ptr() as *const u8
    };
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) & !irq_bit) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        printk__2!(
            c"\x014i8042: Can't write CTR while closing %s port\n".as_ptr() as *mut u8,
            port_name
        );
    }
    udelay(50u64);
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) & !disable_bit) as u8;
        i8042_ctr = ((i8042_ctr as i32) | irq_bit) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        printk__2!(
            c"\x013i8042: Can't reactivate %s port\n".as_ptr() as *mut u8,
            port_name
        );
    }
    // See if there is any data appeared while we were messing with
    // port state.
    i8042_handle_data(0i32);
}

/// i8042_start() is called by serio core when port is about to finish
/// registering. It will mark port as existing so i8042_interrupt can
/// start sending data through it.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_start")]
extern "C" fn i8042_start(serio: *mut serio) -> i32 {
    let port: *mut i8042_port = unsafe { (*serio).port_data as *mut i8042_port };
    unsafe { device_set_wakeup_capable(core::ptr::addr_of_mut!((*serio).dev), true) };
    // On platforms using suspend-to-idle, allow the keyboard to
    // wake up the system from sleep by enabling keyboard wakeups
    // by default.  This is consistent with keyboard wakeup
    // behavior on many platforms using suspend-to-RAM (ACPI S3)
    // by default.
    if (unsafe { pm_suspend_default_s2idle() })
        && serio == unsafe { i8042_ports.0[I8042_KBD_PORT_NO as usize].serio } {
        unsafe { device_set_wakeup_enable(core::ptr::addr_of_mut!((*serio).dev), true) };
    }
    let mut __UNIQUE_ID_guard_687: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_687) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_688: *mut __SlateRecord_spinlock_h_620 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_620;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_688)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    unsafe {
        (*port).exists = true;
    }
    0
}

/// i8042_stop() marks serio port as non-existing so i8042_interrupt
/// will not try to send data to the port that is about to go away.
/// The function is called by serio core as part of unregister procedure.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_stop")]
extern "C" fn i8042_stop(serio: *mut serio) {
    let port: *mut i8042_port = unsafe { (*serio).port_data as *mut i8042_port };
    {
        let mut scope: __SlateRecord_spinlock_h_620 = class_spinlock_irq_constructor(
            core::ptr::addr_of_mut!(i8042_lock),
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_irq_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_690: *mut __SlateRecord_spinlock_h_620 = ((core::ptr::addr_of_mut!(i8042_lock)
            as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_620;
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_690)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_irq_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irq_lock_ptr(&scope))
            || !__is_cond_ptr__2!() {
            if false {
                break;
            } else {
                unsafe {
                    (*port).exists = false;
                    (*port).serio = core::ptr::null_mut::<serio>();
                }
            }
            break;
        }
    }
    // We need to make sure that interrupt handler finishes using
    // our serio port before we return from this function.
    // We synchronize with both AUX and KBD IRQs because there is
    // a (very unlikely) chance that AUX IRQ is raised for KBD port
    // and vice versa.
    unsafe { synchronize_irq(i8042_aux_irq as u32) };
    unsafe { synchronize_irq(i8042_kbd_irq as u32) };
}

/// i8042_filter() filters out unwanted bytes from the input data stream.
/// It is called from i8042_interrupt and thus is running with interrupts
/// off and i8042_lock held.
fn i8042_filter(data: u8, str: u8, serio: *mut serio) -> bool {
    if (unsafe { unlikely__2!(i8042_suppress_kbd_ack) }) != 0 {
        if !(str as i32) & I8042_STR_AUXDATA != 0
            && ((data as i32) == 0xfa || (data as i32) == 0xfe) {
            unsafe {
                i8042_suppress_kbd_ack = (i8042_suppress_kbd_ack as i32).wrapping_sub(1)
                    as u8;
            }
            if unsafe { i8042_debug } {
                unsafe {
                    printk__2!(
                        c"\x017i8042: [%d] Extra keyboard ACK - filtered out\n".as_ptr()
                            as *mut u8,
                        core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                            .wrapping_sub(i8042_start_time) as i32
                    );
                }
            }
            return true;
        }
    }
    if (unsafe { i8042_platform_filter }) == None {
        return false;
    }
    if unsafe {
        i8042_platform_filter.unwrap()(data, str, serio, i8042_platform_filter_context)
    } {
        if unsafe { i8042_debug } {
            unsafe {
                printk__2!(
                    c"\x017i8042: [%d] Filtered out by platform filter\n".as_ptr()
                        as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32
                );
            }
        }
        return true;
    }
    false
}

/// i8042_handle_mux() handles case when data is coming from one of
/// the multiplexed ports. It would be simple if not for quirks with
/// handling errors:
///
/// When MUXERR condition is signalled the data register can only contain
/// 0xfd, 0xfe or 0xff if implementation follows the spec. Unfortunately
/// it is not always the case. Some KBCs also report 0xfc when there is
/// nothing connected to the port while others sometimes get confused which
/// port the data came from and signal error leaving the data intact. They
/// _do not_ revert to legacy mode (actually I've never seen KBC reverting
/// to legacy mode yet, when we see one we'll add proper handling).
/// Anyway, we process 0xfc, 0xfd, 0xfe and 0xff as timeouts, and for the
/// rest assume that the data came from the same serio last byte
/// was transmitted (if transmission happened not too long ago).
fn i8042_handle_mux(str: u8, data: &mut u8, dfl: &mut u32) -> i32 {
    let mut mux_port: u32 = 0;
    mux_port = ((str as i32) >> 6i32 & 3) as u32;
    *dfl = 0;
    if (str as i32) & I8042_STR_MUXERR != 0 {
        if unsafe { i8042_debug } {
            unsafe {
                printk__4!(
                    c"\x017i8042: [%d] MUX error, status is %02x, data is %02x\n"
                        .as_ptr() as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32,
                    str as i32,
                    *data as i32
                );
            }
        }
        match *data as i32 {
            0xfc..=0xfe => {
                *dfl = SERIO_TIMEOUT!() as u32;
                *data = 254;
            }
            0xff => {
                *dfl = SERIO_PARITY!() as u32;
                *data = 254;
            }
            _ => {
                if unsafe {
                    time_before!(
                        core::ptr::read_volatile(core::ptr::addr_of!(jiffies)),
                        last_transmit.wrapping_add((1000i32 / 10i32) as u64)
                    )
                } {
                    mux_port = unsafe { last_port as u32 };
                } else {
                    // report timeout
                    *dfl = SERIO_TIMEOUT!() as u32;
                    *data = 254;
                }
            }
        }
    }
    unsafe {
        last_port = mux_port as u64;
        last_transmit = core::ptr::read_volatile(core::ptr::addr_of!(jiffies));
    }
    (I8042_MUX_PORT_NO as u32).wrapping_add(mux_port) as i32
}

static mut last_transmit: u64 = unsafe { core::mem::zeroed() };

static mut last_port: u64 = unsafe { core::mem::zeroed() };

/// i8042_handle_data() is the most important function in this driver -
/// it reads the data from the i8042, determines its destination serio
/// port, and sends received byte to the upper layers.
///
/// Returns true if there was data waiting, false otherwise.
fn i8042_handle_data(irq: i32) -> bool {
    let mut port: *mut i8042_port = core::ptr::null_mut();
    let mut serio: *mut serio = core::ptr::null_mut();
    let mut str: u8 = 0;
    let mut data: u8 = 0;
    let mut dfl: u32 = 0;
    let mut port_no: u32 = 0;
    let mut filtered: bool = false;
    {
        let mut scope: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
            core::ptr::addr_of_mut!(i8042_lock),
        );
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_692: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
            as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
        let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_692)
            as *mut _;
        let __slate_cleanup_1 = ::slate_support::Guard(
            &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irqsave_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                str = i8042_read_status() as u8;
                if unlikely__2!(!(str as i32) & I8042_STR_OBF) != 0 {
                    return false;
                }
                data = i8042_read_data() as u8;
                if (unsafe { i8042_mux_present })
                    && (str as i32) & I8042_STR_AUXDATA != 0 {
                    port_no = i8042_handle_mux(str, &mut data, &mut dfl) as u32;
                } else {
                    dfl = (if (str as i32) & I8042_STR_PARITY != 0 {
                        SERIO_PARITY!()
                    } else {
                        0u64
                    }) as u32;
                    if (str as i32) & I8042_STR_TIMEOUT != 0
                        && !unsafe { i8042_notimeout } {
                        dfl = ((dfl as u64) | SERIO_TIMEOUT!()) as u32;
                    }
                    port_no = (if (str as i32) & I8042_STR_AUXDATA != 0 {
                        I8042_AUX_PORT_NO
                    } else {
                        I8042_KBD_PORT_NO
                    }) as u32;
                }
                port = unsafe {
                    (core::ptr::addr_of_mut!(i8042_ports.0) as *mut i8042_port)
                        .wrapping_offset(port_no as isize)
                };
                serio = unsafe {
                    if (*port).exists {
                        (*port).serio
                    } else {
                        core::ptr::null_mut::<serio>()
                    }
                };
                if unsafe { i8042_debug } {
                    if !unsafe { (*port).driver_bound }
                        || unsafe { i8042_unmask_kbd_data } {
                        if unsafe { i8042_debug } {
                            unsafe {
                                printk__7!(
                                    c"\x017i8042: [%d] %02x <- i8042 (interrupt, %d, %d%s%s)\n"
                                        .as_ptr() as *mut u8,
                                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                                        .wrapping_sub(i8042_start_time) as i32,
                                    data as i32,
                                    port_no,
                                    irq,
                                    if (dfl as u64) & SERIO_PARITY!() != 0 {
                                        c", bad parity".as_ptr() as *mut u8
                                    } else {
                                        c"".as_ptr() as *mut u8
                                    },
                                    if (dfl as u64) & SERIO_TIMEOUT!() != 0 {
                                        c", timeout".as_ptr() as *mut u8
                                    } else {
                                        c"".as_ptr() as *mut u8
                                    }
                                );
                            }
                        }
                    } else {
                        if unsafe { i8042_debug } {
                            unsafe {
                                printk__6!(
                                    c"\x017i8042: [%d] ** <- i8042 (interrupt, %d, %d%s%s)\n"
                                        .as_ptr() as *mut u8,
                                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                                        .wrapping_sub(i8042_start_time) as i32,
                                    port_no,
                                    irq,
                                    if (dfl as u64) & SERIO_PARITY!() != 0 {
                                        c", bad parity".as_ptr() as *mut u8
                                    } else {
                                        c"".as_ptr() as *mut u8
                                    },
                                    if (dfl as u64) & SERIO_TIMEOUT!() != 0 {
                                        c", timeout".as_ptr() as *mut u8
                                    } else {
                                        c"".as_ptr() as *mut u8
                                    }
                                );
                            }
                        }
                    }
                }
                filtered = i8042_filter(data, str, serio);
            }
            break;
        }
    }
    if likely!(!::slate_support::opaque_is_null(serio) && !filtered) != 0 {
        unsafe { serio_interrupt(serio, data, dfl) };
    }
    true
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_interrupt")]
extern "C" fn i8042_interrupt(irq: i32, dev_id: *mut ()) -> u32 {
    if unlikely!(!i8042_handle_data(irq)) != 0 {
        if unsafe { i8042_debug } {
            unsafe {
                printk__3!(
                    c"\x017i8042: [%d] Interrupt %d, without any data\n".as_ptr()
                        as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32,
                    irq
                );
            }
        }
        return IRQ_NONE;
    }
    IRQ_HANDLED
}

// i8042_enable_kbd_port enables keyboard port on chip
fn i8042_enable_kbd_port() -> i32 {
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_KBDDIS) as u8;
        i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_KBDINT) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        unsafe {
            i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_KBDINT) as u8;
            i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_KBDDIS) as u8;
        }
        printk!(c"\x013i8042: Failed to enable KBD port\n".as_ptr() as *mut u8);
        return EIO.wrapping_neg();
    }
    0
}

// i8042_enable_aux_port enables AUX (mouse) port on chip
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_enable_aux_port")]
extern "C" fn i8042_enable_aux_port() -> i32 {
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_AUXDIS) as u8;
        i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_AUXINT) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        unsafe {
            i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_AUXINT) as u8;
            i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_AUXDIS) as u8;
        }
        printk!(c"\x013i8042: Failed to enable AUX port\n".as_ptr() as *mut u8);
        return EIO.wrapping_neg();
    }
    0
}

// i8042_enable_mux_ports enables 4 individual AUX ports after
// the controller has been switched into Multiplexed mode
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_enable_mux_ports")]
extern "C" fn i8042_enable_mux_ports() -> i32 {
    let mut param: u8 = 0;
    for i in 0..I8042_NUM_MUX_PORTS {
        i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_MUX_PFX.wrapping_add(i));
        i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_AUX_ENABLE);
    }
    i8042_enable_aux_port()
}

// i8042_set_mux_mode checks whether the controller has an
// active multiplexor and puts the chip into Multiplexed (true)
// or Legacy (false) mode.
fn i8042_set_mux_mode(multiplex: bool, mux_version: Option<&mut u8>) -> i32 {
    let mut mux_version = mux_version;
    let mut param: u8 = 0;
    let mut val: u8 = 0;
    // Get rid of bytes in the queue.
    i8042_flush();
    // Internal loopback test - send three bytes, they should come back from the
    // mouse interface, the last should be version.
    val = 240;
    param = 240;
    if i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_AUX_LOOP) != 0
        || (param as i32) != (val as i32) {
        return -1;
    }
    let __v0: u8 = (if multiplex { 0x56i32 } else { 0xf6i32 }) as u8;
    val = __v0;
    param = __v0;
    if i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_AUX_LOOP) != 0
        || (param as i32) != (val as i32) {
        return -1;
    }
    let __v1: u8 = (if multiplex { 0xa4i32 } else { 0xa5i32 }) as u8;
    val = __v1;
    param = __v1;
    if i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_AUX_LOOP) != 0
        || (param as i32) == (val as i32) {
        return -1;
    }
    // Workaround for interference with USB Legacy emulation
    // that causes a v10.12 MUX to be found.
    if (param as i32) == 0xac {
        return -1;
    }
    if let Some(mux_version) = mux_version.as_deref_mut() {
        *mux_version = param;
    }
    0
}

// i8042_check_mux() checks whether the controller supports the PS/2 Active
// Multiplexing specification by Synaptics, Phoenix, Insyde and
// LCS/Telegraphics.
fn i8042_check_mux() -> i32 {
    let mut mux_version: u8 = 0;
    if i8042_set_mux_mode(true, Some(&mut mux_version)) != 0 {
        return -1;
    }
    printk__3!(
        c"\x016i8042: Detected active multiplexing controller, rev %d.%d\n".as_ptr()
            as *mut u8,
        (mux_version as i32) >> 4i32 & 0xf,
        (mux_version as i32) & 0xf
    );
    // Disable all muxed ports by disabling AUX.
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_AUXDIS) as u8;
        i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_AUXINT) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        printk!(
            c"\x013i8042: Failed to disable AUX port, can't use MUX\n".as_ptr()
                as *mut u8
        );
        return EIO.wrapping_neg();
    }
    unsafe {
        i8042_mux_present = true;
    }
    0
}

/// The following is used to test AUX IRQ delivery.
static mut i8042_aux_irq_delivered: completion = unsafe { core::mem::zeroed() };

static mut i8042_irq_being_tested: bool = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_aux_test_irq")]
extern "C" fn i8042_aux_test_irq(irq: i32, dev_id: *mut ()) -> u32 {
    let mut str: u8 = 0;
    let mut data: u8 = 0;
    let mut __UNIQUE_ID_guard_693: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
        core::ptr::addr_of_mut!(i8042_lock),
    );
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_693) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut __UNIQUE_ID_unlock_694: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
        as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
    let __slate_cleanup_ptr_1 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_694)
        as *mut _;
    let __slate_cleanup_1 = ::slate_support::Guard(
        &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_1 as *mut _),
    );
    str = i8042_read_status() as u8;
    if (str as i32) & I8042_STR_OBF == 0 {
        return IRQ_NONE;
    }
    data = i8042_read_data() as u8;
    if unsafe { i8042_debug } {
        unsafe {
            printk__4!(
                c"\x017i8042: [%d] %02x <- i8042 (aux_test_irq, %s)\n".as_ptr()
                    as *mut u8,
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_sub(i8042_start_time) as i32,
                data as i32,
                if (str as i32) & I8042_STR_AUXDATA != 0 {
                    c"aux".as_ptr() as *mut u8
                } else {
                    c"kbd".as_ptr() as *mut u8
                }
            );
        }
    }
    if (unsafe { i8042_irq_being_tested }) && (data as i32) == 0xa5
        && (str as i32) & I8042_STR_AUXDATA != 0 {
        unsafe { complete(core::ptr::addr_of_mut!(i8042_aux_irq_delivered)) };
    }
    IRQ_HANDLED
}

/// i8042_toggle_aux - enables or disables AUX port on i8042 via command and
/// verifies success by readinng CTR. Used when testing for presence of AUX
/// port.
fn i8042_toggle_aux(on: bool) -> i32 {
    let mut param: u8 = 0;
    if i8042_command(
        core::ptr::addr_of_mut!(param),
        if on { I8042_CMD_AUX_ENABLE } else { I8042_CMD_AUX_DISABLE },
    ) != 0 {
        return -1;
    }
    // some chips need some time to set the I8042_CTR_AUXDIS bit
    for i in 0i32..100i32 {
        udelay(50u64);
        if i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_CTL_RCTR) != 0 {
            return -1;
        }
        if (((param as i32) & I8042_CTR_AUXDIS == 0) as i32) == (on as i32) {
            return 0;
        }
    }
    -1
}

// i8042_check_aux() applies as much paranoia as it can at detecting
// the presence of an AUX interface.
fn i8042_check_aux() -> i32 {
    let mut retval: i32 = -1;
    let mut irq_registered: bool = false;
    let mut aux_loop_broken: bool = false;
    let mut param: u8 = 0;
    // Get rid of bytes in the queue.
    i8042_flush();
    // Internal loopback test - filters out AT-type i8042's. Unfortunately
    // SiS screwed up and their 5597 doesn't support the LOOP command even
    // though it has an AUX port.
    param = 0x5a;
    retval = i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_AUX_LOOP);
    if retval != 0 || (param as i32) != 0x5a {
        // External connection test - filters out AT-soldered PS/2 i8042's
        // 0x00 - no error, 0x01-0x03 - clock/data stuck, 0xff - general error
        // 0xfa - no error on some notebooks which ignore the spec
        // Because it's common for chipsets to return error on perfectly functioning
        // AUX ports, we test for this only when the LOOP command failed.
        if i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_AUX_TEST) != 0
            || param != 0 && (param as i32) != 0xfa && (param as i32) != 0xff {
            return -1;
        }
        // If AUX_LOOP completed without error but returned unexpected data
        // mark it as broken
        if retval == 0 {
            aux_loop_broken = true;
        }
    }
    // Bit assignment test - filters out PS/2 i8042's in AT mode
    if i8042_toggle_aux(false) != 0 {
        printk!(
            c"\x014i8042: Failed to disable AUX port, but continuing anyway... Is this a SiS?\n"
                .as_ptr() as *mut u8
        );
        printk!(
            c"\x014i8042: If AUX port is really absent please use the 'i8042.noaux' option\n"
                .as_ptr() as *mut u8
        );
    }
    if i8042_toggle_aux(true) != 0 {
        return -1;
    }
    // Reset keyboard (needed on some laptops to successfully detect
    // touchpad, e.g., some Gigabyte laptop models with Elantech
    // touchpads).
    if unsafe { i8042_kbdreset } {
        printk!(
            c"\x014i8042: Attempting to reset device connected to KBD port\n".as_ptr()
                as *mut u8
        );
        i8042_kbd_write(core::ptr::null_mut::<serio>(), 0xffi32 as u8);
    }
    // Test AUX IRQ delivery to make sure BIOS did not grab the IRQ and
    // used it for a PCI card or somethig else.
    '__slate_break_3: {
        if (unsafe { i8042_noloop || i8042_bypass_aux_irq_test }) || aux_loop_broken {
            // Without LOOP command we can't test AUX IRQ delivery. Assume the port
            // is working and hope we are right.
            retval = 0;
        } else {
            if (unsafe {
                request_irq(
                    i8042_aux_irq as u32,
                    Some(i8042_aux_test_irq),
                    IRQF_SHARED as u64,
                    c"i8042".as_ptr() as *const u8,
                    i8042_platform_device as *mut (),
                )
            }) == 0 {
                irq_registered = true;
                if i8042_enable_aux_port() == 0 {
                    {
                        let mut scope: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
                            core::ptr::addr_of_mut!(i8042_lock),
                        );
                        let __slate_cleanup_ptr_4 = core::ptr::addr_of_mut!(scope)
                            as *mut _;
                        let __slate_cleanup_4 = ::slate_support::Guard(
                            &mut || class_spinlock_irqsave_destructor(
                                __slate_cleanup_ptr_4 as *mut _,
                            ),
                        );
                        let mut __UNIQUE_ID_unlock_696: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
                            as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
                        let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_696)
                            as *mut _;
                        let __slate_cleanup_5 = ::slate_support::Guard(
                            &mut || __class_spinlock_irqsave_cleanup_ctx(
                                __slate_cleanup_ptr_5 as *mut _,
                            ),
                        );
                        while !::slate_support::opaque_is_null(
                            class_spinlock_irqsave_lock_ptr(&scope),
                        ) || !__is_cond_ptr__3!() {
                            if false {
                                break;
                            } else {
                                init_completion(
                                    core::ptr::addr_of_mut!(i8042_aux_irq_delivered),
                                );
                                unsafe {
                                    i8042_irq_being_tested = true;
                                }
                                param = 165;
                                retval = __i8042_command(
                                    core::ptr::addr_of_mut!(param),
                                    I8042_CMD_AUX_LOOP & 0xf0ff,
                                );
                                if retval != 0 {
                                    break '__slate_break_3;
                                }
                            }
                            break;
                        }
                    }
                    if (unsafe {
                        wait_for_completion_timeout(
                            core::ptr::addr_of_mut!(i8042_aux_irq_delivered),
                            msecs_to_jiffies(250u32),
                        )
                    }) == 0 {
                        // AUX IRQ was never delivered so we need to flush the controller to
                        // get rid of the byte we put there; otherwise keyboard may not work.
                        if unsafe { i8042_debug } {
                            unsafe {
                                printk__2!(
                                    c"\x017i8042: [%d]      -- i8042 (aux irq test timeout)\n"
                                        .as_ptr() as *mut u8,
                                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                                        .wrapping_sub(i8042_start_time) as i32
                                );
                            }
                        }
                        i8042_flush();
                        retval = -1;
                    }
                }
            }
        }
    }
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_AUXDIS) as u8;
    } // Disable the interface.
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_AUXINT) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        retval = -1;
    }
    if irq_registered {
        unsafe { free_irq(i8042_aux_irq as u32, i8042_platform_device as *mut ()) };
    }
    retval
}

fn i8042_controller_check() -> i32 {
    if i8042_flush() != 0 {
        printk!(c"\x016i8042: No controller found\n".as_ptr() as *mut u8);
        return ENODEV.wrapping_neg();
    }
    0
}

fn i8042_controller_selftest() -> i32 {
    let mut param: u8 = 0;
    let mut i: i32 = 0;
    // We try this 5 times; on some really fragile systems this does not
    // take the first time...
    loop {
        if i8042_command(core::ptr::addr_of_mut!(param), I8042_CMD_CTL_TEST) != 0 {
            printk!(
                c"\x013i8042: i8042 controller selftest timeout\n".as_ptr() as *mut u8
            );
            return ENODEV.wrapping_neg();
        }
        if (param as i32) == I8042_RET_CTL_TEST {
            return 0;
        }
        if unsafe { i8042_debug } {
            unsafe {
                printk__4!(
                    c"\x017i8042: [%d] i8042 controller selftest: %#x != %#x\n".as_ptr()
                        as *mut u8,
                    core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                        .wrapping_sub(i8042_start_time) as i32,
                    param as i32,
                    I8042_RET_CTL_TEST
                );
            }
        }
        unsafe { msleep(50u32) };
        let __v3: i32 = i;
        i = __v3.wrapping_add(1);
        if __v3 >= 5 {
            break;
        }
    }
    // On x86, we don't fail entire i8042 initialization if controller
    // reset fails in hopes that keyboard port will still be functional
    // and user will still get a working keyboard. This is especially
    // important on netbooks. On other arches we trust hardware more.
    printk!(
        c"\x016i8042: giving up on controller selftest, continuing anyway...\n".as_ptr()
            as *mut u8
    );
    0
}

// i8042_controller_init initializes the i8042 controller, and,
// most importantly, sets it into non-xlated mode if that's
// desired.
fn i8042_controller_init() -> i32 {
    let mut n: i32 = 0;
    let mut ctr: [u8; 2] = [0u8; 2];
    // Save the CTR for restore on unload / reboot.
    loop {
        if n >= 10 {
            printk!(c"\x013i8042: Unable to get stable CTR read\n".as_ptr() as *mut u8);
            return EIO.wrapping_neg();
        }
        if n != 0 {
            udelay(50u64);
        }
        let __v1: i32 = n;
        n = __v1.wrapping_add(1);
        if i8042_command(
            ctr.as_mut_ptr().wrapping_offset((__v1 % 2) as isize),
            I8042_CMD_CTL_RCTR,
        ) != 0 {
            printk!(
                c"\x013i8042: Can't read CTR while initializing i8042\n".as_ptr()
                    as *mut u8
            );
            return if unsafe { i8042_probe_defer } {
                EPROBE_DEFER.wrapping_neg()
            } else {
                EIO.wrapping_neg()
            };
        }
        if !(n < 2 || (ctr[0] as i32) != (ctr[1] as i32)) {
            break;
        }
    }
    let __v4: u8 = ctr[0];
    unsafe {
        i8042_ctr = __v4;
        i8042_initial_ctr = __v4;
    }
    // Disable the keyboard interface and interrupt.
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_KBDDIS) as u8;
        i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_KBDINT) as u8;
    }
    // Handle keylock.
    {
        let mut scope: __SlateRecord_spinlock_h_642 = class_spinlock_irqsave_constructor(
            core::ptr::addr_of_mut!(i8042_lock),
        );
        let __slate_cleanup_ptr_5 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_5 = ::slate_support::Guard(
            &mut || class_spinlock_irqsave_destructor(__slate_cleanup_ptr_5 as *mut _),
        );
        let mut __UNIQUE_ID_unlock_698: *mut __SlateRecord_spinlock_h_642 = ((core::ptr::addr_of_mut!(i8042_lock)
            as u64) as *mut ()) as *mut __SlateRecord_spinlock_h_642;
        let __slate_cleanup_ptr_6 = core::ptr::addr_of_mut!(__UNIQUE_ID_unlock_698)
            as *mut _;
        let __slate_cleanup_6 = ::slate_support::Guard(
            &mut || __class_spinlock_irqsave_cleanup_ctx(__slate_cleanup_ptr_6 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_spinlock_irqsave_lock_ptr(&scope))
            || !__is_cond_ptr__3!() {
            if false {
                break;
            } else {
                if !i8042_read_status() & I8042_STR_KEYLOCK != 0 {
                    if unsafe { i8042_unlock } {
                        unsafe {
                            i8042_ctr = ((i8042_ctr as i32) | I8042_CTR_IGNKEYLOCK)
                                as u8;
                        }
                    } else {
                        printk!(
                            c"\x014i8042: Warning: Keylock active\n".as_ptr() as *mut u8
                        );
                    }
                }
            }
            break;
        }
    }
    // If the chip is configured into nontranslated mode by the BIOS, don't
    // bother enabling translating and be happy.
    if !unsafe { i8042_ctr as i32 } & I8042_CTR_XLATE != 0 {
        unsafe {
            i8042_direct = true;
        }
    }
    // Set nontranslated mode for the kbd interface if requested by an option.
    // After this the kbd interface becomes a simple serial in/out, like the aux
    // interface is. We don't do this by default, since it can confuse notebook
    // BIOSes.
    if unsafe { i8042_direct } {
        unsafe {
            i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_XLATE) as u8;
        }
    }
    // Write CTR back.
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        printk!(
            c"\x013i8042: Can't write CTR while initializing i8042\n".as_ptr() as *mut u8
        );
        return EIO.wrapping_neg();
    }
    // Flush whatever accumulated while we were disabling keyboard port.
    i8042_flush();
    0
}

// Reset the controller and reset CRT to the original value set by BIOS.
fn i8042_controller_reset(s2r_wants_reset: bool) {
    i8042_flush();
    // Disable both KBD and AUX interfaces so they don't get in the way
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) | (I8042_CTR_KBDDIS | I8042_CTR_AUXDIS)) as u8;
        i8042_ctr = ((i8042_ctr as i32) & !(I8042_CTR_KBDINT | I8042_CTR_AUXINT)) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        printk!(c"\x014i8042: Can't write CTR while resetting\n".as_ptr() as *mut u8);
    }
    // Disable MUX mode if present.
    if unsafe { i8042_mux_present } {
        i8042_set_mux_mode(false, None);
    }
    // Reset the controller if requested.
    if (unsafe { i8042_reset }) == I8042_RESET_ALWAYS
        || (unsafe { i8042_reset }) == I8042_RESET_ON_S2RAM && s2r_wants_reset {
        i8042_controller_selftest();
    }
    // Restore the original control register setting.
    if i8042_command(core::ptr::addr_of_mut!(i8042_initial_ctr), I8042_CMD_CTL_WCTR)
        != 0 {
        printk!(c"\x014i8042: Can't restore CTR\n".as_ptr() as *mut u8);
    }
}

// i8042_panic_blink() will turn the keyboard LEDs on or off and is called
// when kernel panics. Flashing LEDs is useful for users running X who may
// not see the console and will help distinguishing panics from "real"
// lockups.
//
// Note that DELAY has a limit of 10ms so we will not get stuck here
// waiting for KBC to free up even if KBD interrupt is off
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_panic_blink")]
extern "C" fn i8042_panic_blink(state: i32) -> i64 {
    let mut delay: i64 = 0;
    let mut led: u8 = 0;
    led = (if state != 0 { 0x01i32 | 0x04i32 } else { 0i32 }) as u8;
    while i8042_read_status() & I8042_STR_IBF != 0 {
        mdelay!(1i32);
        let __v2: i64 = delay.wrapping_add(1);
        delay = __v2;
        if __v2 > 10 {
            return delay;
        }
    }
    if unsafe { i8042_debug } {
        unsafe {
            printk__3!(
                c"\x017i8042: [%d] %02x -> i8042 (panic blink)\n".as_ptr() as *mut u8,
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_sub(i8042_start_time) as i32,
                0xedi32
            );
        }
    }
    unsafe {
        i8042_suppress_kbd_ack = 2;
    }
    i8042_write_data(0xedi32); // set leds
    mdelay!(1i32);
    let __v7: i64 = delay.wrapping_add(1);
    delay = __v7;
    if __v7 > 10 {
        return delay;
    }
    while i8042_read_status() & I8042_STR_IBF != 0 {
        mdelay!(1i32);
        let __v10: i64 = delay.wrapping_add(1);
        delay = __v10;
        if __v10 > 10 {
            return delay;
        }
    }
    mdelay!(1i32);
    let __v14: i64 = delay.wrapping_add(1);
    delay = __v14;
    if __v14 > 10 {
        return delay;
    }
    if unsafe { i8042_debug } {
        unsafe {
            printk__3!(
                c"\x017i8042: [%d] %02x -> i8042 (panic blink)\n".as_ptr() as *mut u8,
                core::ptr::read_volatile(core::ptr::addr_of!(jiffies))
                    .wrapping_sub(i8042_start_time) as i32,
                led as i32
            );
        }
    }
    i8042_write_data(led as i32);
    mdelay!(1i32);
    let __v18: i64 = delay.wrapping_add(1);
    delay = __v18;
    if __v18 > 10 {
        return delay;
    }
    delay
}

fn i8042_dritek_enable() {
    let mut param: u8 = 144;
    let mut error: i32 = 0;
    error = i8042_command(core::ptr::addr_of_mut!(param), 0x1059i32);
    if error != 0 {
        printk__2!(
            c"\x014i8042: Failed to enable DRITEK extension: %d\n".as_ptr() as *mut u8,
            error
        );
    }
}

// Here we try to reset everything back to a state we had
// before suspending.
fn i8042_controller_resume(s2r_wants_reset: bool) -> i32 {
    let mut error: i32 = 0;
    error = i8042_controller_check();
    if error != 0 {
        return error;
    }
    if (unsafe { i8042_reset }) == I8042_RESET_ALWAYS
        || (unsafe { i8042_reset }) == I8042_RESET_ON_S2RAM && s2r_wants_reset {
        error = i8042_controller_selftest();
        if error != 0 {
            return error;
        }
    }
    // Restore original CTR value and disable all ports
    unsafe {
        i8042_ctr = i8042_initial_ctr;
    }
    if unsafe { i8042_direct } {
        unsafe {
            i8042_ctr = ((i8042_ctr as i32) & !I8042_CTR_XLATE) as u8;
        }
    }
    unsafe {
        i8042_ctr = ((i8042_ctr as i32) | (I8042_CTR_AUXDIS | I8042_CTR_KBDDIS)) as u8;
        i8042_ctr = ((i8042_ctr as i32) & !(I8042_CTR_AUXINT | I8042_CTR_KBDINT)) as u8;
    }
    if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
        printk!(
            c"\x014i8042: Can't write CTR to resume, retrying...\n".as_ptr() as *mut u8
        );
        unsafe { msleep(50u32) };
        if i8042_command(core::ptr::addr_of_mut!(i8042_ctr), I8042_CMD_CTL_WCTR) != 0 {
            printk!(c"\x013i8042: CTR write retry failed\n".as_ptr() as *mut u8);
            return EIO.wrapping_neg();
        }
    }
    if unsafe { i8042_dritek } {
        i8042_dritek_enable();
    }
    if unsafe { i8042_mux_present } {
        if i8042_set_mux_mode(true, None) != 0 || i8042_enable_mux_ports() != 0 {
            printk!(
                c"\x014i8042: failed to resume active multiplexor, mouse won't work\n"
                    .as_ptr() as *mut u8
            );
        }
    } else {
        if !::slate_support::opaque_is_null(
            unsafe { i8042_ports.0[I8042_AUX_PORT_NO as usize].serio },
        ) {
            i8042_enable_aux_port();
        }
    }
    if !::slate_support::opaque_is_null(
        unsafe { i8042_ports.0[I8042_KBD_PORT_NO as usize].serio },
    ) {
        i8042_enable_kbd_port();
    }
    i8042_handle_data(0i32);
    0
}

// Here we try to restore the original BIOS settings to avoid
// upsetting it.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pm_suspend")]
extern "C" fn i8042_pm_suspend(dev: *mut device) -> i32 {
    if !unsafe { i8042_forcenorestore } && pm_suspend_via_firmware() {
        i8042_controller_reset(true);
    }
    // Set up serio interrupts for system wakeup.
    for i in 0..I8042_NUM_PORTS!() {
        let serio: *mut serio = unsafe { i8042_ports.0[i as usize].serio };
        if !::slate_support::opaque_is_null(serio)
            && device_may_wakeup(unsafe { core::ptr::addr_of_mut!((*serio).dev) }) {
            enable_irq_wake(unsafe { i8042_ports.0[i as usize].irq as u32 });
        }
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pm_resume_noirq")]
extern "C" fn i8042_pm_resume_noirq(dev: *mut device) -> i32 {
    if (unsafe { i8042_forcenorestore }) || !pm_resume_via_firmware() {
        i8042_handle_data(0i32);
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pm_resume")]
extern "C" fn i8042_pm_resume(dev: *mut device) -> i32 {
    let mut want_reset: bool = false;
    for i in 0..I8042_NUM_PORTS!() {
        let serio: *mut serio = unsafe { i8042_ports.0[i as usize].serio };
        if !::slate_support::opaque_is_null(serio)
            && device_may_wakeup(unsafe { core::ptr::addr_of_mut!((*serio).dev) }) {
            disable_irq_wake(unsafe { i8042_ports.0[i as usize].irq as u32 });
        }
    }
    // If platform firmware was not going to be involved in suspend, we did
    // not restore the controller state to whatever it had been at boot
    // time, so we do not need to do anything.
    if (unsafe { i8042_forcenorestore }) || !pm_suspend_via_firmware() {
        return 0;
    }
    // We only need to reset the controller if we are resuming after handing
    // off control to the platform firmware, otherwise we can simply restore
    // the mode.
    want_reset = pm_resume_via_firmware();
    i8042_controller_resume(want_reset)
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pm_thaw")]
extern "C" fn i8042_pm_thaw(dev: *mut device) -> i32 {
    i8042_handle_data(0i32);
    0
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pm_reset")]
extern "C" fn i8042_pm_reset(dev: *mut device) -> i32 {
    i8042_controller_reset(false);
    0
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_pm_restore")]
extern "C" fn i8042_pm_restore(dev: *mut device) -> i32 {
    i8042_controller_resume(false)
}

static i8042_pm_ops: __SlateConst<dev_pm_ops> = __SlateConst(
    dev_pm_ops {
        suspend: Some(i8042_pm_suspend),
        resume: Some(i8042_pm_resume),
        thaw: Some(i8042_pm_thaw),
        poweroff: Some(i8042_pm_reset),
        restore: Some(i8042_pm_restore),
        resume_noirq: Some(i8042_pm_resume_noirq),
        ..dev_pm_ops::ZERO
    },
);

// We need to reset the 8042 back to original mode on system shutdown,
// because otherwise BIOSes will be confused.
#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_shutdown")]
extern "C" fn i8042_shutdown(dev: *mut platform_device) {
    i8042_controller_reset(false);
}

fn i8042_create_kbd_port() -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut serio: *mut serio = core::ptr::null_mut();
    let port: *mut i8042_port = unsafe {
        (core::ptr::addr_of_mut!(i8042_ports.0) as *mut i8042_port)
            .wrapping_offset(I8042_KBD_PORT_NO as isize)
    };
    let mut __v0: *mut serio;
    let __obj_size: u64 = size_mul(core::mem::size_of::<serio>() as u64, 1u64);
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
    __v0 = __v1 as *mut serio;
    serio = __v0;
    if ::slate_support::opaque_is_null(serio) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*serio).id.r#type = (if i8042_direct { SERIO_8042 } else { SERIO_8042_XL })
            as u8;
        (*serio).write = {
            let __t0: Option<unsafe extern "C" fn(*mut serio, u8) -> i32> = if i8042_dumbkbd {
                None
            } else {
                Some(i8042_kbd_write)
            };
            __t0
        };
        (*serio).start = Some(i8042_start);
        (*serio).stop = Some(i8042_stop);
        (*serio).close = Some(i8042_port_close);
        (*serio).ps2_cmd_mutex = core::ptr::addr_of_mut!(i8042_mutex);
        (*serio).port_data = port as *mut ();
        (*serio).dev.parent = core::ptr::addr_of_mut!((*i8042_platform_device).dev);
        strscpy__14!(
            (*serio).name.as_mut_ptr(),
            c"i8042 KBD port".as_ptr() as *mut u8,
            core::mem::size_of::<[u8; 32]>() as u64
        );
        strscpy__13!(
            (*serio).phys.as_mut_ptr(),
            c"isa0060/serio0".as_ptr() as *mut u8,
            core::mem::size_of::<[u8; 32]>() as u64
        );
        strscpy__18!(
            (*serio).firmware_id.as_mut_ptr(),
            core::ptr::addr_of_mut!(i8042_kbd_firmware_id.0) as *mut u8,
            core::mem::size_of::<[u8; 128]>() as u64
        );
    }
    unsafe {
        set_primary_fwnode(core::ptr::addr_of_mut!((*serio).dev), i8042_kbd_fwnode)
    };
    unsafe {
        (*port).serio = serio;
        (*port).irq = i8042_kbd_irq;
    }
    0
}

fn i8042_create_aux_port(idx: i32) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut serio: *mut serio = core::ptr::null_mut();
    let port_no: i32 = if idx < 0 {
        I8042_AUX_PORT_NO
    } else {
        I8042_MUX_PORT_NO.wrapping_add(idx)
    };
    let port: *mut i8042_port = unsafe {
        (core::ptr::addr_of_mut!(i8042_ports.0) as *mut i8042_port)
            .wrapping_offset(port_no as isize)
    };
    let mut __v0: *mut serio;
    let __obj_size: u64 = size_mul(core::mem::size_of::<serio>() as u64, 1u64);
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
    __v0 = __v1 as *mut serio;
    serio = __v0;
    if ::slate_support::opaque_is_null(serio) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*serio).id.r#type = SERIO_8042 as u8;
        (*serio).write = Some(i8042_aux_write);
        (*serio).start = Some(i8042_start);
        (*serio).stop = Some(i8042_stop);
        (*serio).ps2_cmd_mutex = core::ptr::addr_of_mut!(i8042_mutex);
        (*serio).port_data = port as *mut ();
        (*serio).dev.parent = core::ptr::addr_of_mut!((*i8042_platform_device).dev);
    }
    if idx < 0 {
        unsafe {
            strscpy__16!(
                (*serio).name.as_mut_ptr(),
                c"i8042 AUX port".as_ptr() as *mut u8,
                core::mem::size_of::<[u8; 32]>() as u64
            );
            strscpy__12!(
                (*serio).phys.as_mut_ptr(),
                c"isa0060/serio1".as_ptr() as *mut u8,
                core::mem::size_of::<[u8; 32]>() as u64
            );
            strscpy__9!(
                (*serio).firmware_id.as_mut_ptr(),
                core::ptr::addr_of_mut!(i8042_aux_firmware_id.0) as *mut u8,
                core::mem::size_of::<[u8; 128]>() as u64
            );
            (*serio).close = Some(i8042_port_close);
        }
    } else {
        unsafe {
            snprintf(
                (*serio).name.as_mut_ptr(),
                core::mem::size_of::<[u8; 32]>() as u64,
                c"i8042 AUX%d port".as_ptr() as *const u8,
                idx,
            )
        };
        unsafe {
            snprintf(
                (*serio).phys.as_mut_ptr(),
                core::mem::size_of::<[u8; 32]>() as u64,
                c"isa0060/serio%d".as_ptr() as *const u8,
                idx.wrapping_add(1),
            )
        };
        unsafe {
            strscpy__11!(
                (*serio).firmware_id.as_mut_ptr(),
                core::ptr::addr_of_mut!(i8042_aux_firmware_id.0) as *mut u8,
                core::mem::size_of::<[u8; 128]>() as u64
            );
        }
    }
    unsafe {
        (*port).serio = serio;
        (*port).mux = idx as i8;
        (*port).irq = i8042_aux_irq;
    }
    0
}

fn i8042_free_kbd_port() {
    unsafe { kfree(i8042_ports.0[I8042_KBD_PORT_NO as usize].serio as *const ()) };
    unsafe {
        i8042_ports.0[I8042_KBD_PORT_NO as usize].serio = core::ptr::null_mut::<serio>();
    }
}

fn i8042_free_aux_ports() {
    for i in I8042_AUX_PORT_NO..I8042_NUM_PORTS!() {
        unsafe { kfree(i8042_ports.0[i as usize].serio as *const ()) };
        unsafe {
            i8042_ports.0[i as usize].serio = core::ptr::null_mut::<serio>();
        }
    }
}

fn i8042_register_ports() {
    for i in 0..I8042_NUM_PORTS!() {
        let serio: *mut serio = unsafe { i8042_ports.0[i as usize].serio };
        if ::slate_support::opaque_is_null(serio) {
            continue;
        }
        unsafe {
            printk__5!(
                c"\x016serio: %s at %#lx,%#lx irq %d\n".as_ptr() as *mut u8,
                (*serio).name.as_mut_ptr(),
                i8042_data_reg as u64,
                i8042_command_reg as u64,
                i8042_ports.0[i as usize].irq
            );
        }
        serio_register_port!(serio);
    }
}

fn i8042_unregister_ports() {
    for i in 0..I8042_NUM_PORTS!() {
        if !::slate_support::opaque_is_null(unsafe { i8042_ports.0[i as usize].serio }) {
            unsafe { serio_unregister_port(i8042_ports.0[i as usize].serio) };
            unsafe {
                i8042_ports.0[i as usize].serio = core::ptr::null_mut::<serio>();
            }
        }
    }
}

fn i8042_free_irqs() {
    if unsafe { i8042_aux_irq_registered } {
        unsafe { free_irq(i8042_aux_irq as u32, i8042_platform_device as *mut ()) };
    }
    if unsafe { i8042_kbd_irq_registered } {
        unsafe { free_irq(i8042_kbd_irq as u32, i8042_platform_device as *mut ()) };
    }
    let __v0: bool = false;
    unsafe {
        i8042_kbd_irq_registered = __v0;
        i8042_aux_irq_registered = __v0;
    }
}

fn i8042_setup_aux() -> i32 {
    let mut aux_enable: Option<unsafe extern "C" fn() -> i32> = None;
    let mut error: i32 = 0;
    if i8042_check_aux() != 0 {
        return ENODEV.wrapping_neg();
    }
    '__slate_break_0: {
        if (unsafe { i8042_nomux }) || i8042_check_mux() != 0 {
            error = i8042_create_aux_port(-1i32);
            if error != 0 {
                break '__slate_break_0;
            }
            aux_enable = Some(i8042_enable_aux_port);
        } else {
            for i in 0..I8042_NUM_MUX_PORTS {
                error = i8042_create_aux_port(i);
                if error != 0 {
                    break '__slate_break_0;
                }
            }
            aux_enable = Some(i8042_enable_mux_ports);
        }
        error = unsafe {
            request_irq(
                i8042_aux_irq as u32,
                Some(i8042_interrupt),
                IRQF_SHARED as u64,
                c"i8042".as_ptr() as *const u8,
                i8042_platform_device as *mut (),
            )
        };
        if error == 0 {
            error = unsafe { aux_enable.unwrap()() };
            if error == 0 {
                unsafe {
                    i8042_aux_irq_registered = true;
                }
                return 0;
            }
            unsafe { free_irq(i8042_aux_irq as u32, i8042_platform_device as *mut ()) };
        }
    }
    i8042_free_aux_ports();
    error
}

fn i8042_setup_kbd() -> i32 {
    let mut error: i32 = 0;
    error = i8042_create_kbd_port();
    if error != 0 {
        return error;
    }
    error = unsafe {
        request_irq(
            i8042_kbd_irq as u32,
            Some(i8042_interrupt),
            IRQF_SHARED as u64,
            c"i8042".as_ptr() as *const u8,
            i8042_platform_device as *mut (),
        )
    };
    if error == 0 {
        error = i8042_enable_kbd_port();
        if error == 0 {
            unsafe {
                i8042_kbd_irq_registered = true;
            }
            return 0;
        }
        unsafe { free_irq(i8042_kbd_irq as u32, i8042_platform_device as *mut ()) };
    }
    i8042_free_kbd_port();
    error
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_kbd_bind_notifier")]
extern "C" fn i8042_kbd_bind_notifier(
    nb: *mut notifier_block,
    action: u64,
    data: *mut (),
) -> i32 {
    let dev: *mut device = data as *mut device;
    let serio: *mut serio = to_serio_port!(dev);
    let port: *mut i8042_port = unsafe { (*serio).port_data as *mut i8042_port };
    if serio != unsafe { i8042_ports.0[I8042_KBD_PORT_NO as usize].serio } {
        return 0;
    }
    match action {
        4 => {
            unsafe {
                (*port).driver_bound = true;
            }
        }
        5 => {
            unsafe {
                (*port).driver_bound = false;
            }
        }
        _ => {}
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_probe")]
extern "C" fn i8042_probe(dev: *mut platform_device) -> i32 {
    let mut error: i32 = 0;
    if (unsafe { i8042_reset }) == I8042_RESET_ALWAYS {
        error = i8042_controller_selftest();
        if error != 0 {
            return error;
        }
    }
    error = i8042_controller_init();
    if error != 0 {
        return error;
    }
    if unsafe { i8042_dritek } {
        i8042_dritek_enable();
    }
    '__slate_break_0: {
        if !unsafe { i8042_noaux } {
            error = i8042_setup_aux();
            if error != 0 && error != ENODEV.wrapping_neg()
                && error != EBUSY.wrapping_neg() {
                break '__slate_break_0;
            }
        }
        if !unsafe { i8042_nokbd } {
            error = i8042_setup_kbd();
            if error != 0 {
                break '__slate_break_0;
            }
        }
        // Ok, everything is ready, let's register all serio ports
        i8042_register_ports();
        return 0;
    }
    i8042_free_aux_ports(); // in case KBD failed but AUX not
    i8042_free_irqs();
    i8042_controller_reset(false);
    error
}

#[unsafe(link_section = ".text.slate_distinct.i8042.i8042_remove")]
extern "C" fn i8042_remove(dev: *mut platform_device) {
    i8042_unregister_ports();
    i8042_free_irqs();
    i8042_controller_reset(false);
}

static mut i8042_driver: platform_driver = {
    let mut __t0: platform_driver = unsafe { core::mem::zeroed() };
    __t0.probe = Some(i8042_probe);
    __t0.remove = Some(i8042_remove);
    __t0.shutdown = Some(i8042_shutdown);
    __t0.driver = {
        let mut __t1: device_driver = unsafe { core::mem::zeroed() };
        __t1.name = c"i8042".as_ptr() as *const u8;
        __t1.pm = core::ptr::addr_of!(i8042_pm_ops.0);
        __t1
    };
    __t0
};

static mut i8042_kbd_bind_notifier_block: notifier_block = {
    let mut __t0: notifier_block = unsafe { core::mem::zeroed() };
    __t0.notifier_call = Some(i8042_kbd_bind_notifier);
    __t0
};

#[unsafe(link_section = ".init.text")]
extern "C" fn i8042_init() -> i32 {
    let mut err: i32 = 0;
    dbg_init!();
    err = i8042_platform_init();
    if err != 0 {
        return if err == ENODEV.wrapping_neg() { 0 } else { err };
    }
    err = i8042_controller_check();
    if err == 0 {
        // Set this before creating the dev to allow i8042_command to work right away
        unsafe {
            i8042_present = true;
        }
        err = platform_driver_register__2!(core::ptr::addr_of_mut!(i8042_driver));
        if err == 0 {
            unsafe {
                i8042_platform_device = platform_device_alloc(
                    c"i8042".as_ptr() as *const u8,
                    -1i32,
                );
            }
            if ::slate_support::opaque_is_null(unsafe { i8042_platform_device }) {
                err = ENOMEM.wrapping_neg();
            } else {
                err = unsafe { platform_device_add(i8042_platform_device) };
                if err == 0 {
                    unsafe {
                        bus_register_notifier(
                            core::ptr::addr_of!(serio_bus),
                            core::ptr::addr_of_mut!(i8042_kbd_bind_notifier_block),
                        )
                    };
                    unsafe {
                        panic_blink = Some(i8042_panic_blink);
                    }
                    return 0;
                }
                unsafe { platform_device_put(i8042_platform_device) };
            }
            unsafe { platform_driver_unregister(core::ptr::addr_of_mut!(i8042_driver)) };
        }
    }
    i8042_platform_exit();
    err
}

#[unsafe(link_section = ".exit.text")]
extern "C" fn i8042_exit() {
    if !unsafe { i8042_present } {
        return;
    }
    unsafe { platform_device_unregister(i8042_platform_device) };
    unsafe { platform_driver_unregister(core::ptr::addr_of_mut!(i8042_driver)) };
    i8042_platform_exit();
    unsafe {
        bus_unregister_notifier(
            core::ptr::addr_of!(serio_bus),
            core::ptr::addr_of_mut!(i8042_kbd_bind_notifier_block),
        )
    };
    unsafe {
        panic_blink = None;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_i8042_init_700: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(i8042_init),
    )
};

#[unsafe(link_section = ".exitcall.exit")]
static mut __exitcall_i8042_exit: Option<unsafe extern "C" fn()> = Some(i8042_exit);

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";
