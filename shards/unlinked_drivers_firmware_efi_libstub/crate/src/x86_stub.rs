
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
//! When building position independent code with GCC using the -fPIC option,
//! (or even the -fPIE one on older versions), it will assume that we are
//! building a dynamic object (either a shared library or an executable) that
//! may have symbol references that can only be resolved at load time. For a
//! variety of reasons (ELF symbol preemption, the CoW footprint of the section
//! that is modified by the loader), this results in all references to symbols
//! with external linkage to go via entries in the Global Offset Table (GOT),
//! which carries absolute addresses which need to be fixed up when the
//! executable image is loaded at an offset which is different from its link
//! time offset.
//!
//! Fortunately, there is a way to inform the compiler that such symbol
//! references will be satisfied at link time rather than at load time, by
//! giving them 'hidden' visibility.
//! SPDX-License-Identifier: GPL-2.0-only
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
//! kcsan_check_read - check regular read access for races
//!
//! @ptr: address of access
//! @size: size of access
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! This counts to 15. Any more, it will return 16th argument.
//! Operation not permitted
//! This error code is special: arch syscall entry code will return
//! -ENOSYS if users try to call a syscall that doesn't exist.  To keep
//! failures of syscalls that really do exist distinguishable from
//! failures due to attempts to use a nonexistent syscall, syscall
//! implementations should refrain from returning -ENOSYS.
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
//! restart by calling sys_restart_syscall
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
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! strscpy - Copy a C-string into a sized buffer
//! @dst: Where to copy the string to
//! @src: Where to copy the string from
//! @...: Size of destination buffer (optional)
//!
//! Copy the source string @src, or as much of it as fits, into the
//! destination @dst buffer. The behavior is undefined if the string
//! buffers overlap. The destination @dst buffer is always NUL terminated,
//! unless it's zero-sized.
//!
//! The size argument @... is only required when @dst is not an array, or
//! when the copy needs to be smaller than sizeof(@dst).
//!
//! Preferred to strncpy() since it always returns a valid string, and
//! doesn't unnecessarily force the tail of the destination buffer to be
//! zero padded. If padding is desired please use strscpy_pad().
//!
//! Returns the number of characters copied in @dst (not including the
//! trailing %NUL) or -E2BIG if @size is 0 or the copy from @src was
//! truncated.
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
//! Parameters used to convert the timespec values:
//! AUX clock support. AUXiliary clocks are dynamically configured by
//! enabling a clock ID. These clock can be steered independently of the
//! core timekeeper. The kernel can support up to 8 auxiliary clocks, but
//! the actual limit depends on eventual architecture constraints vs. VDSO.
//! Internal kernel timer frequency
//! Sign Flag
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
//! __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
//! the symbol table so that objtool can reference it when it generates the
//! .static_call_sites section.
//! inhibit tail-call optimization
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! warning conditions
//! Generate a mask for the specified type @t. Additional checks are made to
//! guarantee the value returned fits in that type, relying on
//! -Wshift-count-overflow compiler check to detect incompatible arguments.
//! For example, all these create build errors or warnings:
//!
//! - GENMASK(15, 20): wrong argument order
//! - GENMASK(72, 15): doesn't fit unsigned long
//! - GENMASK_U32(33, 15): doesn't fit in a u32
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
//! Needs two entries
//! The size of each LDT entry.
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
//! 4th level page in 5-level paging case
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
//! sizeof(unsigned long) coming from an extra "long" at the end of the
//! iobitmap. The limit is inclusive, i.e. the last valid byte.
//! This is the default CPU features testing macro to use in code.
//!
//! It is for detection of features which need kernel infrastructure to be
//! used.  It may *not* directly test the CPU itself.  Use the cpu_has() family
//! if you want true runtime testing of CPU features, like in hypervisor code
//! where you are supporting a possible guest feature where host support for it
//! is not relevant.
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! signal pending
//! uses I/O bitmap
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
//! New user namespace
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
//! Dependency order vs. p above.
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
//! Uprobes on this MM assume 32-bit code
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
//! We encode errnos in the xas->xa_node.  If an error has happened, we need to
//! drop the lock to fix it, and once we've done so the xa_state is invalid.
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
//! Kernel FPU states to initialize in kernel_fpu_begin_mask()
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
//! current_cred - Access the current task's subjective credentials
//!
//! Access the subjective credentials of the current task.  RCU-safe,
//! since nobody else can modify it.
//! group exit in progress
//! sb->s_flags.  Note that these mirror the equivalent MS_* flags where
//! represented in both.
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
//! 192 bytes
//! Keep unconverted code working
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! vfs{g,u}ids are created from k{g,u}ids.
//! We don't allow them to be created from regular {u,g}id.
//! kmem_cache_alloc and friends return pointers aligned to ARCH_SLAB_MINALIGN.
//! kmalloc and friends return pointers aligned to both ARCH_KMALLOC_MINALIGN
//! and ARCH_SLAB_MINALIGN, but here we only assume the former alignment.
//! per-IO O_SYNC
//! File supports atomic writes
//! The IDR API does not expose the tagging functionality of the radix tree
//! to users.  Use tag 0 to track whether a node has free space below it.
//! number of env pointers
//! Generate SD flag indexes
//! Resource type
//! Desired design of maximum size and alignment (see RFC2553)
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
//! Only touch one cacheline for common rbtree-for-core-layout case.
//! These are specified by iBCS2
//! Epoll event masks
//! See the comment in asm-generic/io.h about ioremap_np().
//! Number of standard BARs
//! Number of reset methods used in pci_reset_fn_methods array in pci.c
//! Must be a compile-time constant, so implement it as a macro
//! Despite the naming, these are FLAGS not bits.
//! These macros should be used after a dma_map_sg call has been done
//! to get bus addresses of each of the SG entries and their lengths.
//! You should only work with the number of sg entries dma_map_sg
//! returns, or alternatively stop on the first sg_dma_len(sg) which
//! is 0.
//! DMA_ATTR_WRITE_COMBINE: Specifies that writes to the mapping may be
//! buffered to improve performance.
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! define the enumeration of all cgroup subsystems
//! To avoid confusing the compiler (and generating warnings) with code
//! that attempts to access what would be a 0-element array (i.e. sized
//! to a potentially empty array when CGROUP_SUBSYS_COUNT == 0), this
//! constant expression can be added.
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! 31 pointers + header align the folio_batch structure to a power of two
//! If we can't allocate a page to make a big batch of page pointers
//! to work on, then just handle a few from the on-stack structure.
//! INVLPGB can be targeted by virtual address, PCID, ASID, or any combination
//! of the three. For example:
//! - FLAG_VA | FLAG_INCLUDE_GLOBAL: invalidate all TLB entries at the address
//! - FLAG_PCID:			    invalidate all TLB entries matching the PCID
//!
//! The first is used to invalidate (kernel) mappings at a particular
//! address across all processes.
//!
//! The latter invalidates all TLB entries matching a PCID.
//! If more than 16 keys are ever supported, a thorough audit
//! will be necessary to ensure that the types that store key
//! numbers and masks have sufficient capacity.
//! Currently, the max observed size in the kernel code is
//! JUMP_LABEL_NOP_SIZE/RELATIVEJUMP_SIZE, which are 5.
//! Raise it if needed.
//! When a tracepoint is used, it's name is added to the __tracepoint_check
//! section. This section is only used at build time to make sure all
//! defined tracepoints are used. It is discarded after the build.
//! Set global bits for all 4 regs
//! Define bits that are always set to 1 in DR7, only bit 10 is
//! architecturally reserved to '1'.
//!
//! This is also the init/reset value for DR7.
//! Replace with "lkgs %di" once binutils support LKGS instruction
//! Macro to enforce the same ordering and stack sizes
//! Init a new mm.  Used on mm copies, like at fork()
//! and on mm's that are brand-new, like at execve().
//! number of edd_info structs starting at EDDBUF
//! Legacy last prefixes
//! REX2 M0
//! SNP Page State Change NAE event
//!   The VMGEXIT_PSC_MAX_ENTRY determines the size of the PSC structure, which
//!   is a local stack variable in set_pages_state(). Do not increase this value
//!   without evaluating the impact to stack usage.
//!
//!   Use VMGEXIT_PSC_MAX_COUNT in cases where the actual GHCB-defined max value
//!   is needed, such as when processing GHCB requests on the hypervisor side.
//! Architectural interrupt line count.
//! All input flush parameters should be in single page. The max flush
//! count is equal with how many entries of union hv_gpa_page_range can
//! be populated into the input parameter page.
//! HV_SPA_PAGE_RANGE_ADDITIONAL_PAGES_BITS
//! NOTE: Should use hv_input_set_partition_property_ex_header to compute this
//! size, but hv_input_get_partition_property_ex is identical so it suffices
//! For AVIC, the max index allowed for physical APIC ID table is 0xfe (254), as
//! 0xff is a broadcast to all CPUs, i.e. can't be targeted individually.
//! SNP CPUID table, as defined by the SNP Firmware ABI, Revision 0.9,
//! Section 8.14.2.6. Also noted there is the SNP firmware-enforced limit
//! of 64 entries per CPUID table.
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
// Mark a position in code as unreachable.  This can be used to
// suppress control flow warnings after asm blocks that transfer
// control elsewhere.
// Make the optimizer believe the variable can be manipulated arbitrarily.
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
// __TRAILING_OVERLAP() - Overlap a flexible-array member with trailing
// 			  members.
//
// Creates a union between a flexible-array member (FAM) in a struct and a set
// of additional members that would otherwise follow it.
//
// Beware that, as this helper encloses TYPE NAME and MEMBERS in the same
// union, designated initializers for MEMBERS may overwrite portions
// previously initialized through NAME.
//
// For example::
//
// 	struct flex {
// 		size_t count;
// 		u8 fam[];
// 	};
//
// 	struct composite {
// 		...
// 		__TRAILING_OVERLAP(struct flex, flex, fam, __packed,
// 			u8 data;
// 		);
// 	} __packed;
//
// 	static struct composite comp = {
// 		.flex = {
// 			.count = 1,
// 		},
// 		.data = 2,
// 	};
//
// In the example above, .flex and .data initialize different views of the same
// union storage. Since .data is initialized last, it _may_ overwrite portions
// previously initialized through .flex, leading to .flex.count being zeroed
// out.
//
// A couple of alternatives are shown below.
//
// a) Initialize only one view of the overlapped storage and assign the rest
//    at runtime::
//
// 	static struct composite comp = {
// 		.flex = {
// 			.count = 1,
// 		},
// 	};
//
// 	static void foo(void)
// 	{
// 		comp.data = 2;
// 		...
// 	}
//
// b) Alternatively, replace designated initializers with runtime assignments::
//
// 	static void foo(void)
// 	{
// 		struct composite comp;
//
// 		comp.flex.count = 1;
// 		comp.data = 2;
// 		...
// 	}
//
// Compiler Explorer test code: https://godbolt.org/z/voM4E36dT
//
// For another example of the above see commit 5e54510a9389 ("acpi: nfit:
// intel: avoid multiple -Wflex-array-member-not-at-end warnings")
//
// Link: https://git.kernel.org/linus/5e54510a9389caa9
//
// @TYPE: Flexible structure type name, including "struct" keyword.
// @NAME: Name for a variable to define.
// @FAM: The flexible-array member within @TYPE
// @ATTRS: Any struct attributes (usually empty)
// @MEMBERS: Trailing overlapping members.
// generic data direction definitions
// The type of an index into the pagecache.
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
// Compile time check that field has an expected offset
// Concatenate two parameters, but allow them to be expanded beforehand.
// No such file or directory
// I/O error
// No such device or address
// Argument list too long
// Try again
// Out of memory
// Bad address
// Device or resource busy
// No such device
// Invalid argument
// Not a typewriter
// Text file busy
// No space left on device
// Math result not representable
// Invalid system call number
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
// IS_ERR_VALUE - Detect an error pointer.
// @x: The pointer to check.
//
// Like IS_ERR(), but does not generate a compiler warning if result is unused.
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
// objtool annotation to ignore the alternatives and only consider the original
// instruction(s).
// This should be used to refer to an instruction that is considered
// terminating, like a noreturn CALL or UD2 when we know they are not -- eg
// WARN using UD2.
// Annotate a special section entry.  This emables livepatch module generation
// to find and extract individual special section entries as needed.
// reg := -EIO
// reg := -EIO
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
// Overflow Flag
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
// Needs two entries
// Number of entries in the GDT table:
// Bit size and mask of CPU number stored in the per CPU data (and TSC_AUX)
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "sse"
// "rdtscp" RDTSCP
// "rep_good" REP microcode works well
// "popcnt" POPCNT instruction
// "hypervisor" Running on a hypervisor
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
// Like MOV_GS except MSR_KERNEL_GS_BASE = GS.base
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
// Atomic operations are already serializing on x86
// __ffs - find first set bit in word
// @word: The word to search
//
// Undefined if no bit exists, so code should check against 0 first.
// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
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
// 3rd level page
// PMD_SHIFT determines the size of the area a middle-level
// page table can map
// entries per page directory level
// We borrow bit 3 to remember PG_anon_exclusive.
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
// ZONE_MOVABLE allowed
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
// max_t - return maximum of two values, using the specified type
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
// 32-bit address space on 64 bits
// SCHED_ISO: reserved but not implemented yet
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
// Per process flags
// I'm a virtual CPU
// I am an IDLE thread
// Allocating memory to free memory. See memalloc_noreclaim_save()
// Kernel thread cloned from userspace thread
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
// Same as rb_first(), but O(1)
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
// Tracks mm_cpumask
// Opaque type representing current mm_struct flag state. Must be accessed via
// mm_flags_xxx() helper functions.
// Clear the access bit
// Clear the dirty bit
// MMF_HAS_PINNED: Whether this mm has pinned any pages.  This can be either
// replaced in the future by mm.pinned_vm when it becomes stable, or grow into
// a counter on its own. We're aggresive on this bit for now: even if the
// pinned pages were unpinned later on, we'll still keep this bit set for the
// lifecycle of this mm, just for simplicity.
// FOLL_PIN has run, never cleared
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
// 387 state will be initialized
// MXCSR will be initialized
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
// Mount read-only
// Update the on-disk [acm]times lazily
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
// Allow a vfs{g,u}id to be used as a k{g,u}id where we want to compare
// whether the mapped value is identical to value of a k{g,u}id.
// SLUB directly allocates requests fitting in to an order-1 page
// (PAGE_SIZE*2).  Larger requests are passed to the page allocator.
// Maximum size for which we actually use a slab cache
// Define gfp bits that should not be set for KMALLOC_NORMAL.
// per-IO, return -EAGAIN if operation would block
// per-IO O_APPEND
// per-IO negation of O_APPEND
// Atomic Write
// buffered IO that drops the cache after reading or writing data
// mask of flags supported by the kernel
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
// non-RWF related bits - start at 16
// XArray tags, for tagging dirty and writeback pages in the pagecache.
// Get bit address from inode->i_state to use with wait_var_event()
// infrastructre.
// Multigrain timestamps
//
// Conditionally use fine-grained ctime and mtime timestamps when there
// are users actively observing them via getattr. The primary use-case
// for this is NFS clients that use the ctime to distinguish between
// different states of the file, and that are often fooled by multiple
// operations that occur in the same coarse-grained timer tick.
// File system supports uncached read/write buffered IO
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
// Set the IDR flag and the IDR_FREE tag
// buffer for the variables
// Generate SD flag bits
// PCI/ISA I/O ports
// Resource extended types
// Userland may not map this resource
// No address assigned yet
// Implementation specific max size
// The rest seem to be more-or-less nonstandard. Check them!
// Device/Port type
// Root Port
// Link Control
// Root Control
// Link Control 2
// The PCI interface treats multi-function devices as independent
// devices.  The slot/function address of each device is encoded
// in a single byte as follows:
//
// 	7:3 = slot
// 	2:0 = function
//
// PCI_DEVFN(), PCI_SLOT(), and PCI_FUNC() are defined in uapi/linux/pci.h.
// In the interest of not exposing interfaces to user-space unnecessarily,
// the following kernel-only defines are being added here.
// Error values that may be returned by PCI functions
// Allow INTx interrupts
// Allow MSI interrupts
// Allow MSI-X interrupts
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Bits set in the VMA until the stack is in its final location
// VMA basic access permission flags
// These flags can be updated atomically via VMA/mmap read lock.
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
// We overload the LSB of the page pointer to indicate whether it's
// a valid sg entry, or whether it points to the start of a new scatterlist.
// Those low bits are there for everyone! (thanks mason :-)
// These helpers provide future and backwards compatibility
// for accessing popular PCI BAR info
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
// The implied mode when all bits are clear:
// Make sure the alignment of the structure in the __tracepoints section will
// not add unwanted padding between the beginning of the section and the
// structure. Force alignment to the same alignment as the section start.
//
// When lockdep is enabled, we make sure to always test if RCU is
// "watching" regardless if the tracepoint is enabled or not. Tracepoints
// require RCU to be active, and it should always warn at the tracepoint
// site if it is not watching, as it will need to be active when the
// tracepoint is enabled.
// These special macros can be used to get or set a debugging register
// 0x66
//
// LPFX1
// 0x67
// x86-64 REX prefix
// 0x4X
// AVX VEX prefixes
// 2-bytes VEX prefix
// 3-bytes VEX prefix
// EVEX prefix
// x86-64 REX2 prefix
// 0xD5
// AMD XOP prefix
// 0x8F
// Escape opcodes
// Group opcodes (1-16)
// Immediates
// VEX bit flags
// VEX3 Byte2
// VEX bit fields
// EVEX Byte1
// VEX3 Byte1
// VEX2.M always 1
// VEX3 Byte2, VEX2 Byte1
// XOP Byte2
// XOP Byte3
// for KVM_GET_LAPIC and KVM_SET_LAPIC
// Define the number of synthetic interrupt sources.
// Define the number of synthetic timers
// HvCallModifySparseGpaPageHostVisibility hypercall
// Data structures for HVCALL_MMIO_READ and HVCALL_MMIO_WRITE
// linux side we create long version of flags to use long bit ops on flags
// The maximum array size of HV_GENERIC_SET (vp_set) buffer
// partition id
// vp index
// For x2AVIC, the max index allowed for physical APIC ID table is 0x1ff (511).
// With X86_FEATURE_X2AVIC_EXT, the max index is increased to 0xfff (4095).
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
/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__2 {
    () => {
        ((core::mem::size_of::<[[i8; 15]; 8]>() as u64)
                / (core::mem::size_of::<[i8; 15]>() as u64))
            .wrapping_add(__must_be_array__5!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__3 {
    () => {
        ((core::mem::size_of::<[boot_e820_entry; 128]>() as u64)
                / (core::mem::size_of::<boot_e820_entry>() as u64))
            .wrapping_add(__must_be_array__10!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__4 {
    () => {
        ((core::mem::size_of::<[boot_e820_entry; 128]>() as u64)
                / (core::mem::size_of::<boot_e820_entry>() as u64))
            .wrapping_add(__must_be_array__2!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__5 {
    () => {
        ((core::mem::size_of::<[boot_e820_entry; 128]>() as u64)
                / (core::mem::size_of::<boot_e820_entry>() as u64))
            .wrapping_add(__must_be_array__6!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__6 {
    () => {
        ((core::mem::size_of::<[boot_e820_entry; 128]>() as u64)
                / (core::mem::size_of::<boot_e820_entry>() as u64))
            .wrapping_add(__must_be_array__4!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__7 {
    () => {
        ((core::mem::size_of::<[boot_e820_entry; 128]>() as u64)
                / (core::mem::size_of::<boot_e820_entry>() as u64))
            .wrapping_add(__must_be_array__14!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__11 {
    () => {
        ((core::mem::size_of::<[[i8; 14]; 3]>() as u64)
                / (core::mem::size_of::<[i8; 14]>() as u64))
            .wrapping_add(__must_be_array__9!() as u64)
    };
}

macro_rules! BIT_ULL {
    ($nr:expr) => {
        ULL!() << $nr
    };
}

const CONFIG_PHYSICAL_ALIGN: i32 = 0x200000i32;

const EFI_2_00_SYSTEM_TABLE_REVISION: i32 = 2i32 << 16i32 | 0o0;

const EFI_BUFFER_TOO_SMALL: u64 = 5 | 1u64 << 64i32 - 1i32;

const EFI_DXE_SERVICES_TABLE_SIGNATURE: u64 = 0x565245535f455844u64;

const EFI_INVALID_PARAMETER: u64 = 2 | 1u64 << 64i32 - 1i32;

const EFI_LOADER_CODE: i32 = 1i32;

const EFI_LOADER_DATA: i32 = 2i32;

const EFI_LOAD_ERROR: u64 = 1 | 1u64 << 64i32 - 1i32;

const EFI_LOCATE_BY_PROTOCOL: i32 = 2i32;

/// read-only
macro_rules! EFI_MEMORY_RO {
    () => {
        BIT_ULL!(17i32)
    };
}

/// soft reserved
macro_rules! EFI_MEMORY_SP {
    () => {
        BIT_ULL!(18i32)
    };
}

/// write-back
macro_rules! EFI_MEMORY_WB {
    () => {
        BIT_ULL!(3i32)
    };
}

/// execute-protect
macro_rules! EFI_MEMORY_XP {
    () => {
        BIT_ULL!(14i32)
    };
}

const EFI_MMAP_NR_SLACK_SLOTS: i32 = 32i32;

const EFI_OUT_OF_RESOURCES: u64 = 9 | 1u64 << 64i32 - 1i32;

const EFI_PAGE_SIZE: u64 = 1u64 << 12i32;

const EFI_SUCCESS: i32 = 0i32;

const EFI_SYSTEM_TABLE_SIGNATURE: u64 = 0x5453595320494249u64;

const EFI_UNSUPPORTED: u64 = 3 | 1u64 << 64i32 - 1i32;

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

/// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
/// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
/// autoconf.h.
macro_rules! IS_MODULE {
    () => {
        __is_defined!()
    };
}

const KASLR_FLAG: i32 = 1i32 << 1i32;

const KERNEL_IMAGE_SIZE: i32 = 1024i32 * 1024i32 * 1024i32;

/// Physical address where kernel should be loaded.
macro_rules! LOAD_PHYSICAL_ADDR {
    () => {
        __ALIGN_KERNEL_MASK__2!(0x1000000i32, 0x200000i32 - 1i32)
    };
}

const PAGE_SHIFT: i32 = 12i32;

macro_rules! PAGE_SIZE {
    () => {
        _AC!() << 12i32
    };
}

const PARAM_SIZE: i32 = 4096i32;

const PCI_DEVICE_ID: i32 = 0x02i32;

const PCI_VENDOR_ID: i32 = 0x00i32;

const SETUP_APPLE_PROPERTIES: i32 = 5i32;

const SETUP_E820_EXT: i32 = 1i32;

const SETUP_PCI: i32 = 3i32;

const SZ_16M: i32 = 0x01000000i32;

macro_rules! ULL {
    () => {
        _ULL!()
    };
}

const ULONG_MAX: u64 = !0u64;

const XLF_MEM_ENCRYPTION: i32 = 1i32 << 7i32;

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _ULL {
    () => {
        _AC!()
    };
}

macro_rules! __AC {
    () => {
        1u64
    };
}

macro_rules! __ALIGN_KERNEL_MASK__2 {
    ($x:expr, $mask:expr) => {
        ($x) + $mask & !$mask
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

macro_rules! __efi_nargs___4 {
    () => {
        5i32
    };
}

macro_rules! __efi_nargs_ {
    () => {
        4i32
    };
}

macro_rules! __efi_nargs___7 {
    () => {
        7i32
    };
}

macro_rules! __efi_nargs___2 {
    () => {
        6i32
    };
}

macro_rules! __efi_nargs___6 {
    () => {
        8i32
    };
}

macro_rules! __efi_nargs___3 {
    () => {
        2i32
    };
}

macro_rules! __efi_nargs__2 {
    () => {
        __efi_nargs___2!()
    };
}

macro_rules! __efi_nargs {
    () => {
        __efi_nargs_!()
    };
}

macro_rules! __efi_nargs__4 {
    () => {
        __efi_nargs___4!()
    };
}

macro_rules! __efi_nargs__6 {
    () => {
        __efi_nargs___6!()
    };
}

macro_rules! __efi_nargs__3 {
    () => {
        __efi_nargs___3!()
    };
}

macro_rules! __efi_nargs__8 {
    () => {
        __efi_nargs___7!()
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
                .offset(((($x) as u8) as i32) as isize)
        }
    };
}

macro_rules! __must_be_array__2 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_650>() as i32
    };
}

macro_rules! __must_be_array__4 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_668>() as i32
    };
}

macro_rules! __must_be_array__5 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_328>() as i32
    };
}

macro_rules! __must_be_array__6 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_669>() as i32
    };
}

macro_rules! __must_be_array__9 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_823>() as i32
    };
}

macro_rules! __must_be_array__10 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_717>() as i32
    };
}

macro_rules! __must_be_array__14 {
    () => {
        core::mem::size_of::<__SlateRecord_x86_stub_c_716>() as i32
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
            2 + (__is_nonneg!($ux) as i32)
        } else {
            1 + 2 * ((((const { core::mem::size_of::<u64>() }) as u64) < 4) as i32)
        }
    };
}

macro_rules! __types_ok {
    ($ux:expr, $uy:expr) => {
        __sign_use!($ux) & __sign_use!($uy)
    };
}

macro_rules! barrier_before_unreachable {
    () => {};
}

macro_rules! efi_get_handle_at {
    ($array:expr, $idx:expr) => {
        unsafe {
            if efi_is_native() {
                *$array.offset(($idx) as isize)
            } else {
                (*(($array) as *mut u32).offset(($idx) as isize) as u64) as *mut ()
            }
        }
    };
}

macro_rules! efi_get_smbios_string {
    ($__record:expr, $__field:ident) => {
        {
            let mut __v: *const u8;
            let __rec: *const efi_smbios_type1_record = $__record;
            __v = unsafe {
                __efi_get_smbios_string(
                    core::ptr::addr_of!((*__rec).header),
                    core::ptr::addr_of!((*__rec).$__field),
                )
            };
            __v
        }
    };
}

/// efi_memdesc_ptr - get the n-th EFI memmap descriptor
/// @map: the start of efi memmap
/// @desc_size: the size of space for each EFI memmap descriptor
/// @n: the index of efi memmap descriptor
///
/// EFI boot service provides the GetMemoryMap() function to get a copy of the
/// current memory map which is an array of memory descriptors, each of
/// which describes a contiguous block of memory. It also gets the size of the
/// map, and the size of each descriptor, etc.
///
/// Note that per section 6.2 of UEFI Spec 2.6 Errata A, the returned size of
/// each descriptor might not be equal to sizeof(efi_memory_memdesc_t),
/// since efi_memory_memdesc_t may be extended in the future. Thus the OS
/// MUST use the returned size of the descriptor to find the start of each
/// efi_memory_memdesc_t in the memory map array. This should only be used
/// during bootup since for_each_efi_memory_desc_xxx() is available after the
/// kernel initializes the EFI subsystem to set up struct efi_memory_map.
macro_rules! efi_memdesc_ptr__2 {
    ($map:expr, $desc_size:expr, $n:expr) => {
        unsafe {
            (((($map) as *mut ()) as *const u8)
                .add((($n) as u32).wrapping_mul($desc_size) as usize) as *mut ())
                as *mut __SlateRecord_efi_h_139
        }
    };
}

macro_rules! efi_mixed_table_attr {
    ($inst:expr, $attr:ident) => {
        unsafe { (*$inst).mixed_mode.$attr as u64 }
    };
}

macro_rules! efi_mixed_table_attr__3 {
    ($inst:expr, $attr:ident) => {
        unsafe { ((*$inst).mixed_mode.$attr as u64) as *mut () }
    };
}

macro_rules! efi_table_attr__2 {
    ($inst:expr, $attr:ident) => {
        if efi_is_native() {
            unsafe { (*$inst).__slate_anon_0.$attr }
        } else {
            efi_mixed_table_attr__3!($inst, $attr)
        }
    };
}

macro_rules! efi_table_attr__4 {
    ($inst:expr, $attr:ident) => {
        if efi_is_native() {
            unsafe { (*$inst).__slate_anon_0.$attr }
        } else {
            efi_mixed_table_attr!($inst, $attr)
        }
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (-1i32 as u64) < (1i32 as u64)
    };
}

/// Note: isspace() must return false for %NUL-terminator
macro_rules! isspace {
    ($c:expr) => {
        (__ismask!($c) as i32) & 0x20 != 0
    };
}

/// lower_32_bits - return bits 0-31 of a number
/// @n: the number we're accessing
macro_rules! lower_32_bits {
    ($n:expr) => {
        (($n) & 0xffffffff) as u32
    };
}

/// rounddown - round down to next specified multiple
/// @x: the value to round
/// @y: multiple to round down to
///
/// Rounds @x down to next multiple of @y. If @y will always be a power
/// of 2, consider using the faster round_down().
macro_rules! rounddown {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let __x: u64 = $x;
            __v = __x.wrapping_sub(__x % $y);
            __v
        }
    };
}

/// roundup - round up to the next specified multiple
/// @x: the value to up
/// @y: multiple to round up to
///
/// Rounds @x up to next multiple of @y. If @y will always be a power
/// of 2, consider using the faster round_up().
macro_rules! roundup {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let __y: u64 = $y;
            __v = ($x.wrapping_add(__y.wrapping_sub(1)) / __y).wrapping_mul(__y);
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

/// upper_32_bits - return bits 32-63 of a number
/// @n: the number we're accessing
///
/// A basic shift-right of a 64- or 32-bit quantity.  Use this to suppress
/// the "right shift count >= width of type" warning when that quantity is
/// 32-bits.
macro_rules! upper_32_bits {
    ($n:expr) => {
        (($n) >> 16i32 >> 16i32) as u32
    };
}

unsafe extern "C" {
    static _ctype: [u8; 0];
    static mut efi: efi;
    static efi_is64: bool;
    static mut ist_info: ist_info;
    static mut boot_params: boot_params;
    static mut output_len: u32;
    static kernel_text_size: u64;
    static kernel_inittext_offset: u64;
    static kernel_inittext_size: u64;
    static kernel_total_size: u64;
    static mut boot_params_ptr: *mut boot_params;
    static mut efi_nokaslr: bool;
    static mut efi_mem_encrypt: i32;
    static mut _bss: [i8; 0];
    static mut _ebss: [i8; 0];
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn strcmp(arg0: *const i8, arg1: *const i8) -> i32;
    fn strstr(arg0: *const i8, arg1: *const i8) -> *mut i8;
    fn kaslr_get_random_long(arg0: *const i8) -> u64;
    fn __efi_soft_reserve_enabled() -> bool;
    fn __efi64_thunk(arg0: u32, ...) -> u64;
    fn decompress_kernel(
        arg0: *mut u8,
        arg1: u64,
        arg2: Option<unsafe extern "C" fn(*mut i8)>,
    ) -> u64;
    fn efi_exit_boot_services(
        arg0: *mut (),
        arg1: *mut (),
        arg2: Option<unsafe extern "C" fn(*mut efi_boot_memmap, *mut ()) -> u64>,
    ) -> u64;
    fn efi_get_random_bytes(arg0: u64, arg1: *mut u8) -> u64;
    fn efi_random_alloc(
        arg0: u64,
        arg1: u64,
        arg2: *mut u64,
        arg3: u64,
        arg4: i32,
        arg5: u64,
        arg6: u64,
    ) -> u64;
    fn efi_random_get_seed() -> u64;
    fn get_efi_config_table(arg0: __SlateRecord_uuid_h_15) -> *mut ();
    fn efi_printk(arg0: *const i8, ...) -> i32;
    fn efi_free(arg0: u64, arg1: u64);
    fn __compiletime_assert_769();
    fn efi_convert_cmdline(arg0: *mut __SlateRecord_efistub_h_611) -> *mut i8;
    fn efi_get_memory_map(arg0: *mut *mut efi_boot_memmap, arg1: bool) -> u64;
    fn efi_allocate_pages(arg0: u64, arg1: *mut u64, arg2: u64) -> u64;
    fn efi_parse_options(arg0: *const i8) -> u64;
    fn efi_setup_graphics(arg0: *mut screen_info, arg1: *mut edid_info) -> u64;
    fn efi_load_initrd(
        arg0: *mut __SlateRecord_efistub_h_611,
        arg1: u64,
        arg2: u64,
        arg3: *mut *const linux_efi_initrd,
    ) -> u64;
    fn efi_get_secureboot() -> u32;
    fn efi_retrieve_eventlog();
    fn efi_get_smbios_record(arg0: u8) -> *const efi_smbios_record;
    fn __efi_get_smbios_string(
        arg0: *const efi_smbios_record,
        arg1: *const u8,
    ) -> *const u8;
    fn allocate_unaccepted_bitmap(arg0: u32, arg1: *mut efi_boot_memmap) -> u64;
    fn process_unaccepted_memory(arg0: u64, arg1: u64);
    fn efi_setup_5level_paging() -> u64;
    fn efi_5level_switch();
    fn __compiletime_assert_772();
    fn __compiletime_assert_775();
    fn __compiletime_assert_778();
    fn __compiletime_assert_781();
    fn __compiletime_assert_784();
    fn __compiletime_assert_787();
    fn __compiletime_assert_790();
    fn __compiletime_assert_793();
    fn __compiletime_assert_796();
    fn __compiletime_assert_799();
    fn __compiletime_assert_802();
    fn __compiletime_assert_805();
    fn __compiletime_assert_808();
    fn __compiletime_assert_811();
    fn __compiletime_assert_814();
    fn __compiletime_assert_819();
    fn __compiletime_assert_822();
    fn __compiletime_assert_823();
    fn __compiletime_assert_826();
    fn __compiletime_assert_829();
    fn __compiletime_assert_832();
    fn __compiletime_assert_835();
    fn __compiletime_assert_838();
    fn __compiletime_assert_841();
    fn __builtin_unreachable();
    fn __compiletime_assert_846();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
}

#[inline(always)]
fn __must_check_fn(val: *const ()) -> *const () {
    val
}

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
// The following macros are non-atomic versions of their non-underscored
// counterparts.
// Check that the bitops prototypes are sane
fn ror64(word: u64, shift: u32) -> u64 {
    word >> (shift & 63) | word << (shift.wrapping_neg() & 63)
}

fn rol32(word: u32, shift: u32) -> u32 {
    word << (shift & 31) | word >> (shift.wrapping_neg() & 31)
}

// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uuid_h_15 {
    b: [u8; 16],
}

// The length of a UUID string ("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
// not including trailing NUL.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_85 {
    signature: u64,
    revision: u32,
    headersize: u32,
    crc32: u32,
    reserved: u32,
}

// Memory types:
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_139 {
    r#type: u32,
    pad: u32,
    phys_addr: u64,
    virt_addr: u64,
    num_pages: u64,
    attribute: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_148 {
    guid: __SlateRecord_uuid_h_15,
    headersize: u32,
    flags: u32,
    imagesize: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_231 {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    pad1: u8,
    nanosecond: u32,
    timezone: i16,
    daylight: u8,
    pad2: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_245 {
    resolution: u32,
    accuracy: u32,
    sets_to_zero: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_266 {
    hdr: __SlateRecord_efi_h_85,
    get_time: u32,
    set_time: u32,
    get_wakeup_time: u32,
    set_wakeup_time: u32,
    set_virtual_address_map: u32,
    convert_pointer: u32,
    get_variable: u32,
    get_next_variable: u32,
    set_variable: u32,
    get_next_high_mono_count: u32,
    reset_system: u32,
    update_capsule: u32,
    query_capsule_caps: u32,
    query_variable_info: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_efi_h_318 {
    __slate_anon_0: __SlateRecord_efi_h_319,
    mixed_mode: __SlateRecord_efi_h_266,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_319 {
    hdr: __SlateRecord_efi_h_85,
    get_time: Option<unsafe extern "win64" fn(*mut __SlateRecord_efi_h_231, *mut __SlateRecord_efi_h_245) -> u64>,
    set_time: Option<unsafe extern "win64" fn(*mut __SlateRecord_efi_h_231) -> u64>,
    get_wakeup_time: Option<unsafe extern "win64" fn(*mut u8, *mut u8, *mut __SlateRecord_efi_h_231) -> u64>,
    set_wakeup_time: Option<unsafe extern "win64" fn(u8, *mut __SlateRecord_efi_h_231) -> u64>,
    set_virtual_address_map: Option<unsafe extern "win64" fn(u64, u64, u32, *mut __SlateRecord_efi_h_139) -> u64>,
    convert_pointer: *mut (),
    get_variable: Option<unsafe extern "win64" fn(*mut u16, *mut __SlateRecord_uuid_h_15, *mut u32, *mut u64, *mut ()) -> u64>,
    get_next_variable: Option<unsafe extern "win64" fn(*mut u64, *mut u16, *mut __SlateRecord_uuid_h_15) -> u64>,
    set_variable: Option<unsafe extern "win64" fn(*mut u16, *mut __SlateRecord_uuid_h_15, u32, u64, *mut ()) -> u64>,
    get_next_high_mono_count: Option<unsafe extern "win64" fn(*mut u32) -> u64>,
    reset_system: Option<unsafe extern "win64" fn(i32, u64, u64, *mut u16)>,
    update_capsule: Option<unsafe extern "win64" fn(*mut *mut __SlateRecord_efi_h_148, u64, u64) -> u64>,
    query_capsule_caps: Option<unsafe extern "win64" fn(*mut *mut __SlateRecord_efi_h_148, u64, *mut u64, *mut i32) -> u64>,
    query_variable_info: Option<unsafe extern "win64" fn(u32, *mut u64, *mut u64, *mut u64) -> u64>,
}

// OVMF protocol GUIDs
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_499 {
    hdr: __SlateRecord_efi_h_85,
    fw_vendor: u32,
    fw_revision: u32,
    con_in_handle: u32,
    con_in: u32,
    con_out_handle: u32,
    con_out: u32,
    stderr_handle: u32,
    stderr: u32,
    runtime: u32,
    boottime: u32,
    nr_tables: u32,
    tables: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_efi_h_518 {
    __slate_anon_0: __SlateRecord_efi_h_519,
    mixed_mode: __SlateRecord_efi_h_499,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_boot_memmap {
    map_size: u64,
    desc_size: u64,
    desc_ver: u32,
    map_key: u64,
    buff_size: u64,
    map: [__SlateRecord_efi_h_139; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_memory_map {
    phys_map: u64,
    map: *mut (),
    map_end: *mut (),
    nr_map: i32,
    desc_version: u64,
    desc_size: u64,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efi_h_519 {
    hdr: __SlateRecord_efi_h_85,
    fw_vendor: u64,
    fw_revision: u32,
    con_in_handle: u64,
    con_in: *mut efi_simple_text_input_protocol,
    con_out_handle: u64,
    con_out: *mut efi_simple_text_output_protocol,
    stderr_handle: u64,
    stderr: u64,
    runtime: *mut __SlateRecord_efi_h_318,
    boottime: *mut efi_boot_services,
    nr_tables: u64,
    tables: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi {
    runtime: *const __SlateRecord_efi_h_318,
    runtime_version: u32,
    runtime_supported_mask: u32,
    acpi: u64,
    acpi20: u64,
    smbios: u64,
    smbios3: u64,
    esrt: u64,
    tpm_log: u64,
    tpm_final_log: u64,
    ovmf_debug_log: u64,
    mokvar_table: u64,
    coco_secret: u64,
    unaccepted: u64,
    get_time: Option<unsafe extern "C" fn(*mut __SlateRecord_efi_h_231, *mut __SlateRecord_efi_h_245) -> u64>,
    set_time: Option<unsafe extern "C" fn(*mut __SlateRecord_efi_h_231) -> u64>,
    get_wakeup_time: Option<unsafe extern "C" fn(*mut u8, *mut u8, *mut __SlateRecord_efi_h_231) -> u64>,
    set_wakeup_time: Option<unsafe extern "C" fn(u8, *mut __SlateRecord_efi_h_231) -> u64>,
    get_variable: Option<unsafe extern "C" fn(*mut u16, *mut __SlateRecord_uuid_h_15, *mut u32, *mut u64, *mut ()) -> u64>,
    get_next_variable: Option<unsafe extern "C" fn(*mut u64, *mut u16, *mut __SlateRecord_uuid_h_15) -> u64>,
    set_variable: Option<unsafe extern "C" fn(*mut u16, *mut __SlateRecord_uuid_h_15, u32, u64, *mut ()) -> u64>,
    set_variable_nonblocking: Option<unsafe extern "C" fn(*mut u16, *mut __SlateRecord_uuid_h_15, u32, u64, *mut ()) -> u64>,
    query_variable_info: Option<unsafe extern "C" fn(u32, *mut u64, *mut u64, *mut u64) -> u64>,
    query_variable_info_nonblocking: Option<unsafe extern "C" fn(u32, *mut u64, *mut u64, *mut u64) -> u64>,
    update_capsule: Option<unsafe extern "C" fn(*mut *mut __SlateRecord_efi_h_148, u64, u64) -> u64>,
    query_capsule_caps: Option<unsafe extern "C" fn(*mut *mut __SlateRecord_efi_h_148, u64, *mut u64, *mut i32) -> u64>,
    get_next_high_mono_count: Option<unsafe extern "C" fn(*mut u32) -> u64>,
    reset_system: Option<unsafe extern "C" fn(i32, u64, u64, *mut u16)>,
    memmap: efi_memory_map,
    flags: u64,
}

// Is the firmware 64-bit?
fn efi_soft_reserve_enabled() -> bool {
    IS_ENABLED!() != 0 && unsafe { __efi_soft_reserve_enabled() }
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct efi_generic_dev_path {
    r#type: u8,
    sub_type: u8,
    length: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct efi_acpi_dev_path {
    header: efi_generic_dev_path,
    hid: u32,
    uid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_pci_dev_path {
    header: efi_generic_dev_path,
    r#fn: u8,
    dev: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_vendor_dev_path {
    header: efi_generic_dev_path,
    vendorguid: __SlateRecord_uuid_h_15,
    vendordata: [u8; 0],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct efi_rel_offset_dev_path {
    header: efi_generic_dev_path,
    reserved: u32,
    starting_offset: u64,
    ending_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_dev_path {
    __slate_anon_0: __SlateRecord_efi_h_1004,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct linux_efi_initrd {
    base: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_efi_h_1004 {
    header: efi_generic_dev_path,
    acpi: efi_acpi_dev_path,
    pci: efi_pci_dev_path,
    vendor: efi_vendor_dev_path,
    rel_offset: efi_rel_offset_dev_path,
}

// must have space for 3 args on the stack
fn efi_is_64bit() -> bool {
    unsafe { efi_is64 }
}

fn efi_is_native() -> bool {
    efi_is_64bit()
}

fn efi64_zero_upper(p: *mut ()) -> *mut () {
    if !p.is_null() {
        unsafe {
            *(p as *mut u32).add(1) = 0;
        }
    }
    p
}

fn efi64_convert_status(status: u64) -> u32 {
    (status | (status as u64) >> 32i32) as u32
}

fn __efi64_widen_efi_status(status: u64) -> u64 {
    // use rotate to move the value of bit #31 into position #63
    ror64(rol32(status as u32, 1u32) as u64, 1u32)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct setup_data {
    next: u64,
    r#type: u32,
    len: u32,
    data: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_edd_h_87 {
    isa: __SlateRecord_edd_h_88,
    pci: __SlateRecord_edd_h_93,
    ibnd: __SlateRecord_edd_h_101,
    xprs: __SlateRecord_edd_h_104,
    htpt: __SlateRecord_edd_h_107,
    unknown: __SlateRecord_edd_h_110,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_88 {
    base_address: u16,
    reserved1: u16,
    reserved2: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_93 {
    bus: u8,
    slot: u8,
    function: u8,
    channel: u8,
    reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_101 {
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_104 {
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_107 {
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_110 {
    reserved: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_edd_h_114 {
    ata: __SlateRecord_edd_h_115,
    atapi: __SlateRecord_edd_h_122,
    scsi: __SlateRecord_edd_h_130,
    usb: __SlateRecord_edd_h_136,
    i1394: __SlateRecord_edd_h_140,
    fibre: __SlateRecord_edd_h_144,
    i2o: __SlateRecord_edd_h_148,
    raid: __SlateRecord_edd_h_152,
    sata: __SlateRecord_edd_h_157,
    unknown: __SlateRecord_edd_h_164,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_115 {
    device: u8,
    reserved1: u8,
    reserved2: u16,
    reserved3: u32,
    reserved4: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_122 {
    device: u8,
    lun: u8,
    reserved1: u8,
    reserved2: u8,
    reserved3: u32,
    reserved4: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_130 {
    id: u16,
    lun: u64,
    reserved1: u16,
    reserved2: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_136 {
    serial_number: u64,
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_140 {
    eui: u64,
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_144 {
    wwid: u64,
    lun: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_148 {
    identity_tag: u64,
    reserved: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_152 {
    array_number: u32,
    reserved1: u32,
    reserved2: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_157 {
    device: u8,
    reserved1: u8,
    reserved2: u16,
    reserved3: u32,
    reserved4: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_edd_h_164 {
    reserved1: u64,
    reserved2: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct boot_e820_entry {
    addr: u64,
    size: u64,
    r#type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pci_setup_rom {
    data: setup_data,
    vendor: u16,
    devid: u16,
    pcilen: u64,
    segment: u64,
    bus: u64,
    device: u64,
    function: u64,
    romdata: [u8; 0],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct screen_info {
    orig_x: u8,
    orig_y: u8,
    ext_mem_k: u16,
    orig_video_page: u16,
    orig_video_mode: u8,
    orig_video_cols: u8,
    flags: u8,
    unused2: u8,
    orig_video_ega_bx: u16,
    unused3: u16,
    orig_video_lines: u8,
    orig_video_isVGA: u8,
    orig_video_points: u16,
    lfb_width: u16,
    lfb_height: u16,
    lfb_depth: u16,
    lfb_base: u32,
    lfb_size: u32,
    cl_magic: u16,
    cl_offset: u16,
    lfb_linelength: u16,
    red_size: u8,
    red_pos: u8,
    green_size: u8,
    green_pos: u8,
    blue_size: u8,
    blue_pos: u8,
    rsvd_size: u8,
    rsvd_pos: u8,
    vesapm_seg: u16,
    vesapm_off: u16,
    pages: u16,
    vesa_attributes: u16,
    capabilities: u32,
    ext_lfb_base: u32,
    _reserved: [u8; 2],
}

// Monochrome Text Display
// CGA Display
// EGA/VGA in Monochrome Mode
// EGA in Color Mode
// VGA+ in Color Mode
// VESA VGA in graphic mode
// ACER PICA-61 local S3 video
// MIPS Magnum 4000 G364 video
// Various SGI graphics hardware
// DEC TGA
// Sun frame buffer.
// Sun PCI based frame buffer.
// PowerMacintosh frame buffer.
// EFI graphic mode
// Frame buffer base is 64-bit
#[repr(C)]
#[derive(Clone, Copy)]
struct apm_bios_info {
    version: u16,
    cseg: u16,
    offset: u32,
    cseg_16: u16,
    dseg: u16,
    flags: u16,
    cseg_len: u16,
    cseg_16_len: u16,
    dseg_len: u16,
}

// max number of signatures to store
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct edd_device_params {
    length: u16,
    info_flags: u16,
    num_default_cylinders: u32,
    num_default_heads: u32,
    sectors_per_track: u32,
    number_of_sectors: u64,
    bytes_per_sector: u16,
    dpte_ptr: u32,
    key: u16,
    device_path_info_length: u8,
    reserved2: u8,
    reserved3: u16,
    host_bus_type: [u8; 4],
    interface_type: [u8; 8],
    interface_path: __SlateRecord_edd_h_87,
    device_path: __SlateRecord_edd_h_114,
    reserved4: u8,
    checksum: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct edd_info {
    device: u8,
    version: u8,
    interface_support: u16,
    legacy_max_cylinder: u16,
    legacy_max_head: u8,
    legacy_sectors_per_track: u8,
    params: edd_device_params,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ist_info {
    signature: u32,
    command: u32,
    event: u32,
    perf_level: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct edid_info {
    dummy: [u8; 128],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct setup_header {
    setup_sects: u8,
    root_flags: u16,
    syssize: u32,
    ram_size: u16,
    vid_mode: u16,
    root_dev: u16,
    boot_flag: u16,
    jump: u16,
    header: u32,
    version: u16,
    realmode_swtch: u32,
    start_sys_seg: u16,
    kernel_version: u16,
    type_of_loader: u8,
    loadflags: u8,
    setup_move_size: u16,
    code32_start: u32,
    ramdisk_image: u32,
    ramdisk_size: u32,
    bootsect_kludge: u32,
    heap_end_ptr: u16,
    ext_loader_ver: u8,
    ext_loader_type: u8,
    cmd_line_ptr: u32,
    initrd_addr_max: u32,
    kernel_alignment: u32,
    relocatable_kernel: u8,
    min_alignment: u8,
    xloadflags: u16,
    cmdline_size: u32,
    hardware_subarch: u32,
    hardware_subarch_data: u64,
    payload_offset: u32,
    payload_length: u32,
    setup_data: u64,
    pref_address: u64,
    init_size: u32,
    handover_offset: u32,
    kernel_info_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_257 {
    hdr: __SlateRecord_efi_h_85,
    raise_tpl: *mut (),
    restore_tpl: *mut (),
    allocate_pages: Option<unsafe extern "win64" fn(i32, i32, u64, *mut u64) -> u64>,
    free_pages: Option<unsafe extern "win64" fn(u64, u64) -> u64>,
    get_memory_map: Option<unsafe extern "win64" fn(*mut u64, *mut (), *mut u64, *mut u64, *mut u32) -> u64>,
    allocate_pool: Option<unsafe extern "win64" fn(i32, u64, *mut *mut ()) -> u64>,
    free_pool: Option<unsafe extern "win64" fn(*mut ()) -> u64>,
    create_event: Option<unsafe extern "win64" fn(u32, u64, Option<unsafe extern "win64" fn(*mut (), *mut ())>, *mut (), *mut *mut ()) -> u64>,
    set_timer: Option<unsafe extern "win64" fn(*mut (), u32, u64) -> u64>,
    wait_for_event: Option<unsafe extern "win64" fn(u64, *mut *mut (), *mut u64) -> u64>,
    signal_event: *mut (),
    close_event: Option<unsafe extern "win64" fn(*mut ()) -> u64>,
    check_event: *mut (),
    install_protocol_interface: *mut (),
    reinstall_protocol_interface: *mut (),
    uninstall_protocol_interface: *mut (),
    handle_protocol: Option<unsafe extern "win64" fn(*mut (), *mut __SlateRecord_uuid_h_15, *mut *mut ()) -> u64>,
    __reserved: *mut (),
    register_protocol_notify: *mut (),
    locate_handle: Option<unsafe extern "win64" fn(i32, *mut __SlateRecord_uuid_h_15, *mut (), *mut u64, *mut *mut ()) -> u64>,
    locate_device_path: Option<unsafe extern "win64" fn(*mut __SlateRecord_uuid_h_15, *mut *mut efi_generic_dev_path, *mut *mut ()) -> u64>,
    install_configuration_table: Option<unsafe extern "win64" fn(*mut __SlateRecord_uuid_h_15, *mut ()) -> u64>,
    load_image: Option<unsafe extern "win64" fn(bool, *mut (), *mut efi_generic_dev_path, *mut (), u64, *mut *mut ()) -> u64>,
    start_image: Option<unsafe extern "win64" fn(*mut (), *mut u64, *mut *mut u16) -> u64>,
    exit: Option<unsafe extern "win64" fn(*mut (), u64, u64, *mut u16) -> u64>,
    unload_image: Option<unsafe extern "win64" fn(*mut ()) -> u64>,
    exit_boot_services: Option<unsafe extern "win64" fn(*mut (), u64) -> u64>,
    get_next_monotonic_count: *mut (),
    stall: Option<unsafe extern "win64" fn(u64) -> u64>,
    set_watchdog_timer: *mut (),
    connect_controller: *mut (),
    disconnect_controller: Option<unsafe extern "win64" fn(*mut (), *mut (), *mut ()) -> u64>,
    open_protocol: *mut (),
    close_protocol: *mut (),
    open_protocol_information: *mut (),
    protocols_per_handle: *mut (),
    locate_handle_buffer: Option<unsafe extern "win64" fn(i32, *mut __SlateRecord_uuid_h_15, *mut (), *mut u64, *mut *mut *mut ()) -> u64>,
    locate_protocol: Option<unsafe extern "win64" fn(*mut __SlateRecord_uuid_h_15, *mut (), *mut *mut ()) -> u64>,
    install_multiple_protocol_interfaces: Option<unsafe extern "win64" fn(*mut *mut (), ...) -> u64>,
    uninstall_multiple_protocol_interfaces: Option<unsafe extern "win64" fn(*mut (), ...) -> u64>,
    calculate_crc32: *mut (),
    copy_mem: Option<unsafe extern "win64" fn(*mut (), *const (), u64)>,
    set_mem: Option<unsafe extern "win64" fn(*mut (), u64, u8)>,
    create_event_ex: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_333 {
    hdr: __SlateRecord_efi_h_85,
    raise_tpl: u32,
    restore_tpl: u32,
    allocate_pages: u32,
    free_pages: u32,
    get_memory_map: u32,
    allocate_pool: u32,
    free_pool: u32,
    create_event: u32,
    set_timer: u32,
    wait_for_event: u32,
    signal_event: u32,
    close_event: u32,
    check_event: u32,
    install_protocol_interface: u32,
    reinstall_protocol_interface: u32,
    uninstall_protocol_interface: u32,
    handle_protocol: u32,
    __reserved: u32,
    register_protocol_notify: u32,
    locate_handle: u32,
    locate_device_path: u32,
    install_configuration_table: u32,
    load_image: u32,
    start_image: u32,
    exit: u32,
    unload_image: u32,
    exit_boot_services: u32,
    get_next_monotonic_count: u32,
    stall: u32,
    set_watchdog_timer: u32,
    connect_controller: u32,
    disconnect_controller: u32,
    open_protocol: u32,
    close_protocol: u32,
    open_protocol_information: u32,
    protocols_per_handle: u32,
    locate_handle_buffer: u32,
    locate_protocol: u32,
    install_multiple_protocol_interfaces: u32,
    uninstall_multiple_protocol_interfaces: u32,
    calculate_crc32: u32,
    copy_mem: u32,
    set_mem: u32,
    create_event_ex: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sys_desc_table {
    length: u16,
    table: [u8; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_406 {
    hdr: __SlateRecord_efi_h_85,
    add_memory_space: *mut (),
    allocate_memory_space: *mut (),
    free_memory_space: *mut (),
    remove_memory_space: *mut (),
    get_memory_space_descriptor: Option<unsafe extern "win64" fn(u64, *mut __SlateRecord_efistub_h_392) -> u64>,
    set_memory_space_attributes: Option<unsafe extern "win64" fn(u64, u64, u64) -> u64>,
    get_memory_space_map: *mut (),
    add_io_space: *mut (),
    allocate_io_space: *mut (),
    free_io_space: *mut (),
    remove_io_space: *mut (),
    get_io_space_descriptor: *mut (),
    get_io_space_map: *mut (),
    dispatch: *mut (),
    schedule: *mut (),
    trust: *mut (),
    process_firmware_volume: *mut (),
    set_memory_space_capabilities: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_429 {
    hdr: __SlateRecord_efi_h_85,
    add_memory_space: u32,
    allocate_memory_space: u32,
    free_memory_space: u32,
    remove_memory_space: u32,
    get_memory_space_descriptor: u32,
    set_memory_space_attributes: u32,
    get_memory_space_map: u32,
    add_io_space: u32,
    allocate_io_space: u32,
    free_io_space: u32,
    remove_io_space: u32,
    get_io_space_descriptor: u32,
    get_io_space_map: u32,
    dispatch: u32,
    schedule: u32,
    trust: u32,
    process_firmware_volume: u32,
    set_memory_space_capabilities: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct olpc_ofw_header {
    ofw_magic: u32,
    ofw_version: u32,
    cif_handler: u32,
    irq_desc_table: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_455 {
    get_memory_attributes: Option<unsafe extern "win64" fn(*mut efi_memory_attribute_protocol, u64, u64, *mut u64) -> u64>,
    set_memory_attributes: Option<unsafe extern "win64" fn(*mut efi_memory_attribute_protocol, u64, u64, u64) -> u64>,
    clear_memory_attributes: Option<unsafe extern "win64" fn(*mut efi_memory_attribute_protocol, u64, u64, u64) -> u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_465 {
    get_memory_attributes: u32,
    set_memory_attributes: u32,
    clear_memory_attributes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_info {
    efi_loader_signature: u32,
    efi_systab: u32,
    efi_memdesc_size: u32,
    efi_memdesc_version: u32,
    efi_memmap: u32,
    efi_memmap_size: u32,
    efi_systab_hi: u32,
    efi_memmap_hi: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_494 {
    reset: *mut (),
    read_keystroke: Option<unsafe extern "win64" fn(*mut efi_simple_text_input_protocol, *mut __SlateRecord_efistub_h_488) -> u64>,
    wait_for_key: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_500 {
    reset: u32,
    read_keystroke: u32,
    wait_for_key: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_510 {
    reset: *mut (),
    output_string: Option<unsafe extern "win64" fn(*mut efi_simple_text_output_protocol, *mut u16) -> u64>,
    test_string: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_516 {
    reset: u32,
    output_string: u32,
    test_string: u32,
}

// This is the maximum number of entries in struct boot_params::e820_table
// (the zeropage), which is part of the x86 boot protocol ABI:
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct boot_params {
    screen_info: screen_info,
    apm_bios_info: apm_bios_info,
    _pad2: [u8; 4],
    tboot_addr: u64,
    ist_info: ist_info,
    acpi_rsdp_addr: u64,
    _pad3: [u8; 8],
    hd0_info: [u8; 16],
    hd1_info: [u8; 16],
    sys_desc_table: sys_desc_table,
    olpc_ofw_header: olpc_ofw_header,
    ext_ramdisk_image: u32,
    ext_ramdisk_size: u32,
    ext_cmd_line_ptr: u32,
    _pad4: [u8; 112],
    cc_blob_address: u32,
    edid_info: edid_info,
    efi_info: efi_info,
    alt_mem_k: u32,
    scratch: u32,
    e820_entries: u8,
    eddbuf_entries: u8,
    edd_mbr_sig_buf_entries: u8,
    kbd_status: u8,
    secure_boot: u8,
    _pad5: [u8; 2],
    sentinel: u8,
    _pad6: [u8; 1],
    hdr: setup_header,
    _pad7: [u8; 36],
    edd_mbr_sig_buffer: [u32; 16],
    e820_table: [boot_e820_entry; 128],
    _pad8: [u8; 48],
    eddbuf: [edd_info; 6],
    _pad9: [u8; 276],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_612 {
    revision: u32,
    parent_handle: *mut (),
    system_table: *mut __SlateRecord_efi_h_518,
    device_handle: *mut (),
    file_path: *mut (),
    reserved: *mut (),
    load_options_size: u32,
    load_options: *mut (),
    image_base: *mut (),
    image_size: u64,
    image_code_type: u32,
    image_data_type: u32,
    unload: Option<unsafe extern "win64" fn(*mut ()) -> u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_627 {
    revision: u32,
    parent_handle: u32,
    system_table: u32,
    device_handle: u32,
    file_path: u32,
    reserved: u32,
    load_options_size: u32,
    load_options: u32,
    image_base: u32,
    image_size: u64,
    image_code_type: u32,
    image_data_type: u32,
    unload: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct e820_entry {
    addr: u64,
    size: u64,
    r#type: u32,
}

fn sev_enable(bp: *mut boot_params) {}

fn snp_get_unsupported_features(status: u64) -> u64 {
    0
}

fn sev_get_status() -> u64 {
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_768 {
    poll_mem: *mut (),
    poll_io: *mut (),
    mem: __SlateRecord_efistub_h_757,
    io: __SlateRecord_efistub_h_757,
    pci: __SlateRecord_efistub_h_762,
    copy_mem: *mut (),
    map: *mut (),
    unmap: *mut (),
    allocate_buffer: *mut (),
    free_buffer: *mut (),
    flush: *mut (),
    get_location: Option<unsafe extern "win64" fn(*mut efi_pci_io_protocol, *mut u64, *mut u64, *mut u64, *mut u64) -> u64>,
    attributes: *mut (),
    get_bar_attributes: *mut (),
    set_bar_attributes: *mut (),
    romsize: u64,
    romimage: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_791 {
    poll_mem: u32,
    poll_io: u32,
    mem: __SlateRecord_efistub_h_743,
    io: __SlateRecord_efistub_h_743,
    pci: __SlateRecord_efistub_h_743,
    copy_mem: u32,
    map: u32,
    unmap: u32,
    allocate_buffer: u32,
    free_buffer: u32,
    flush: u32,
    get_location: u32,
    attributes: u32,
    get_bar_attributes: u32,
    set_bar_attributes: u32,
    romsize: u64,
    romimage: u32,
}

#[unsafe(no_mangle)]
static mut efi_system_table: *const __SlateRecord_efi_h_518 = unsafe {
    core::mem::zeroed()
};

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_837 {
    version: u64,
    get: Option<unsafe extern "win64" fn(*mut apple_properties_protocol, *mut efi_dev_path, *mut u16, *mut (), *mut u32) -> u64>,
    set: Option<unsafe extern "win64" fn(*mut apple_properties_protocol, *mut efi_dev_path, *mut u16, *mut (), u32) -> u64>,
    del: Option<unsafe extern "win64" fn(*mut apple_properties_protocol, *mut efi_dev_path, *mut u16) -> u64>,
    get_all: Option<unsafe extern "win64" fn(*mut apple_properties_protocol, *mut (), *mut u32) -> u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_851 {
    version: u32,
    get: u32,
    set: u32,
    del: u32,
    get_all: u32,
}

#[unsafe(no_mangle)]
static mut efi_dxe_table: *const efi_dxe_services_table = unsafe { core::mem::zeroed() };

fn efi_set_u64_split(data: u64, lo: *mut u32, hi: *mut u32) {
    unsafe {
        *lo = lower_32_bits!(data);
        *hi = upper_32_bits!(data);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union efi_boot_services {
    __slate_anon_0: __SlateRecord_efistub_h_257,
    mixed_mode: __SlateRecord_efistub_h_333,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_33 {
    allow_unaccepted_memory: Option<unsafe extern "win64" fn(*mut sev_memory_acceptance_protocol) -> u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_37 {
    allow_unaccepted_memory: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_392 {
    base_address: u64,
    length: u64,
    capabilities: u64,
    attributes: u64,
    gcd_memory_type: u32,
    image_handle: *mut (),
    device_handle: *mut (),
}

impl __SlateRecord_efistub_h_392 {
    const ZERO: Self = Self {
        base_address: 0u64,
        length: 0u64,
        capabilities: 0u64,
        attributes: 0u64,
        gcd_memory_type: 0u32,
        image_handle: core::ptr::null_mut(),
        device_handle: core::ptr::null_mut(),
    };
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_216 {
    anchor: [u8; 5],
    checksum: u8,
    st_length: u16,
    st_address: u32,
    number_of_entries: u16,
    bcd_rev: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_328 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_338 {
    version: u64,
    set_os_version: Option<unsafe extern "win64" fn(*const i8) -> u64>,
    set_os_vendor: Option<unsafe extern "win64" fn(*const i8) -> u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_650 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_668 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_669 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_716 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_717 {}

#[repr(C)]
#[derive(Clone, Copy)]
union efi_dxe_services_table {
    __slate_anon_0: __SlateRecord_efistub_h_406,
    mixed_mode: __SlateRecord_efistub_h_429,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_stub_c_823 {}

const efi_secureboot_mode_unset: u32 = 0;

const E820_TYPE_RAM: u32 = 1;

const E820_TYPE_RESERVED: u32 = 2;

const E820_TYPE_ACPI: u32 = 3;

const E820_TYPE_NVS: u32 = 4;

const E820_TYPE_UNUSABLE: u32 = 5;

const E820_TYPE_PMEM: u32 = 7;

const E820_TYPE_SOFT_RESERVED: u32 = 4026531839;

const EfiGcdMemoryTypeSystemMemory: u32 = 2;

const EfiGcdMemoryTypeMoreReliable: u32 = 5;

const EfiPciIoWidthUint16: u32 = 1;

#[repr(C, align(4))]
struct __SlateAlign4<T>(T);

unsafe impl<T> Sync for __SlateAlign4<T> {}

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(C)]
#[derive(Clone, Copy)]
union efi_memory_attribute_protocol {
    __slate_anon_0: __SlateRecord_efistub_h_455,
    mixed_mode: __SlateRecord_efistub_h_465,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_488 {
    scan_code: u16,
    unicode_char: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union efi_simple_text_input_protocol {
    __slate_anon_0: __SlateRecord_efistub_h_494,
    mixed_mode: __SlateRecord_efistub_h_500,
}

#[repr(C)]
#[derive(Clone, Copy)]
union efi_simple_text_output_protocol {
    __slate_anon_0: __SlateRecord_efistub_h_510,
    mixed_mode: __SlateRecord_efistub_h_516,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_efistub_h_611 {
    __slate_anon_0: __SlateRecord_efistub_h_612,
    mixed_mode: __SlateRecord_efistub_h_627,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_743 {
    read: u32,
    write: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_757 {
    read: *mut (),
    write: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_efistub_h_762 {
    read: Option<unsafe extern "win64" fn(*mut efi_pci_io_protocol, u32, u32, u64, *mut ()) -> u64>,
    write: Option<unsafe extern "win64" fn(*mut efi_pci_io_protocol, u32, u32, u64, *mut ()) -> u64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
union efi_pci_io_protocol {
    __slate_anon_0: __SlateRecord_efistub_h_768,
    mixed_mode: __SlateRecord_efistub_h_791,
}

#[repr(C)]
#[derive(Clone, Copy)]
union apple_properties_protocol {
    __slate_anon_0: __SlateRecord_efistub_h_837,
    mixed_mode: __SlateRecord_efistub_h_851,
}

#[inline(always)]
fn __free_efi_pool(p: *mut ()) {
    let _T: *mut () = unsafe { *(p as *mut *mut ()) };
    if !_T.is_null() {
        if efi_is_native() {
            unsafe {
                (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).__slate_anon_0.free_pool
                    .unwrap()(_T)
            };
        } else {
            let mut __v0: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs__3!() > 9 {
                unsafe { __compiletime_assert_769() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = unsafe {
                __efi64_thunk(
                    (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).mixed_mode.free_pool,
                    _T,
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v0);
        }
    }
}

fn efi_enable_reset_attack_mitigation() {}

#[repr(C)]
#[derive(Clone, Copy)]
struct efi_smbios_record {
    r#type: u8,
    length: u8,
    handle: u16,
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct efi_smbios_type1_record {
    header: efi_smbios_record,
    manufacturer: u8,
    product_name: u8,
    version: u8,
    serial_number: u8,
    uuid: __SlateRecord_uuid_h_15,
    wakeup_type: u8,
    sku_number: u8,
    family: u8,
}

#[unsafe(no_mangle)]
extern "C" fn efi_adjust_memory_range_protection(mut start: u64, size: u64) -> u64 {
    let mut status: u64 = 0;
    let mut desc: __SlateRecord_efistub_h_392 = __SlateRecord_efistub_h_392::ZERO;
    let mut next: u64 = 0;
    let rounded_start: u64 = rounddown!(start, EFI_PAGE_SIZE);
    let rounded_end: u64 = roundup!(start.wrapping_add(size), 1u64 << 12i32);
    if !unsafe { memattr.is_null() } {
        let mut __v2: u64;
        let __inst: *mut efi_memory_attribute_protocol = unsafe { memattr };
        let __v3: u64 = if efi_is_native() {
            unsafe {
                (*__inst).__slate_anon_0.set_memory_attributes
                    .unwrap()(
                    __inst,
                    rounded_start,
                    rounded_end.wrapping_sub(rounded_start),
                    EFI_MEMORY_RO!(),
                )
            }
        } else {
            let mut __v4: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs__6!() > 9 {
                unsafe { __compiletime_assert_808() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v4 = unsafe {
                __efi64_thunk(
                    (*__inst).mixed_mode.set_memory_attributes,
                    __inst,
                    rounded_start & ((!0u32 as u32) as u64),
                    (rounded_start as u64) >> 32i32,
                    rounded_end.wrapping_sub(rounded_start) & ((!0u32 as u32) as u64),
                    (rounded_end.wrapping_sub(rounded_start) as u64) >> 32i32,
                    1u64 << 17i32 & ((!0u32 as u32) as u64),
                    ((1u64 << 17i32) as u64) >> 32i32,
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v4)
        };
        __v2 = __v3;
        status = __v2;
        if status != (EFI_SUCCESS as u64) {
            unsafe {
                efi_printk(
                    c"\x014WARNING: Failed to set EFI_MEMORY_RO attribute\n".as_ptr(),
                )
            };
            return status;
        }
        let mut __v5: u64;
        let __inst: *mut efi_memory_attribute_protocol = unsafe { memattr };
        let __v6: u64 = if efi_is_native() {
            unsafe {
                (*__inst).__slate_anon_0.clear_memory_attributes
                    .unwrap()(
                    __inst,
                    rounded_start,
                    rounded_end.wrapping_sub(rounded_start),
                    EFI_MEMORY_XP!(),
                )
            }
        } else {
            let mut __v7: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs__6!() > 9 {
                unsafe { __compiletime_assert_811() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v7 = unsafe {
                __efi64_thunk(
                    (*__inst).mixed_mode.clear_memory_attributes,
                    __inst,
                    rounded_start & ((!0u32 as u32) as u64),
                    (rounded_start as u64) >> 32i32,
                    rounded_end.wrapping_sub(rounded_start) & ((!0u32 as u32) as u64),
                    (rounded_end.wrapping_sub(rounded_start) as u64) >> 32i32,
                    1u64 << 14i32 & ((!0u32 as u32) as u64),
                    ((1u64 << 14i32) as u64) >> 32i32,
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v7)
        };
        __v5 = __v6;
        status = __v5;
        if status != (EFI_SUCCESS as u64) {
            unsafe {
                efi_printk(
                    c"\x014WARNING: Failed to clear EFI_MEMORY_XP attribute\n".as_ptr(),
                )
            };
        }
        return status;
    }
    if unsafe { efi_dxe_table.is_null() } {
        return EFI_SUCCESS as u64;
    }
    // Don't modify memory region attributes, if they are
    // already suitable, to lower the possibility to
    // encounter firmware bugs.
    let end: u64 = start.wrapping_add(size);
    while start < end {
        let __v8: u64 = if efi_is_native() {
            unsafe {
                (*efi_dxe_table).__slate_anon_0.get_memory_space_descriptor
                    .unwrap()(start, core::ptr::addr_of_mut!(desc))
            }
        } else {
            let mut __v9: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs!() > 9 {
                unsafe { __compiletime_assert_814() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v9 = unsafe {
                __efi64_thunk(
                    (*efi_dxe_table).mixed_mode.get_memory_space_descriptor,
                    start & ((!0u32 as u32) as u64),
                    (start as u64) >> 32i32,
                    core::ptr::addr_of_mut!(desc),
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v9)
        };
        status = __v8;
        if status != (EFI_SUCCESS as u64) {
            break;
        }
        next = desc.base_address.wrapping_add(desc.length);
        // Only system memory and more reliable memory are suitable for
        // trampoline/kernel image placement. So only those memory types
        // may need to have attributes modified.
        if !(desc.gcd_memory_type != EfiGcdMemoryTypeSystemMemory
            && desc.gcd_memory_type != EfiGcdMemoryTypeMoreReliable
            || desc.attributes & (EFI_MEMORY_RO!() | EFI_MEMORY_XP!()) == 0) {
            let mut __v11: u64;
            let __UNIQUE_ID_x__817: u64 = rounded_start;
            let __UNIQUE_ID_y__818: u64 = desc.base_address as u64;
            if __types_ok!(__UNIQUE_ID_x__817, __UNIQUE_ID_y__818) == 0 {
                unsafe { __compiletime_assert_819() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v11 = if __UNIQUE_ID_x__817 > __UNIQUE_ID_y__818 {
                __UNIQUE_ID_x__817
            } else {
                __UNIQUE_ID_y__818
            };
            let unprotect_start: u64 = __v11;
            let mut __v12: u64;
            let __UNIQUE_ID_x__820: u64 = rounded_end;
            let __UNIQUE_ID_y__821: u64 = next;
            if __types_ok!(__UNIQUE_ID_x__820, __UNIQUE_ID_y__821) == 0 {
                unsafe { __compiletime_assert_822() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v12 = if __UNIQUE_ID_x__820 < __UNIQUE_ID_y__821 {
                __UNIQUE_ID_x__820
            } else {
                __UNIQUE_ID_y__821
            };
            let unprotect_size: u64 = __v12.wrapping_sub(unprotect_start);
            let __v13: u64 = if efi_is_native() {
                unsafe {
                    (*efi_dxe_table).__slate_anon_0.set_memory_space_attributes
                        .unwrap()(unprotect_start, unprotect_size, EFI_MEMORY_WB!())
                }
            } else {
                let mut __v14: u64;
                let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
                if __efi_nargs__8!() > 9 {
                    unsafe { __compiletime_assert_823() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v14 = unsafe {
                    __efi64_thunk(
                        (*efi_dxe_table).mixed_mode.set_memory_space_attributes,
                        unprotect_start & ((!0u32 as u32) as u64),
                        (unprotect_start as u64) >> 32i32,
                        unprotect_size & ((!0u32 as u32) as u64),
                        (unprotect_size as u64) >> 32i32,
                        1u64 << 3i32 & ((!0u32 as u32) as u64),
                        ((1u64 << 3i32) as u64) >> 32i32,
                        __pad.0.as_mut_ptr(),
                    )
                };
                __efi64_widen_efi_status(__v14)
            };
            status = __v13;
            if status != (EFI_SUCCESS as u64) {
                unsafe {
                    efi_printk(
                        c"\x014WARNING: Unable to unprotect memory range [%08lx,%08lx]: %lx\n"
                            .as_ptr(),
                        unprotect_start,
                        unprotect_start.wrapping_add(unprotect_size),
                        status,
                    )
                };
                break;
            }
        }
        start = next;
    }
    EFI_SUCCESS as u64
}

// Copyright 2011 Intel Corporation; author Matt Fleming
static mut image: *mut __SlateRecord_efistub_h_611 = core::ptr::null_mut::<__SlateRecord_efistub_h_611>();

static mut memattr: *mut efi_memory_attribute_protocol = unsafe { core::mem::zeroed() };

#[repr(C)]
#[derive(Clone, Copy)]
union sev_memory_acceptance_protocol {
    __slate_anon_0: __SlateRecord_x86_stub_c_33,
    mixed_mode: __SlateRecord_x86_stub_c_37,
}

fn preserve_pci_rom_image(
    pci: *mut efi_pci_io_protocol,
    __rom: &mut *mut pci_setup_rom,
) -> u64 {
    let mut rom: *mut pci_setup_rom = core::ptr::null_mut::<pci_setup_rom>();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(rom) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_efi_pool(__slate_cleanup_ptr_0 as *mut _),
    );
    // Some firmware images contain EFI function pointers at the place where
    // the romimage and romsize fields are supposed to be. Typically the EFI
    // code is mapped at high addresses, translating to an unrealistically
    // large romsize. The UEFI spec limits the size of option ROMs to 16
    // MiB so we reject any ROMs over 16 MiB in size to catch this.
    let romimage: *mut () = efi_table_attr__2!(pci, romimage);
    let romsize: u64 = efi_table_attr__4!(pci, romsize);
    if romimage.is_null() || romsize == 0 || romsize > (SZ_16M as u64) {
        return EFI_INVALID_PARAMETER;
    }
    let size: u64 = romsize.wrapping_add(64);
    let __v1: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.allocate_pool
                .unwrap()(
                EFI_LOADER_DATA,
                size,
                core::ptr::addr_of_mut!(rom) as *mut *mut (),
            )
        }
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_772() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.allocate_pool,
                EFI_LOADER_DATA,
                size,
                efi64_zero_upper(
                    (core::ptr::addr_of_mut!(rom) as *mut *mut ()) as *mut (),
                ),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2)
    };
    let mut status: u64 = __v1;
    if status != (EFI_SUCCESS as u64) {
        unsafe {
            efi_printk(c"\x013ERROR: Failed to allocate memory for 'rom'\n".as_ptr())
        };
        return status;
    }
    unsafe { memset(rom as *mut (), 0i32, 64u64) };
    unsafe {
        (*rom).data.r#type = SETUP_PCI as u32;
        (*rom).data.len = size.wrapping_sub(16) as u32;
        (*rom).data.next = 0;
        (*rom).pcilen = romsize;
    }
    let mut __v3: u64;
    let __inst: *mut efi_pci_io_protocol = pci;
    let __v4: u64 = if efi_is_native() {
        unsafe {
            (*__inst).__slate_anon_0.pci.read
                .unwrap()(
                __inst,
                EfiPciIoWidthUint16,
                PCI_VENDOR_ID as u32,
                1u64,
                core::ptr::addr_of_mut!((*rom).vendor) as *mut (),
            )
        }
    } else {
        let mut __v5: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs__2!() > 9 {
            unsafe { __compiletime_assert_775() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = unsafe {
            __efi64_thunk(
                (*__inst).mixed_mode.pci.read,
                __inst,
                EfiPciIoWidthUint16 as i32,
                PCI_VENDOR_ID,
                1i32,
                core::ptr::addr_of_mut!((*rom).vendor),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v5)
    };
    __v3 = __v4;
    status = __v3;
    if status != (EFI_SUCCESS as u64) {
        unsafe { efi_printk(c"\x013ERROR: Failed to read rom->vendor\n".as_ptr()) };
        return status;
    }
    let mut __v6: u64;
    let __inst: *mut efi_pci_io_protocol = pci;
    let __v7: u64 = if efi_is_native() {
        unsafe {
            (*__inst).__slate_anon_0.pci.read
                .unwrap()(
                __inst,
                EfiPciIoWidthUint16,
                PCI_DEVICE_ID as u32,
                1u64,
                core::ptr::addr_of_mut!((*rom).devid) as *mut (),
            )
        }
    } else {
        let mut __v8: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs__2!() > 9 {
            unsafe { __compiletime_assert_778() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v8 = unsafe {
            __efi64_thunk(
                (*__inst).mixed_mode.pci.read,
                __inst,
                EfiPciIoWidthUint16 as i32,
                PCI_DEVICE_ID,
                1i32,
                core::ptr::addr_of_mut!((*rom).devid),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v8)
    };
    __v6 = __v7;
    status = __v6;
    if status != (EFI_SUCCESS as u64) {
        unsafe { efi_printk(c"\x013ERROR: Failed to read rom->devid\n".as_ptr()) };
        return status;
    }
    let mut __v9: u64;
    let __inst: *mut efi_pci_io_protocol = pci;
    let __v10: u64 = if efi_is_native() {
        unsafe {
            (*__inst).__slate_anon_0.get_location
                .unwrap()(
                __inst,
                core::ptr::addr_of_mut!((*rom).segment),
                core::ptr::addr_of_mut!((*rom).bus),
                core::ptr::addr_of_mut!((*rom).device),
                core::ptr::addr_of_mut!((*rom).function),
            )
        }
    } else {
        let mut __v11: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs__2!() > 9 {
            unsafe { __compiletime_assert_781() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v11 = unsafe {
            __efi64_thunk(
                (*__inst).mixed_mode.get_location,
                __inst,
                efi64_zero_upper(core::ptr::addr_of_mut!((*rom).segment) as *mut ()),
                efi64_zero_upper(core::ptr::addr_of_mut!((*rom).bus) as *mut ()),
                efi64_zero_upper(core::ptr::addr_of_mut!((*rom).device) as *mut ()),
                efi64_zero_upper(core::ptr::addr_of_mut!((*rom).function) as *mut ()),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v11)
    };
    __v9 = __v10;
    status = __v9;
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!((*rom).romdata) as *mut (),
            romimage as *const (),
            romsize,
        )
    };
    let mut __v12: *mut pci_setup_rom;
    let __ptr: *mut *mut pci_setup_rom = core::ptr::addr_of_mut!(rom);
    let __val: *mut pci_setup_rom = unsafe { *__ptr };
    unsafe {
        *__ptr = core::ptr::null_mut::<pci_setup_rom>();
    }
    __v12 = __val;
    *__rom = __must_check_fn(__v12 as *const ()) as *mut pci_setup_rom;
    EFI_SUCCESS as u64
}

// There's no way to return an informative status from this function,
// because any analysis (and printing of error messages) needs to be
// done directly at the EFI function call-site.
//
// For example, EFI_INVALID_PARAMETER could indicate a bug or maybe we
// just didn't find any PCI devices, but there's no way to tell outside
// the context of the call.
fn setup_efi_pci(params: *mut boot_params) {
    let mut __slate_compound_1: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut pci_handle: *mut *mut () = core::ptr::null_mut::<*mut ()>();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(pci_handle) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_efi_pool(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut pci_proto: __SlateAlign4<__SlateRecord_uuid_h_15> = __SlateAlign4(
        unsafe {
            *{
                __slate_compound_1.0 = __SlateRecord_uuid_h_15 {
                    b: [
                        (0x4cf5b200i32 & 0xffi32) as u8,
                        (0x4cf5b200i32 >> 8i32 & 0xff) as u8,
                        (0x4cf5b200i32 >> 16i32 & 0xff) as u8,
                        (0x4cf5b200i32 >> 24i32 & 0xff) as u8,
                        (0x68b8i32 & 0xffi32) as u8,
                        (0x68b8i32 >> 8i32 & 0xff) as u8,
                        (0x4ca5i32 & 0xffi32) as u8,
                        (0x4ca5i32 >> 8i32 & 0xff) as u8,
                        158,
                        236,
                        178,
                        0x3e,
                        0x3f,
                        0x50,
                        0x02,
                        154,
                    ],
                };
                core::ptr::addr_of_mut!(__slate_compound_1.0)
            }
        },
    );
    let mut num: u64 = 0;
    let mut h: *mut () = core::ptr::null_mut();
    let __v2: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.locate_handle_buffer
                .unwrap()(
                EFI_LOCATE_BY_PROTOCOL,
                core::ptr::addr_of_mut!(pci_proto.0),
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(num),
                core::ptr::addr_of_mut!(pci_handle),
            )
        }
    } else {
        let mut __v3: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs__2!() > 9 {
            unsafe { __compiletime_assert_784() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.locate_handle_buffer,
                EFI_LOCATE_BY_PROTOCOL,
                core::ptr::addr_of_mut!(pci_proto.0),
                core::ptr::null_mut::<()>(),
                efi64_zero_upper(core::ptr::addr_of_mut!(num) as *mut ()),
                efi64_zero_upper(core::ptr::addr_of_mut!(pci_handle) as *mut ()),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v3)
    };
    let mut status: u64 = __v2;
    if status != (EFI_SUCCESS as u64) {
        return;
    }
    let mut data: *mut setup_data = unsafe {
        ((*params).hdr.setup_data as u64) as *mut setup_data
    };
    while !data.is_null() && (unsafe { (*data).next }) != 0 {
        data = unsafe { ((*data).next as u64) as *mut setup_data };
    }
    let mut __i: i32 = 0;
    loop {
        let __v8: bool = if (__i as u64) < num {
            let __v9: *mut () = efi_get_handle_at!(pci_handle, __i);
            h = __v9;
            !__v9.is_null() || true
        } else {
            false
        };
        if !__v8 {
            break;
        }
        let mut pci: *mut efi_pci_io_protocol = core::ptr::null_mut::<efi_pci_io_protocol>();
        let mut rom: *mut pci_setup_rom = core::ptr::null_mut();
        let __v5: u64 = if efi_is_native() {
            unsafe {
                (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).__slate_anon_0.handle_protocol
                    .unwrap()(
                    h,
                    core::ptr::addr_of_mut!(pci_proto.0),
                    core::ptr::addr_of_mut!(pci) as *mut *mut (),
                )
            }
        } else {
            let mut __v6: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs!() > 9 {
                unsafe { __compiletime_assert_787() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v6 = unsafe {
                __efi64_thunk(
                    (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).mixed_mode.handle_protocol,
                    h,
                    core::ptr::addr_of_mut!(pci_proto.0),
                    efi64_zero_upper(
                        (core::ptr::addr_of_mut!(pci) as *mut *mut ()) as *mut (),
                    ),
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v6)
        };
        status = __v5;
        if !(status != (EFI_SUCCESS as u64) || pci.is_null()) {
            status = preserve_pci_rom_image(pci, &mut rom);
            if status == (EFI_SUCCESS as u64) {
                if !data.is_null() {
                    unsafe {
                        (*data).next = rom as u64;
                    }
                } else {
                    unsafe {
                        (*params).hdr.setup_data = rom as u64;
                    }
                }
                data = rom as *mut setup_data;
            }
        }
        __i += 1;
    }
}

fn retrieve_apple_device_properties(boot_params__0: *mut boot_params) {
    let mut __slate_compound_0: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut guid: __SlateAlign4<__SlateRecord_uuid_h_15> = __SlateAlign4(
        unsafe {
            *{
                __slate_compound_0.0 = __SlateRecord_uuid_h_15 {
                    b: [
                        (0x91bd12feu32 & 0xffu32) as u8,
                        (0x91bd12feu32 >> 8i32 & 0xff) as u8,
                        (0x91bd12feu32 >> 16i32 & 0xff) as u8,
                        (0x91bd12feu32 >> 24i32 & 0xff) as u8,
                        (0xf6c3i32 & 0xffi32) as u8,
                        (0xf6c3i32 >> 8i32 & 0xff) as u8,
                        (0x44fbi32 & 0xffi32) as u8,
                        (0x44fbi32 >> 8i32 & 0xff) as u8,
                        165,
                        183,
                        0x51,
                        0x22,
                        171,
                        0x30,
                        0x3a,
                        224,
                    ],
                };
                core::ptr::addr_of_mut!(__slate_compound_0.0)
            }
        },
    );
    let mut new: *mut setup_data = core::ptr::null_mut();
    let mut size: u32 = 0;
    let mut p: *mut apple_properties_protocol = core::ptr::null_mut();
    let __v1: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.locate_protocol
                .unwrap()(
                core::ptr::addr_of_mut!(guid.0),
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(p) as *mut *mut (),
            )
        }
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_790() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.locate_protocol,
                core::ptr::addr_of_mut!(guid.0),
                core::ptr::null_mut::<()>(),
                efi64_zero_upper(
                    (core::ptr::addr_of_mut!(p) as *mut *mut ()) as *mut (),
                ),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2)
    };
    let mut status: u64 = __v1;
    if status != (EFI_SUCCESS as u64) {
        return;
    }
    if efi_table_attr__4!(p, version) != 0x10000 {
        unsafe {
            efi_printk(c"\x013ERROR: Unsupported properties proto version\n".as_ptr())
        };
        return;
    }
    let __inst: *mut apple_properties_protocol = p;
    let __v3: u64 = if efi_is_native() {
        unsafe {
            (*__inst).__slate_anon_0.get_all
                .unwrap()(
                __inst,
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(size),
            )
        }
    } else {
        let mut __v4: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_793() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v4 = unsafe {
            __efi64_thunk(
                (*__inst).mixed_mode.get_all,
                __inst,
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(size),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v4)
    };
    if size == 0 {
        return;
    }
    loop {
        let __v5: u64 = if efi_is_native() {
            unsafe {
                (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).__slate_anon_0.allocate_pool
                    .unwrap()(
                    EFI_LOADER_DATA,
                    (size as u64).wrapping_add(16),
                    core::ptr::addr_of_mut!(new) as *mut *mut (),
                )
            }
        } else {
            let mut __v6: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs!() > 9 {
                unsafe { __compiletime_assert_796() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v6 = unsafe {
                __efi64_thunk(
                    (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).mixed_mode.allocate_pool,
                    EFI_LOADER_DATA,
                    (size as u64).wrapping_add(16),
                    efi64_zero_upper(
                        (core::ptr::addr_of_mut!(new) as *mut *mut ()) as *mut (),
                    ),
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v6)
        };
        status = __v5;
        if status != (EFI_SUCCESS as u64) {
            unsafe {
                efi_printk(
                    c"\x013ERROR: Failed to allocate memory for 'properties'\n".as_ptr(),
                )
            };
            return;
        }
        let mut __v7: u64;
        let __inst: *mut apple_properties_protocol = p;
        let __v8: u64 = if efi_is_native() {
            unsafe {
                (*__inst).__slate_anon_0.get_all
                    .unwrap()(
                    __inst,
                    core::ptr::addr_of_mut!((*new).data) as *mut (),
                    core::ptr::addr_of_mut!(size),
                )
            }
        } else {
            let mut __v9: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs!() > 9 {
                unsafe { __compiletime_assert_799() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v9 = unsafe {
                __efi64_thunk(
                    (*__inst).mixed_mode.get_all,
                    __inst,
                    core::ptr::addr_of_mut!((*new).data) as *mut u8,
                    core::ptr::addr_of_mut!(size),
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v9)
        };
        __v7 = __v8;
        status = __v7;
        if status == EFI_BUFFER_TOO_SMALL {
            if efi_is_native() {
                unsafe {
                    (*if efi_is_native() {
                            (*efi_system_table).__slate_anon_0.boottime
                        } else {
                            ((*efi_system_table).mixed_mode.boottime as u64)
                                as *mut efi_boot_services
                        }).__slate_anon_0.free_pool
                        .unwrap()(new as *mut ())
                };
            } else {
                let mut __v10: u64;
                let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
                if __efi_nargs__3!() > 9 {
                    unsafe { __compiletime_assert_802() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v10 = unsafe {
                    __efi64_thunk(
                        (*if efi_is_native() {
                            (*efi_system_table).__slate_anon_0.boottime
                        } else {
                            ((*efi_system_table).mixed_mode.boottime as u64)
                                as *mut efi_boot_services
                        }).mixed_mode.free_pool,
                        new,
                        __pad.0.as_mut_ptr(),
                    )
                };
                __efi64_widen_efi_status(__v10);
            }
        }
        if status != EFI_BUFFER_TOO_SMALL {
            break;
        }
    }
    unsafe {
        (*new).r#type = SETUP_APPLE_PROPERTIES as u32;
        (*new).len = size;
        (*new).next = 0;
    }
    let mut data: *mut setup_data = unsafe {
        ((*boot_params__0).hdr.setup_data as u64) as *mut setup_data
    };
    if data.is_null() {
        unsafe {
            (*boot_params__0).hdr.setup_data = new as u64;
        }
    } else {
        while (unsafe { (*data).next }) != 0 {
            data = unsafe { ((*data).next as u64) as *mut setup_data };
        }
        unsafe {
            (*data).next = new as u64;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct smbios_entry_point {
    anchor: [u8; 4],
    ep_checksum: u8,
    ep_length: u8,
    major_version: u8,
    minor_version: u8,
    max_size_entry: u16,
    ep_rev: u8,
    reserved: [u8; 5],
    intm: __SlateRecord_x86_stub_c_216,
}

fn verify_ep_checksum(ptr: *const (), length: i32) -> bool {
    let mut sum: u8 = 0;
    for i in 0..length {
        sum = ((sum as i32) + unsafe { *(ptr as *mut u8).offset(i as isize) as i32 })
            as u8;
    }
    (sum as i32) == 0
}

fn verify_ep_integrity(ep: *const smbios_entry_point) -> bool {
    if (unsafe {
        memcmp(
            (*ep).anchor.as_ptr() as *const (),
            b"_SM_\0".as_ptr() as *const (),
            core::mem::size_of::<[u8; 4]>() as u64,
        )
    }) != 0 {
        return false;
    }
    if (unsafe {
        memcmp(
            core::ptr::addr_of!((*ep).intm.anchor) as *const (),
            b"_DMI_\0".as_ptr() as *const (),
            core::mem::size_of::<[u8; 5]>() as u64,
        )
    }) != 0 {
        return false;
    }
    if !verify_ep_checksum(ep as *const (), unsafe { (*ep).ep_length as i32 })
        || !verify_ep_checksum(
            unsafe { core::ptr::addr_of!((*ep).intm) as *const () },
            core::mem::size_of::<__SlateRecord_x86_stub_c_216>() as i32,
        ) {
        return false;
    }
    true
}

fn search_record(table: *mut (), length: u32, r#type: u8) -> *const efi_smbios_record {
    let mut p: *const u8 = (table as *mut u8) as *const u8;
    let end: *const u8 = unsafe { p.add(length as usize) };
    while (unsafe { p.add((core::mem::size_of::<efi_smbios_record>() as u64) as usize) })
        < end {
        let hdr: *const efi_smbios_record = (p as *mut efi_smbios_record)
            as *const efi_smbios_record;
        if (unsafe { (*hdr).r#type as i32 }) == (r#type as i32) {
            return hdr;
        }
        // Type 127 = End-of-Table
        if (unsafe { (*hdr).r#type as i32 }) == 0x7f {
            return core::ptr::null::<efi_smbios_record>();
        }
        // Jumping to the unformed section
        let mut next: *const u8 = unsafe { p.offset((*hdr).length as isize) };
        // Unformed section ends with 0000h
        while ((unsafe { *next.add(0) as i32 }) != 0
            || (unsafe { *next.add(1) as i32 }) != 0) && (unsafe { next.add(1) }) < end {
            next = unsafe { next.add(1) };
        }
        next = unsafe { next.add(2) };
        p = next;
    }
    core::ptr::null::<efi_smbios_record>()
}

fn get_table_record(r#type: u8) -> *const efi_smbios_record {
    let mut __slate_compound_0: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    // Locate the legacy 32-bit SMBIOS entrypoint in memory, and parse it
    // directly. Needed by some Macs that do not implement the EFI protocol.
    let ep: *const smbios_entry_point = unsafe {
        get_efi_config_table(
            *{
                __slate_compound_0.0 = __SlateRecord_uuid_h_15 {
                    b: [
                        (0xeb9d2d31u32 & 0xffu32) as u8,
                        (0xeb9d2d31u32 >> 8i32 & 0xff) as u8,
                        (0xeb9d2d31u32 >> 16i32 & 0xff) as u8,
                        (0xeb9d2d31u32 >> 24i32 & 0xff) as u8,
                        (0x2d88i32 & 0xffi32) as u8,
                        (0x2d88i32 >> 8i32 & 0xff) as u8,
                        (0x11d3i32 & 0xffi32) as u8,
                        (0x11d3i32 >> 8i32 & 0xff) as u8,
                        154,
                        0x16,
                        0x00,
                        144,
                        0x27,
                        0x3f,
                        193,
                        0x4d,
                    ],
                };
                core::ptr::addr_of_mut!(__slate_compound_0.0)
            },
        ) as *const smbios_entry_point
    };
    if ep.is_null() {
        return core::ptr::null::<efi_smbios_record>();
    }
    if !verify_ep_integrity(ep) {
        return core::ptr::null::<efi_smbios_record>();
    }
    unsafe {
        search_record(
            ((*ep).intm.st_address as u64) as *mut (),
            (*ep).intm.st_length as u32,
            r#type,
        )
    }
}

fn apple_match_product_name() -> bool {
    let __v0: *const efi_smbios_record = unsafe { efi_get_smbios_record(1u8) };
    let record: *const efi_smbios_type1_record = ((if !__v0.is_null() {
        __v0
    } else {
        get_table_record(1u8)
    }) as *mut efi_smbios_type1_record) as *const efi_smbios_type1_record;
    if record.is_null() {
        return false;
    }
    let product: *const u8 = efi_get_smbios_string!(record, product_name);
    if product.is_null() {
        return false;
    }
    let mut i: i32 = 0;
    while (i as u64) < ARRAY_SIZE__2!() {
        if (unsafe {
            strcmp(
                product as *const i8,
                core::ptr::addr_of!(type1_product_matches.0[i as usize]) as *const i8,
            )
        }) == 0 {
            return true;
        }
        i += 1;
    }
    false
}

static type1_product_matches: __SlateAlign16<[[i8; 15]; 8]> = __SlateAlign16(
    [
        slate_support::__slate_chars(b"MacBookPro11,3\0"),
        slate_support::__slate_chars(b"MacBookPro11,5\0"),
        slate_support::__slate_chars(b"MacBookPro13,3\0"),
        slate_support::__slate_chars(b"MacBookPro14,3\0"),
        slate_support::__slate_chars(b"MacBookPro15,1\0"),
        slate_support::__slate_chars(b"MacBookPro15,3\0"),
        slate_support::__slate_chars(b"MacBookPro16,1\0"),
        slate_support::__slate_chars(b"MacBookPro16,4\0"),
    ],
);

fn apple_set_os() {
    let mut __slate_compound_1: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut set_os: *mut __SlateRecord_x86_stub_c_338 = core::ptr::null_mut();
    if !efi_is_64bit() || !apple_match_product_name() {
        return;
    }
    let __v0: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.locate_protocol
                .unwrap()(
                core::ptr::addr_of_mut!(*{
                    __slate_compound_1.0 = __SlateRecord_uuid_h_15 {
                        b: [
                            (0xc5c5da95u32 & 0xffu32) as u8,
                            (0xc5c5da95u32 >> 8i32 & 0xff) as u8,
                            (0xc5c5da95u32 >> 16i32 & 0xff) as u8,
                            (0xc5c5da95u32 >> 24i32 & 0xff) as u8,
                            (0x7d5ci32 & 0xffi32) as u8,
                            (0x7d5ci32 >> 8i32 & 0xff) as u8,
                            (0x45e6i32 & 0xffi32) as u8,
                            (0x45e6i32 >> 8i32 & 0xff) as u8,
                            178,
                            241,
                            0x3f,
                            213,
                            0x2b,
                            177,
                            0x00,
                            0x77,
                        ],
                    };
                    core::ptr::addr_of_mut!(__slate_compound_1.0)
                }),
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(set_os) as *mut *mut (),
            )
        }
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_805() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.locate_protocol,
                core::ptr::addr_of_mut!(*{
                    __slate_compound_3.0 = __SlateRecord_uuid_h_15 {
                        b: [
                            (0xc5c5da95u32 & 0xffu32) as u8,
                            (0xc5c5da95u32 >> 8i32 & 0xff) as u8,
                            (0xc5c5da95u32 >> 16i32 & 0xff) as u8,
                            (0xc5c5da95u32 >> 24i32 & 0xff) as u8,
                            (0x7d5ci32 & 0xffi32) as u8,
                            (0x7d5ci32 >> 8i32 & 0xff) as u8,
                            (0x45e6i32 & 0xffi32) as u8,
                            (0x45e6i32 >> 8i32 & 0xff) as u8,
                            178,
                            241,
                            0x3f,
                            213,
                            0x2b,
                            177,
                            0x00,
                            0x77,
                        ],
                    };
                    core::ptr::addr_of_mut!(__slate_compound_3.0)
                }),
                core::ptr::null_mut::<()>(),
                efi64_zero_upper(
                    (core::ptr::addr_of_mut!(set_os) as *mut *mut ()) as *mut (),
                ),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2)
    };
    let mut status: u64 = __v0;
    if status != (EFI_SUCCESS as u64) {
        return;
    }
    if (unsafe { (*set_os).version }) >= 2 {
        status = unsafe { (*set_os).set_os_vendor.unwrap()(c"Apple Inc.".as_ptr()) };
        if status != (EFI_SUCCESS as u64) {
            unsafe {
                efi_printk(
                    c"\x013ERROR: Failed to set OS vendor via apple_set_os\n".as_ptr(),
                )
            };
        }
    }
    if (unsafe { (*set_os).version }) > 0 {
        // The version being set doesn't seem to matter
        status = unsafe { (*set_os).set_os_version.unwrap()(c"Mac OS X 10.9".as_ptr()) };
        if status != (EFI_SUCCESS as u64) {
            unsafe {
                efi_printk(
                    c"\x013ERROR: Failed to set OS version via apple_set_os\n".as_ptr(),
                )
            };
        }
    }
}

fn setup_unaccepted_memory() {
    let mut __slate_compound_0: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut mem_acceptance_proto: __SlateAlign4<__SlateRecord_uuid_h_15> = __SlateAlign4(
        unsafe {
            *{
                __slate_compound_0.0 = __SlateRecord_uuid_h_15 {
                    b: [
                        (0xc5a010feu32 & 0xffu32) as u8,
                        (0xc5a010feu32 >> 8i32 & 0xff) as u8,
                        (0xc5a010feu32 >> 16i32 & 0xff) as u8,
                        (0xc5a010feu32 >> 24i32 & 0xff) as u8,
                        (0x38a7i32 & 0xffi32) as u8,
                        (0x38a7i32 >> 8i32 & 0xff) as u8,
                        (0x4531i32 & 0xffi32) as u8,
                        (0x4531i32 >> 8i32 & 0xff) as u8,
                        138,
                        0x4a,
                        0x05,
                        0x00,
                        210,
                        253,
                        0x16,
                        0x49,
                    ],
                };
                core::ptr::addr_of_mut!(__slate_compound_0.0)
            }
        },
    );
    let mut proto: *mut sev_memory_acceptance_protocol = core::ptr::null_mut();
    if IS_ENABLED!() == 0 {
        return;
    }
    // Enable unaccepted memory before calling exit boot services in order
    // for the UEFI to not accept all memory on EBS.
    let __v1: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.locate_protocol
                .unwrap()(
                core::ptr::addr_of_mut!(mem_acceptance_proto.0),
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(proto) as *mut *mut (),
            )
        }
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_826() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.locate_protocol,
                core::ptr::addr_of_mut!(mem_acceptance_proto.0),
                core::ptr::null_mut::<()>(),
                efi64_zero_upper(
                    (core::ptr::addr_of_mut!(proto) as *mut *mut ()) as *mut (),
                ),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2)
    };
    let mut status: u64 = __v1;
    if status != (EFI_SUCCESS as u64) {
        return;
    }
    let mut __v3: u64;
    let __inst: *mut sev_memory_acceptance_protocol = proto;
    let __v4: u64 = if efi_is_native() {
        unsafe { (*__inst).__slate_anon_0.allow_unaccepted_memory.unwrap()(__inst) }
    } else {
        let mut __v5: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs__3!() > 9 {
            unsafe { __compiletime_assert_829() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v5 = unsafe {
            __efi64_thunk(
                (*__inst).mixed_mode.allow_unaccepted_memory,
                __inst,
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v5)
    };
    __v3 = __v4;
    status = __v3;
    if status != (EFI_SUCCESS as u64) {
        unsafe {
            efi_printk(c"\x013ERROR: Memory acceptance protocol failed\n".as_ptr())
        };
    }
}

fn efistub_fw_vendor() -> *mut u16 {
    let vendor: u64 = unsafe { efi_table_attr__4!(efi_system_table, fw_vendor) };
    vendor as *mut u16
}

static apple: [u16; 6] = [65, 112, 112, 108, 101, 0];

fn setup_quirks(boot_params__0: *mut boot_params) {
    if (unsafe {
        memcmp(
            efistub_fw_vendor() as *const (),
            core::ptr::addr_of!(apple) as *const (),
            core::mem::size_of::<[u16; 6]>() as u64,
        )
    }) == 0 {
        if IS_ENABLED!() != 0 {
            retrieve_apple_device_properties(boot_params__0);
        }
        apple_set_os();
    }
}

fn setup_graphics(boot_params__0: *mut boot_params) {
    let si: *mut screen_info = unsafe {
        memset(
            core::ptr::addr_of_mut!((*boot_params__0).screen_info) as *mut (),
            0i32,
            core::mem::size_of::<screen_info>() as u64,
        ) as *mut screen_info
    };
    let edid: *mut edid_info = unsafe {
        memset(
            core::ptr::addr_of_mut!((*boot_params__0).edid_info) as *mut (),
            0i32,
            core::mem::size_of::<edid_info>() as u64,
        ) as *mut edid_info
    };
    unsafe { efi_setup_graphics(si, edid) };
}

fn efi_exit(handle: *mut (), status: u64) {
    if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.exit
                .unwrap()(handle, status, 0u64, core::ptr::null_mut::<u16>())
        };
    } else {
        let mut __v0: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs__4!() > 9 {
            unsafe { __compiletime_assert_832() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.exit,
                handle,
                efi64_convert_status(status),
                0i32,
                core::ptr::null_mut::<()>(),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v0);
    }
    loop {
        unsafe {
            core::arch::asm!("hlt", options(att_syntax));
        }
    }
}

// Because the x86 boot code expects to be passed a boot_params we
// need to create one ourselves (usually the bootloader would create
// one for us).
fn efi_allocate_bootparams(handle: *mut (), bp: &mut *mut boot_params) -> u64 {
    let mut __slate_compound_0: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut proto: __SlateAlign4<__SlateRecord_uuid_h_15> = __SlateAlign4(
        unsafe {
            *{
                __slate_compound_0.0 = __SlateRecord_uuid_h_15 {
                    b: [
                        (0x5b1b31a1i32 & 0xffi32) as u8,
                        (0x5b1b31a1i32 >> 8i32 & 0xff) as u8,
                        (0x5b1b31a1i32 >> 16i32 & 0xff) as u8,
                        (0x5b1b31a1i32 >> 24i32 & 0xff) as u8,
                        (0x9562i32 & 0xffi32) as u8,
                        (0x9562i32 >> 8i32 & 0xff) as u8,
                        (0x11d2i32 & 0xffi32) as u8,
                        (0x11d2i32 >> 8i32 & 0xff) as u8,
                        142,
                        0x3f,
                        0x00,
                        160,
                        201,
                        0x69,
                        0x72,
                        0x3b,
                    ],
                };
                core::ptr::addr_of_mut!(__slate_compound_0.0)
            }
        },
    );
    let mut alloc: u64 = 0;
    let __v1: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.handle_protocol
                .unwrap()(
                handle,
                core::ptr::addr_of_mut!(proto.0),
                core::ptr::addr_of_mut!(image) as *mut *mut (),
            )
        }
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_835() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.handle_protocol,
                handle,
                core::ptr::addr_of_mut!(proto.0),
                efi64_zero_upper(
                    (core::ptr::addr_of_mut!(image) as *mut *mut ()) as *mut (),
                ),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2)
    };
    let mut status: u64 = __v1;
    if status != (EFI_SUCCESS as u64) {
        unsafe {
            efi_printk(
                c"\x013ERROR: Failed to get handle for LOADED_IMAGE_PROTOCOL\n".as_ptr(),
            )
        };
        return status;
    }
    status = unsafe {
        efi_allocate_pages(PARAM_SIZE as u64, core::ptr::addr_of_mut!(alloc), ULONG_MAX)
    };
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    let boot_params__0: *mut boot_params = unsafe {
        memset(alloc as *mut (), 0x0i32, PARAM_SIZE as u64) as *mut boot_params
    };
    let hdr: *mut setup_header = unsafe {
        core::ptr::addr_of_mut!((*boot_params__0).hdr)
    };
    // Assign the setup_header fields that the kernel actually cares about
    unsafe {
        (*hdr).root_flags = 1;
        (*hdr).vid_mode = 65535;
        (*hdr).type_of_loader = 0x21;
        (*hdr).initrd_addr_max = INT_MAX as u32;
    }
    // Convert unicode cmdline to ascii
    let cmdline_ptr: *mut i8 = unsafe { efi_convert_cmdline(image) };
    if cmdline_ptr.is_null() {
        unsafe { efi_free(PARAM_SIZE as u64, alloc) };
        return EFI_OUT_OF_RESOURCES;
    }
    unsafe {
        efi_set_u64_split(
            cmdline_ptr as u64,
            core::ptr::addr_of_mut!((*hdr).cmd_line_ptr),
            core::ptr::addr_of_mut!((*boot_params__0).ext_cmd_line_ptr),
        )
    };
    *bp = boot_params__0;
    EFI_SUCCESS as u64
}

fn add_e820ext(params: *mut boot_params, e820ext: *mut setup_data, nr_entries: u32) {
    unsafe {
        (*e820ext).r#type = SETUP_E820_EXT as u32;
        (*e820ext).len = (nr_entries as u64)
            .wrapping_mul(core::mem::size_of::<boot_e820_entry>() as u64) as u32;
        (*e820ext).next = 0;
    }
    let mut data: *mut setup_data = unsafe {
        ((*params).hdr.setup_data as u64) as *mut setup_data
    };
    while !data.is_null() && (unsafe { (*data).next }) != 0 {
        data = unsafe { ((*data).next as u64) as *mut setup_data };
    }
    if !data.is_null() {
        unsafe {
            (*data).next = e820ext as u64;
        }
    } else {
        unsafe {
            (*params).hdr.setup_data = e820ext as u64;
        }
    }
}

fn setup_e820(
    params: *mut boot_params,
    e820ext: *mut setup_data,
    e820ext_size: u32,
) -> u64 {
    let mut entry: *mut boot_e820_entry = unsafe {
        core::ptr::addr_of_mut!((*params).e820_table) as *mut boot_e820_entry
    };
    let efi__0: *mut efi_info = unsafe { core::ptr::addr_of_mut!((*params).efi_info) };
    let mut prev: *mut boot_e820_entry = core::ptr::null_mut::<boot_e820_entry>();
    let mut nr_entries: u32 = 0;
    let nr_desc: u32 = unsafe { (*efi__0).efi_memmap_size / (*efi__0).efi_memdesc_size };
    let mut i: i32 = 0;
    while (i as u32) < nr_desc {
        '__slate_continue_1: {
            let mut e820_type: u32 = 0;
            let mut m: u64 = unsafe { (*efi__0).efi_memmap as u64 };
            m |= (unsafe { (*efi__0).efi_memmap_hi as u64 }) << 32i32;
            let d: *mut __SlateRecord_efi_h_139 = unsafe {
                efi_memdesc_ptr__2!(m, (*efi__0).efi_memdesc_size, i)
            };
            match unsafe { (*d).r#type } {
                0 | 5 | 6 | 11..=13 => {
                    e820_type = E820_TYPE_RESERVED;
                }
                8 => {
                    e820_type = E820_TYPE_UNUSABLE;
                }
                9 => {
                    e820_type = E820_TYPE_ACPI;
                }
                1..=4 | 7 => {
                    if efi_soft_reserve_enabled()
                        && (unsafe { (*d).attribute }) & EFI_MEMORY_SP!() != 0 {
                        e820_type = E820_TYPE_SOFT_RESERVED;
                    } else {
                        e820_type = E820_TYPE_RAM;
                    }
                }
                10 => {
                    e820_type = E820_TYPE_NVS;
                }
                14 => {
                    e820_type = E820_TYPE_PMEM;
                }
                15 => {
                    if IS_ENABLED!() == 0 {
                        break '__slate_continue_1;
                    }
                    e820_type = E820_TYPE_RAM;
                    unsafe {
                        process_unaccepted_memory(
                            (*d).phys_addr,
                            (*d).phys_addr
                                .wrapping_add(PAGE_SIZE!().wrapping_mul((*d).num_pages)),
                        )
                    };
                }
                _ => {
                    break '__slate_continue_1;
                }
            }
            // Merge adjacent mappings
            if !prev.is_null() && (unsafe { (*prev).r#type }) == e820_type
                && unsafe { (*prev).addr.wrapping_add((*prev).size) == (*d).phys_addr } {
                unsafe {
                    (*prev).size = (*prev).size.wrapping_add((*d).num_pages << 12i32);
                }
            } else {
                if (nr_entries as u64) == ARRAY_SIZE__4!() {
                    let need: u32 = (nr_desc.wrapping_sub(i as u32) as u64)
                        .wrapping_mul(core::mem::size_of::<e820_entry>() as u64)
                        .wrapping_add(16) as u32;
                    if e820ext.is_null() || e820ext_size < need {
                        return EFI_BUFFER_TOO_SMALL;
                    }
                    // boot_params map full, switch to e820 extended
                    entry = unsafe {
                        core::ptr::addr_of_mut!((*e820ext).data) as *mut boot_e820_entry
                    };
                }
                unsafe {
                    (*entry).addr = (*d).phys_addr;
                    (*entry).size = (*d).num_pages << PAGE_SHIFT;
                    (*entry).r#type = e820_type;
                }
                let __v2: *mut boot_e820_entry = entry;
                entry = unsafe { __v2.add(1) };
                prev = __v2;
                nr_entries = nr_entries.wrapping_add(1);
            }
        }
        i += 1;
    }
    if (nr_entries as u64) > ARRAY_SIZE__6!() {
        let nr_e820ext: u32 = (nr_entries as u64).wrapping_sub(ARRAY_SIZE__5!()) as u32;
        add_e820ext(params, e820ext, nr_e820ext);
        nr_entries = nr_entries.wrapping_sub(nr_e820ext);
    }
    unsafe {
        (*params).e820_entries = nr_entries as u8;
    }
    EFI_SUCCESS as u64
}

fn alloc_e820ext(
    nr_desc: u32,
    e820ext: *mut *mut setup_data,
    e820ext_size: &mut u32,
) -> u64 {
    let size: u64 = 16u64
        .wrapping_add(
            (core::mem::size_of::<e820_entry>() as u64).wrapping_mul(nr_desc as u64),
        );
    if !unsafe { (*e820ext).is_null() } {
        if efi_is_native() {
            unsafe {
                (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).__slate_anon_0.free_pool
                    .unwrap()(*e820ext as *mut ())
            };
        } else {
            let mut __v0: u64;
            let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
            if __efi_nargs__3!() > 9 {
                unsafe { __compiletime_assert_838() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = unsafe {
                __efi64_thunk(
                    (*if efi_is_native() {
                        (*efi_system_table).__slate_anon_0.boottime
                    } else {
                        ((*efi_system_table).mixed_mode.boottime as u64)
                            as *mut efi_boot_services
                    }).mixed_mode.free_pool,
                    *e820ext,
                    __pad.0.as_mut_ptr(),
                )
            };
            __efi64_widen_efi_status(__v0);
        }
        unsafe {
            *e820ext = core::ptr::null_mut::<setup_data>();
        }
        *e820ext_size = 0;
    }
    let __v1: u64 = if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.allocate_pool
                .unwrap()(EFI_LOADER_DATA, size, e820ext as *mut *mut ())
        }
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_841() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.allocate_pool,
                EFI_LOADER_DATA,
                size,
                efi64_zero_upper((e820ext as *mut *mut ()) as *mut ()),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2)
    };
    let status: u64 = __v1;
    if status == (EFI_SUCCESS as u64) {
        *e820ext_size = size as u32;
    }
    status
}

fn allocate_e820(
    params: *mut boot_params,
    e820ext: *mut *mut setup_data,
    e820ext_size: &mut u32,
) -> u64 {
    let mut map: *mut efi_boot_memmap = core::ptr::null_mut::<efi_boot_memmap>();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(map) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || __free_efi_pool(__slate_cleanup_ptr_0 as *mut _),
    );
    let mut status: u64 = unsafe {
        efi_get_memory_map(core::ptr::addr_of_mut!(map), false)
    };
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    let nr_desc: u32 = unsafe { ((*map).map_size / (*map).desc_size) as u32 };
    if (nr_desc as u64) > ARRAY_SIZE__7!().wrapping_sub(EFI_MMAP_NR_SLACK_SLOTS as u64) {
        let nr_e820ext: u32 = (nr_desc as u64)
            .wrapping_sub(ARRAY_SIZE__3!())
            .wrapping_add(EFI_MMAP_NR_SLACK_SLOTS as u64) as u32;
        status = alloc_e820ext(nr_e820ext, e820ext, e820ext_size);
        if status != (EFI_SUCCESS as u64) {
            return status;
        }
    }
    if IS_ENABLED!() != 0 {
        return unsafe { allocate_unaccepted_bitmap(nr_desc, map) };
    }
    EFI_SUCCESS as u64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct exit_boot_struct {
    boot_params: *mut boot_params,
    efi: *mut efi_info,
}

impl exit_boot_struct {
    const ZERO: Self = Self {
        boot_params: core::ptr::null_mut(),
        efi: core::ptr::null_mut(),
    };
}

#[unsafe(link_section = ".text.slate_distinct.x86_stub.exit_boot_func")]
extern "C" fn exit_boot_func(map: *mut efi_boot_memmap, r#priv: *mut ()) -> u64 {
    let p: *mut exit_boot_struct = r#priv as *mut exit_boot_struct;
    let signature: *const i8 = (if efi_is_64bit() {
        c"EL64".as_ptr() as *mut i8
    } else {
        c"EL32".as_ptr() as *mut i8
    }) as *const i8;
    unsafe {
        memcpy(
            core::ptr::addr_of_mut!((*(*p).efi).efi_loader_signature) as *mut (),
            signature as *const (),
            core::mem::size_of::<u32>() as u64,
        )
    };
    unsafe {
        efi_set_u64_split(
            efi_system_table as u64,
            core::ptr::addr_of_mut!((*(*p).efi).efi_systab),
            core::ptr::addr_of_mut!((*(*p).efi).efi_systab_hi),
        )
    };
    unsafe {
        (*(*p).efi).efi_memdesc_size = (*map).desc_size as u32;
        (*(*p).efi).efi_memdesc_version = (*map).desc_ver;
    }
    unsafe {
        efi_set_u64_split(
            (core::ptr::addr_of_mut!((*map).map) as *mut __SlateRecord_efi_h_139) as u64,
            core::ptr::addr_of_mut!((*(*p).efi).efi_memmap),
            core::ptr::addr_of_mut!((*(*p).efi).efi_memmap_hi),
        )
    };
    unsafe {
        (*(*p).efi).efi_memmap_size = (*map).map_size as u32;
    }
    EFI_SUCCESS as u64
}

fn exit_boot(boot_params__0: *mut boot_params, handle: *mut ()) -> u64 {
    let mut e820ext: *mut setup_data = core::ptr::null_mut::<setup_data>();
    let mut e820ext_size: u32 = 0;
    let mut r#priv: exit_boot_struct = exit_boot_struct::ZERO;
    r#priv.boot_params = boot_params__0;
    r#priv.efi = unsafe { core::ptr::addr_of_mut!((*boot_params__0).efi_info) };
    let mut status: u64 = allocate_e820(
        boot_params__0,
        core::ptr::addr_of_mut!(e820ext),
        &mut e820ext_size,
    );
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    // Might as well exit boot services now
    status = unsafe {
        efi_exit_boot_services(
            handle,
            core::ptr::addr_of_mut!(r#priv) as *mut (),
            Some(exit_boot_func),
        )
    };
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    // Historic?
    unsafe {
        (*boot_params__0).alt_mem_k = (32i32 * 1024i32) as u32;
    }
    status = setup_e820(boot_params__0, e820ext, e820ext_size);
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    EFI_SUCCESS as u64
}

fn have_unsupported_snp_features() -> bool {
    let unsupported: u64 = snp_get_unsupported_features(sev_get_status());
    if unsupported != 0 {
        unsafe {
            efi_printk(
                c"\x013ERROR: Unsupported SEV-SNP features detected: 0x%llx\n".as_ptr(),
                unsupported,
            )
        };
        return true;
    }
    false
}

fn efi_get_seed(seed: *mut (), size: i32) {
    unsafe { efi_get_random_bytes(size as u64, seed as *mut u8) };
    // This only updates seed[0] when running on 32-bit, but in that case,
    // seed[1] is not used anyway, as there is no virtual KASLR on 32-bit.
    let __v0: u64 = unsafe { kaslr_get_random_long(c"EFI".as_ptr()) };
    unsafe {
        *(seed as *mut u64) ^= __v0;
    }
}

#[unsafe(link_section = ".text.slate_distinct.x86_stub.error")]
extern "C" fn error(str: *mut i8) {
    unsafe { efi_printk(c"\x014WARNING: Decompression failed: %s\n".as_ptr(), str) };
}

static mut cmdline_memmap_override: *const i8 = unsafe { core::mem::zeroed() };

fn parse_options(cmdline: *const i8) -> u64 {
    let mut i: i32 = 0;
    while (i as u64) < ARRAY_SIZE__11!() {
        let p: *const i8 = unsafe {
            strstr(cmdline, core::ptr::addr_of!(opts.0[i as usize]) as *const i8)
                as *const i8
        };
        if p == cmdline || p > cmdline && unsafe { isspace!(*p.offset(-1 as isize)) } {
            unsafe {
                cmdline_memmap_override = core::ptr::addr_of!(opts.0[i as usize])
                    as *const i8;
            }
            break;
        }
        i += 1;
    }
    unsafe { efi_parse_options(cmdline) }
}

static opts: __SlateAlign16<[[i8; 14]; 3]> = __SlateAlign16(
    [
        slate_support::__slate_chars(b"mem=\0\0\0\0\0\0\0\0\0\0"),
        slate_support::__slate_chars(b"memmap=\0\0\0\0\0\0\0"),
        slate_support::__slate_chars(b"hugepages=\0\0\0\0"),
    ],
);

fn efi_decompress_kernel(
    kernel_entry: &mut u64,
    boot_params__0: *mut boot_params,
) -> u64 {
    let mut virt_addr: u64 = LOAD_PHYSICAL_ADDR!() as u64;
    let mut addr: u64 = 0;
    let mut seed: [u32; 2] = {
        let mut __t0: [u32; 2] = unsafe { core::mem::zeroed() };
        __t0
    };
    unsafe {
        boot_params_ptr = boot_params__0;
    }
    // determine the required size of the allocation
    let mut __v0: u64;
    let __UNIQUE_ID_x__844: u64 = unsafe { output_len as u64 };
    let __UNIQUE_ID_y__845: u64 = unsafe { kernel_total_size };
    __v0 = if __UNIQUE_ID_x__844 > __UNIQUE_ID_y__845 {
        __UNIQUE_ID_x__844
    } else {
        __UNIQUE_ID_y__845
    };
    let alloc_size: u64 = __v0.wrapping_add(((1u64 << 21i32) as u64).wrapping_sub(1))
        & !((1u64 << 21i32) as u64).wrapping_sub(1);
    if IS_ENABLED__2!() != 0 && !unsafe { efi_nokaslr } {
        let range: u64 = ((KERNEL_IMAGE_SIZE - LOAD_PHYSICAL_ADDR!()) as u64)
            .wrapping_sub(unsafe { kernel_total_size });
        efi_get_seed(
            seed.as_mut_ptr() as *mut (),
            core::mem::size_of::<[u32; 2]>() as i32,
        );
        virt_addr = virt_addr.wrapping_add(range.wrapping_mul(seed[1] as u64) >> 32i32);
        virt_addr &= !(CONFIG_PHYSICAL_ALIGN - 1) as u64;
        // Older Dell systems with AMI UEFI firmware v2.0 may hang
        // while decompressing the kernel if physical address
        // randomization is enabled.
        //
        // https://bugzilla.kernel.org/show_bug.cgi?id=218173
        if (unsafe { (*efi_system_table).__slate_anon_0.hdr.revision })
            <= (EFI_2_00_SYSTEM_TABLE_REVISION as u32)
            && (unsafe {
                memcmp(
                    efistub_fw_vendor() as *const (),
                    core::ptr::addr_of!(ami.0) as *const (),
                    core::mem::size_of::<[u16; 20]>() as u64,
                )
            }) == 0 {
            unsafe {
                efi_printk(
                    c"\x017DEBUG: AMI firmware v2.0 or older detected - disabling physical KASLR\n"
                        .as_ptr(),
                )
            };
            seed[0] = 0;
        } else {
            if !unsafe { cmdline_memmap_override.is_null() } {
                unsafe {
                    efi_printk(
                        c"\x016%s detected on the kernel command line - disabling physical KASLR\n"
                            .as_ptr(),
                        cmdline_memmap_override,
                    )
                };
                seed[0] = 0;
            }
        }
        unsafe {
            (*boot_params__0).hdr.loadflags = (((*boot_params__0).hdr.loadflags as i32)
                | KASLR_FLAG) as u8;
        }
    }
    let status: u64 = unsafe {
        efi_random_alloc(
            alloc_size,
            CONFIG_PHYSICAL_ALIGN as u64,
            core::ptr::addr_of_mut!(addr),
            seed[0] as u64,
            EFI_LOADER_CODE,
            LOAD_PHYSICAL_ADDR!() as u64,
            if efi_is_64bit() { !0u64 } else { (!0u32 as u32) as u64 },
        )
    };
    if status != (EFI_SUCCESS as u64) {
        return status;
    }
    let entry: u64 = unsafe {
        decompress_kernel((addr as *mut ()) as *mut u8, virt_addr, Some(error))
    };
    if entry == ULONG_MAX {
        unsafe { efi_free(alloc_size, addr) };
        return EFI_LOAD_ERROR;
    }
    *kernel_entry = addr.wrapping_add(entry);
    let __v1: u64 = efi_adjust_memory_range_protection(
        addr,
        unsafe { kernel_text_size },
    );
    if __v1 != 0 {
        __v1
    } else {
        efi_adjust_memory_range_protection(
            addr.wrapping_add(unsafe { kernel_inittext_offset }),
            unsafe { kernel_inittext_size },
        )
    }
}

static ami: __SlateAlign16<[u16; 20]> = __SlateAlign16(
    [
        65u16, 109u16, 101u16, 114u16, 105u16, 99u16, 97u16, 110u16, 32u16, 77u16,
        101u16, 103u16, 97u16, 116u16, 114u16, 101u16, 110u16, 100u16, 115u16, 0u16,
    ],
);

fn enter_kernel(kernel_addr: u64, boot_params__0: *mut boot_params) {
    // enter decompressed kernel with boot_params pointer in RSI/ESI
    unsafe {
        core::arch::asm!(
            "jmp *{0:r}",
            in(reg) kernel_addr,
            in("si") boot_params__0,
            options(nostack, att_syntax),
        );
    }
    barrier_before_unreachable!();
    unsafe { core::hint::unreachable_unchecked() };
}

// On success, this routine will jump to the relocated image directly and never
// return.  On failure, it will exit to the firmware via efi_exit() instead of
// returning.
#[unsafe(no_mangle)]
extern "C" fn efi_stub_entry(
    handle: *mut (),
    sys_table_arg: *mut __SlateRecord_efi_h_518,
    mut boot_params__0: *mut boot_params,
) {
    let mut __slate_compound_0: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_1: __SlateAlign4<__SlateRecord_uuid_h_15> = unsafe {
        core::mem::zeroed()
    };
    let mut guid: __SlateAlign4<__SlateRecord_uuid_h_15> = __SlateAlign4(
        unsafe {
            *{
                __slate_compound_0.0 = __SlateRecord_uuid_h_15 {
                    b: [
                        (0xf4560cf6u32 & 0xffu32) as u8,
                        (0xf4560cf6u32 >> 8i32 & 0xff) as u8,
                        (0xf4560cf6u32 >> 16i32 & 0xff) as u8,
                        (0xf4560cf6u32 >> 24i32 & 0xff) as u8,
                        (0x40eci32 & 0xffi32) as u8,
                        (0x40eci32 >> 8i32 & 0xff) as u8,
                        (0x4b4ai32 & 0xffi32) as u8,
                        (0x4b4ai32 >> 8i32 & 0xff) as u8,
                        161,
                        146,
                        191,
                        0x1d,
                        0x57,
                        208,
                        177,
                        137,
                    ],
                };
                core::ptr::addr_of_mut!(__slate_compound_0.0)
            }
        },
    );
    let mut initrd: *const linux_efi_initrd = core::ptr::null::<linux_efi_initrd>();
    let mut kernel_entry: u64 = 0;
    let mut status: u64 = 0;
    unsafe {
        efi_system_table = sys_table_arg as *const __SlateRecord_efi_h_518;
    }
    // Check if we were booted by the EFI firmware
    if (unsafe { (*efi_system_table).__slate_anon_0.hdr.signature })
        != EFI_SYSTEM_TABLE_SIGNATURE {
        efi_exit(handle, EFI_INVALID_PARAMETER);
        unsafe { core::hint::unreachable_unchecked() };
    }
    if IS_ENABLED__2!() == 0 || boot_params__0.is_null() {
        status = efi_allocate_bootparams(handle, &mut boot_params__0);
        if status != (EFI_SUCCESS as u64) {
            efi_exit(handle, status);
            unsafe { core::hint::unreachable_unchecked() };
        }
    }
    let hdr: *mut setup_header = unsafe {
        core::ptr::addr_of_mut!((*boot_params__0).hdr)
    };
    if have_unsupported_snp_features() {
        efi_exit(handle, EFI_UNSUPPORTED);
        unsafe { core::hint::unreachable_unchecked() };
    }
    if IS_ENABLED__2!() != 0 {
        unsafe {
            efi_dxe_table = get_efi_config_table(
                *{
                    __slate_compound_1.0 = __SlateRecord_uuid_h_15 {
                        b: [
                            (0x05ad34bai32 & 0xffi32) as u8,
                            (0x05ad34bai32 >> 8i32 & 0xff) as u8,
                            (0x05ad34bai32 >> 16i32 & 0xff) as u8,
                            (0x05ad34bai32 >> 24i32 & 0xff) as u8,
                            (0x6f02i32 & 0xffi32) as u8,
                            (0x6f02i32 >> 8i32 & 0xff) as u8,
                            (0x4214i32 & 0xffi32) as u8,
                            (0x4214i32 >> 8i32 & 0xff) as u8,
                            149,
                            0x2e,
                            0x4d,
                            160,
                            0x39,
                            142,
                            0x2b,
                            185,
                        ],
                    };
                    core::ptr::addr_of_mut!(__slate_compound_1.0)
                },
            ) as *const efi_dxe_services_table;
        }
        if !unsafe { efi_dxe_table.is_null() }
            && (unsafe { (*efi_dxe_table).__slate_anon_0.hdr.signature })
                != EFI_DXE_SERVICES_TABLE_SIGNATURE {
            unsafe {
                efi_printk(
                    c"\x014WARNING: Ignoring DXE services table: invalid signature\n"
                        .as_ptr(),
                )
            };
            unsafe {
                efi_dxe_table = core::ptr::null::<efi_dxe_services_table>();
            }
        }
    }
    // grab the memory attributes protocol if it exists
    if efi_is_native() {
        unsafe {
            (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).__slate_anon_0.locate_protocol
                .unwrap()(
                core::ptr::addr_of_mut!(guid.0),
                core::ptr::null_mut::<()>(),
                core::ptr::addr_of_mut!(memattr) as *mut *mut (),
            )
        };
    } else {
        let mut __v2: u64;
        let mut __pad: __SlateAlign16<[u64; 3]> = __SlateAlign16([0u64; 3]);
        if __efi_nargs!() > 9 {
            unsafe { __compiletime_assert_846() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v2 = unsafe {
            __efi64_thunk(
                (*if efi_is_native() {
                    (*efi_system_table).__slate_anon_0.boottime
                } else {
                    ((*efi_system_table).mixed_mode.boottime as u64)
                        as *mut efi_boot_services
                }).mixed_mode.locate_protocol,
                core::ptr::addr_of_mut!(guid.0),
                core::ptr::null_mut::<()>(),
                efi64_zero_upper(
                    (core::ptr::addr_of_mut!(memattr) as *mut *mut ()) as *mut (),
                ),
                __pad.0.as_mut_ptr(),
            )
        };
        __efi64_widen_efi_status(__v2);
    }
    status = unsafe { efi_setup_5level_paging() };
    '__slate_break_3: {
        if status != (EFI_SUCCESS as u64) {
            unsafe {
                efi_printk(c"\x013ERROR: efi_setup_5level_paging() failed!\n".as_ptr())
            };
        } else {
            if IS_ENABLED!() == 0 {
                let cmdline_paddr: u64 = (unsafe { (*hdr).cmd_line_ptr as u64 })
                    | (unsafe { (*boot_params__0).ext_cmd_line_ptr as u64 }) << 32i32;
                status = parse_options((cmdline_paddr as *mut i8) as *const i8);
                if status != (EFI_SUCCESS as u64) {
                    unsafe {
                        efi_printk(c"\x013ERROR: Failed to parse options\n".as_ptr())
                    };
                    break '__slate_break_3;
                }
            }
            if (unsafe { efi_mem_encrypt }) > 0 {
                unsafe {
                    (*hdr).xloadflags = (((*hdr).xloadflags as i32) | XLF_MEM_ENCRYPTION)
                        as u16;
                }
            }
            status = efi_decompress_kernel(&mut kernel_entry, boot_params__0);
            if status != (EFI_SUCCESS as u64) {
                unsafe {
                    efi_printk(c"\x013ERROR: Failed to decompress kernel\n".as_ptr())
                };
            } else {
                // At this point, an initrd may already have been loaded by the
                // bootloader and passed via bootparams. We permit an initrd loaded
                // from the LINUX_EFI_INITRD_MEDIA_GUID device path to supersede it.
                //
                // If the device path is not present, any command-line initrd=
                // arguments will be processed only if image is not NULL, which will be
                // the case only if we were loaded via the PE entry point.
                status = unsafe {
                    efi_load_initrd(
                        image,
                        (*hdr).initrd_addr_max as u64,
                        ULONG_MAX,
                        core::ptr::addr_of_mut!(initrd),
                    )
                };
                if status == (EFI_SUCCESS as u64) {
                    if !initrd.is_null() && (unsafe { (*initrd).size }) > 0 {
                        unsafe {
                            efi_set_u64_split(
                                (*initrd).base,
                                core::ptr::addr_of_mut!((*hdr).ramdisk_image),
                                core::ptr::addr_of_mut!((*boot_params__0).ext_ramdisk_image),
                            )
                        };
                        unsafe {
                            efi_set_u64_split(
                                (*initrd).size,
                                core::ptr::addr_of_mut!((*hdr).ramdisk_size),
                                core::ptr::addr_of_mut!((*boot_params__0).ext_ramdisk_size),
                            )
                        };
                    }
                    // If the boot loader gave us a value for secure_boot then we use that,
                    // otherwise we ask the BIOS.
                    if (unsafe { (*boot_params__0).secure_boot as i32 })
                        == (efi_secureboot_mode_unset as i32) {
                        unsafe {
                            (*boot_params__0).secure_boot = efi_get_secureboot() as u8;
                        }
                    }
                    // Ask the firmware to clear memory on unclean shutdown
                    efi_enable_reset_attack_mitigation();
                    unsafe { efi_random_get_seed() };
                    unsafe { efi_retrieve_eventlog() };
                    setup_graphics(boot_params__0);
                    setup_efi_pci(boot_params__0);
                    setup_quirks(boot_params__0);
                    setup_unaccepted_memory();
                    status = exit_boot(boot_params__0, handle);
                    if status != (EFI_SUCCESS as u64) {
                        unsafe {
                            efi_printk(c"\x013ERROR: exit_boot() failed!\n".as_ptr())
                        };
                    } else {
                        // Call the SEV init code while still running with the firmware's
                        // GDT/IDT, so #VC exceptions will be handled by EFI.
                        sev_enable(boot_params__0);
                        unsafe { efi_5level_switch() };
                        enter_kernel(kernel_entry, boot_params__0);
                        unsafe { core::hint::unreachable_unchecked() };
                    }
                }
            }
        }
    }
    unsafe { efi_printk(c"\x013ERROR: efi_stub_entry() failed!\n".as_ptr()) };
    efi_exit(handle, status);
    unsafe { core::hint::unreachable_unchecked() };
}

#[unsafe(no_mangle)]
extern "win64" fn efi_pe_entry(
    handle: *mut (),
    sys_table_arg: *mut __SlateRecord_efi_h_518,
) -> u64 {
    efi_stub_entry(handle, sys_table_arg, core::ptr::null_mut::<boot_params>());
    unsafe { core::hint::unreachable_unchecked() };
    unsafe { core::mem::zeroed() }
}

#[unsafe(no_mangle)]
extern "C" fn efi_handover_entry(
    handle: *mut (),
    sys_table_arg: *mut __SlateRecord_efi_h_518,
    boot_params__0: *mut boot_params,
) {
    unsafe {
        memset(
            core::ptr::addr_of_mut!(_bss) as *mut (),
            0i32,
            ((core::ptr::addr_of_mut!(_ebss) as *mut i8)
                .offset_from((core::ptr::addr_of_mut!(_bss) as *mut i8) as *mut i8)
                as i64) as u64,
        )
    };
    efi_stub_entry(handle, sys_table_arg, boot_params__0);
    unsafe { core::hint::unreachable_unchecked() };
}
