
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
//! fs/dcache.c
//!
//! Complete reimplementation
//! (C) 1997 Thomas Schoebel-Theuer,
//! with heavy changes by Linus Torvalds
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
//! # chars in a path name including nul
//! Internal kernel timer frequency
//! casts are necessary for constants, because we never know how for sure
//! how U/UL/ULL map to __u16, __u32, __u64. At least not in a portable way.
//! issue num suppressed message on exit
//! New user namespace
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
//! This counts to 15. Any more, it will return 16th argument.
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
//! Sign Flag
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
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! warning conditions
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
//! Check at compile time that something is of a particular type.
//! Always evaluates to 1 so you may use it easily in comparisons.
//! Prevent speculative execution past this barrier.
//! const_*() definitions provide good compile-time optimizations when
//! the passed arguments can be resolved at compile time.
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
//! Operation not permitted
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
//! @a is a power of 2 value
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
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
//! u64_to_user_ptr - cast a pointer passed as u64 from user space to void __user *
//! @x: The u64 value from user space, usually via IOCTL
//!
//! u64_to_user_ptr() simply casts a pointer passed as u64 from user space to void
//! __user * correctly. Using this lets us get rid of all the tiresome casts.
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! LIST_HEAD_INIT - initialize a &struct list_head's links to point to itself
//! @name: name of the list_head
//! used to decode ioctl numbers..
//! The inline keyword gives the compiler room to decide to inline, or
//! not inline a function as it sees best.  However, as these functions
//! are called in both __init and non-__init functions, if they are not
//! inlined we will end up with a section mismatch error (of the type of
//! freeable items not being freed).  So we must use __always_inline here
//! to fix the problem.  If other functions in the future also end up in
//! this situation they will also need to be annotated as __always_inline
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
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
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
//! A writer holds the lock
//! Convenience macros for the sake of set_current_state:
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
//! Values for SRCU Tree srcu_data ->srcu_reader_flavor, but also used by rcutorture.
//! Suits me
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
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! return the ->next pointer of a list_head in an rcu safe
//! way, we must not access it directly
//! 6 because 6 should be plenty and struct tlb_state will fit in two cache
//! lines.
//! The 'typeof' will create at _least_ a 32-bit type, but
//!
//! will happily also take a bigger type and the 'shrl' will
//!
//! clear the upper bits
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
//! Keep the same order as in fs/proc/proc_sysctl.c
//! Bits set in the VMA until the stack is in its final location
//! return the first ptr or next element in an RCU protected list
//! Keep unconverted code working
//! used to be O_SYNC, see below
//! Valid hint values for F_{GET,SET}_RW_HINT. 0 is "not set", or can be
//! used to clear any hints previously set.
//! Gives us 8 prio classes with 13-bits of data for each class
//! per-IO O_SYNC
//! number of env pointers
//! hlist_nulls_first_rcu - returns the first element of the hash list.
//! @head: the head of the list.
//! IN_* from inotfy.h lines up EXACTLY with FS_*, this is so we can easily
//! convert between them.  dnotify only needs conversion at watch creation
//! so no perf loss there.  fanotify isn't defined yet, so it can use the
//! wholes if it needs more events.
//! modes for vm.memfd_noexec sysctl
//! These values are stored in task->ptrace_message
//! by ptrace_stop to describe the current syscall-stop.
//! SEIZE used, enable new behavior
//! Rule structure sizes -- if these change, different AUDIT_ADD and
//! AUDIT_LIST commands must be implemented.
//! a child being created
//! This is a list of *what* is being read, not *how* nor *where*.
//! ld/ldx fields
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
//! Define a list of socket types which can be the argument for
//! skc_to_*_sock() helpers. All these sockets should have
//! sock_common as the first argument in its memory layout.
//! BTF_KIND_INT is followed by a u32 and the following
//! is the 32 bits arrangement:
//! Generate SD flag indexes
//! Currently, the max observed size in the kernel code is
//! JUMP_LABEL_NOP_SIZE/RELATIVEJUMP_SIZE, which are 5.
//! Raise it if needed.
//! should be >= TASK_COMM_LEN
//! in linux/sched.h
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
//! Choose 31 as it makes rqspinlock_held cacheline-aligned.
//! bpf_type_flag contains a set of flags that are applicable to the values of
//! arg_type, ret_type and reg_type. For example, a pointer value may be null,
//! or a memory is read-only. We classify types into two categories: base types
//! and extended types. Extended types are base types combined with a type flag.
//!
//! Currently there are no more than 32 base types in arg_type, ret_type and
//! reg_types.
//! See the comment in asm-generic/io.h about ioremap_np().
//! 8237 DMA controllers
//! We are using top down, so it is safe to use 0 here
//! These are specified by iBCS2
//! Epoll event masks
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
// Note the missing underscores.
//
//   gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-noinline-function-attribute
// clang: mentioned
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
// gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html#index-used-function-attribute
// gcc: https://gcc.gnu.org/onlinedocs/gcc/Common-Variable-Attributes.html#index-used-variable-attribute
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
// sizeof_field() - Report the size of a struct field in bytes
//
// @TYPE: The structure containing the field of interest
// @MEMBER: The field to return the size of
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
// # chars in an extended attribute name
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
// SCHED_ISO: reserved but not implemented yet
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
// longword load with zeropad on fault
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
// N 32-bit words worth of info
// N 32-bit bug flags
// "tsc" Time Stamp Counter
// "sse"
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
// Atomic operations are already serializing on x86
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
// No such device or address
// Argument list too long
// Try again
// Permission denied
// Bad address
// No such device
// Text file busy
// No space left on device
// Math result not representable
// Value too large for defined data type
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
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
// for_each_cpu - iterate over every cpu in a mask
// @cpu: the (optionally unsigned) integer iterator
// @mask: the cpumask pointer
//
// After the loop, cpu is >= nr_cpu_ids.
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
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// disable sas during sighandling
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// Writer mask
// Remapping rwlock architecture specific functions to the corresponding
// queued rwlock functions.
// Same as rb_first(), but O(1)
// srcu_read_lock().
// srcu_read_lock_nmisafe().
// 					0x4		// SRCU-lite is no longer with us.
// srcu_read_lock_fast(), also NMI-safe.
// srcu_read_lock_fast_updown().
// Don't call further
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
// Currently stuck as a macro due to indirect forward reference to
// linux/mmzone.h's __section_mem_map_addr() definition:
// All top-level MITIGATION_PAGE_TABLE_ISOLATION page tables are order-1 pages
// (8k-aligned and 8k in size).  The kernel one is at the beginning 4k and
// the user one is in the last 4k.  To switch between them, you
// just need to flip the 12th bit in their addresses.
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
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
// hlist_nulls_next_rcu - returns the element of the list after @node.
// @node: element of the list.
// hlist_nulls_pprev_rcu - returns the dereferenced pprev of @node.
// @node: element of the list.
// PT_TRACE_* event enable flags
// On most systems we can tell if a syscall is a success based on if the retval
// is an error value.  On some systems like ia64 and powerpc they have different
// indicators of success/failure and must define their own.
// double word (64-bit)
// 1 << 13
// insn[0].src_reg:  BPF_PSEUDO_FUNC
// insn[0].imm:      insn offset to the func
// insn[1].imm:      0
// insn[0].off:      0
// insn[1].off:      0
// ldimm64 rewrite:  address of the function
// verifier type:    PTR_TO_FUNC.
// The description below is an attempt at providing documentation to eBPF
// developers about the multiple available eBPF helper functions. It can be
// parsed and used to produce a manual page. The workflow is the following,
// and requires the rst2man utility:
//
//     $ ./scripts/bpf_doc.py  *             --filename include/uapi/linux/bpf.h > /tmp/bpf-helpers.rst
//     $ rst2man /tmp/bpf-helpers.rst > /tmp/bpf-helpers.7
//     $ man /tmp/bpf-helpers.7
//
// Note that in order to produce this external documentation, some RST
// formatting is used in the descriptions to get "bold" and "italics" in
// manual pages. Also note that the few trailing white spaces are
// intentional, removing them would break paragraphs for rst2man.
//
// Start of BPF helper function descriptions:
//
// void *bpf_map_lookup_elem(struct bpf_map *map, const void *key)
// 	Description
// 		Perform a lookup in *map* for an entry associated to *key*.
// 	Return
// 		Map value associated to *key*, or **NULL** if no entry was
// 		found.
//
// long bpf_map_update_elem(struct bpf_map *map, const void *key, const void *value, u64 flags)
// 	Description
// 		Add or update the value of the entry associated to *key* in
// 		*map* with *value*. *flags* is one of:
//
// 		**BPF_NOEXIST**
// 			The entry for *key* must not exist in the map.
// 		**BPF_EXIST**
// 			The entry for *key* must already exist in the map.
// 		**BPF_ANY**
// 			No condition on the existence of the entry for *key*.
//
// 		Flag value **BPF_NOEXIST** cannot be used for maps of types
// 		**BPF_MAP_TYPE_ARRAY** or **BPF_MAP_TYPE_PERCPU_ARRAY**  (all
// 		elements always exist), the helper would return an error.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_delete_elem(struct bpf_map *map, const void *key)
// 	Description
// 		Delete entry with *key* from *map*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		For tracing programs, safely attempt to read *size* bytes from
// 		kernel space address *unsafe_ptr* and store the data in *dst*.
//
// 		Generally, use **bpf_probe_read_user**\ () or
// 		**bpf_probe_read_kernel**\ () instead.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_ktime_get_ns(void)
// 	Description
// 		Return the time elapsed since system boot, in nanoseconds.
// 		Does not include time the system was suspended.
// 		See: **clock_gettime**\ (**CLOCK_MONOTONIC**)
// 	Return
// 		Current *ktime*.
//
// long bpf_trace_printk(const char *fmt, u32 fmt_size, ...)
// 	Description
// 		This helper is a "printk()-like" facility for debugging. It
// 		prints a message defined by format *fmt* (of size *fmt_size*)
// 		to file *\/sys/kernel/tracing/trace* from TraceFS, if
// 		available. It can take up to three additional **u64**
// 		arguments (as an eBPF helpers, the total number of arguments is
// 		limited to five).
//
// 		Each time the helper is called, it appends a line to the trace.
// 		Lines are discarded while *\/sys/kernel/tracing/trace* is
// 		open, use *\/sys/kernel/tracing/trace_pipe* to avoid this.
// 		The format of the trace is customizable, and the exact output
// 		one will get depends on the options set in
// 		*\/sys/kernel/tracing/trace_options* (see also the
// 		*README* file under the same directory). However, it usually
// 		defaults to something like:
//
// 		::
//
// 			telnet-470   [001] .N.. 419421.045894: 0x00000001: <formatted msg>
//
// 		In the above:
//
// 			* ``telnet`` is the name of the current task.
// 			* ``470`` is the PID of the current task.
// 			* ``001`` is the CPU number on which the task is
// 			  running.
// 			* In ``.N..``, each character refers to a set of
// 			  options (whether irqs are enabled, scheduling
// 			  options, whether hard/softirqs are running, level of
// 			  preempt_disabled respectively). **N** means that
// 			  **TIF_NEED_RESCHED** and **PREEMPT_NEED_RESCHED**
// 			  are set.
// 			* ``419421.045894`` is a timestamp.
// 			* ``0x00000001`` is a fake value used by BPF for the
// 			  instruction pointer register.
// 			* ``<formatted msg>`` is the message formatted with
// 			  *fmt*.
//
// 		The conversion specifiers supported by *fmt* are similar, but
// 		more limited than for printk(). They are **%d**, **%i**,
// 		**%u**, **%x**, **%ld**, **%li**, **%lu**, **%lx**, **%lld**,
// 		**%lli**, **%llu**, **%llx**, **%p**, **%s**. No modifier (size
// 		of field, padding with zeroes, etc.) is available, and the
// 		helper will return **-EINVAL** (but print nothing) if it
// 		encounters an unknown specifier.
//
// 		Also, note that **bpf_trace_printk**\ () is slow, and should
// 		only be used for debugging purposes. For this reason, a notice
// 		block (spanning several lines) is printed to kernel logs and
// 		states that the helper should not be used "for production use"
// 		the first time this helper is used (or more precisely, when
// 		**trace_printk**\ () buffers are allocated). For passing values
// 		to user space, perf events should be preferred.
// 	Return
// 		The number of bytes written to the buffer, or a negative error
// 		in case of failure.
//
// u32 bpf_get_prandom_u32(void)
// 	Description
// 		Get a pseudo-random number.
//
// 		From a security point of view, this helper uses its own
// 		pseudo-random internal state, and cannot be used to infer the
// 		seed of other random functions in the kernel. However, it is
// 		essential to note that the generator used by the helper is not
// 		cryptographically secure.
// 	Return
// 		A random 32-bit unsigned value.
//
// u32 bpf_get_smp_processor_id(void)
// 	Description
// 		Get the SMP (symmetric multiprocessing) processor id. Note that
// 		all programs run with migration disabled, which means that the
// 		SMP processor id is stable during all the execution of the
// 		program.
// 	Return
// 		The SMP id of the processor running the program.
// 	Attributes
// 		__bpf_fastcall
//
// long bpf_skb_store_bytes(struct sk_buff *skb, u32 offset, const void *from, u32 len, u64 flags)
// 	Description
// 		Store *len* bytes from address *from* into the packet
// 		associated to *skb*, at *offset*. The *flags* are a combination
// 		of the following values:
//
// 		**BPF_F_RECOMPUTE_CSUM**
// 			Automatically update *skb*\ **->csum** after storing the
// 			bytes.
// 		**BPF_F_INVALIDATE_HASH**
// 			Set *skb*\ **->hash**, *skb*\ **->swhash** and *skb* * 			**->l4hash** to 0.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_l3_csum_replace(struct sk_buff *skb, u32 offset, u64 from, u64 to, u64 size)
// 	Description
// 		Recompute the layer 3 (e.g. IP) checksum for the packet
// 		associated to *skb*. Computation is incremental, so the helper
// 		must know the former value of the header field that was
// 		modified (*from*), the new value of this field (*to*), and the
// 		number of bytes (2 or 4) for this field, stored in *size*.
// 		Alternatively, it is possible to store the difference between
// 		the previous and the new values of the header field in *to*, by
// 		setting *from* and *size* to 0. For both methods, *offset*
// 		indicates the location of the IP checksum within the packet.
//
// 		This helper works in combination with **bpf_csum_diff**\ (),
// 		which does not update the checksum in-place, but offers more
// 		flexibility and can handle sizes larger than 2 or 4 for the
// 		checksum to update.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_l4_csum_replace(struct sk_buff *skb, u32 offset, u64 from, u64 to, u64 flags)
// 	Description
// 		Recompute the layer 4 (e.g. TCP, UDP or ICMP) checksum for the
// 		packet associated to *skb*. Computation is incremental, so the
// 		helper must know the former value of the header field that was
// 		modified (*from*), the new value of this field (*to*), and the
// 		number of bytes (2 or 4) for this field, stored on the lowest
// 		four bits of *flags*. Alternatively, it is possible to store
// 		the difference between the previous and the new values of the
// 		header field in *to*, by setting *from* and the four lowest
// 		bits of *flags* to 0. For both methods, *offset* indicates the
// 		location of the IP checksum within the packet. In addition to
// 		the size of the field, *flags* can be added (bitwise OR) actual
// 		flags. With **BPF_F_MARK_MANGLED_0**, a null checksum is left
// 		untouched (unless **BPF_F_MARK_ENFORCE** is added as well), and
// 		for updates resulting in a null checksum the value is set to
// 		**CSUM_MANGLED_0** instead. Flag **BPF_F_PSEUDO_HDR** indicates
// 		that the modified header field is part of the pseudo-header.
// 		Flag **BPF_F_IPV6** should be set for IPv6 packets.
//
// 		This helper works in combination with **bpf_csum_diff**\ (),
// 		which does not update the checksum in-place, but offers more
// 		flexibility and can handle sizes larger than 2 or 4 for the
// 		checksum to update.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_tail_call(void *ctx, struct bpf_map *prog_array_map, u32 index)
// 	Description
// 		This special helper is used to trigger a "tail call", or in
// 		other words, to jump into another eBPF program. The same stack
// 		frame is used (but values on stack and in registers for the
// 		caller are not accessible to the callee). This mechanism allows
// 		for program chaining, either for raising the maximum number of
// 		available eBPF instructions, or to execute given programs in
// 		conditional blocks. For security reasons, there is an upper
// 		limit to the number of successive tail calls that can be
// 		performed.
//
// 		Upon call of this helper, the program attempts to jump into a
// 		program referenced at index *index* in *prog_array_map*, a
// 		special map of type **BPF_MAP_TYPE_PROG_ARRAY**, and passes
// 		*ctx*, a pointer to the context.
//
// 		If the call succeeds, the kernel immediately runs the first
// 		instruction of the new program. This is not a function call,
// 		and it never returns to the previous program. If the call
// 		fails, then the helper has no effect, and the caller continues
// 		to run its subsequent instructions. A call can fail if the
// 		destination program for the jump does not exist (i.e. *index*
// 		is superior to the number of entries in *prog_array_map*), or
// 		if the maximum number of tail calls has been reached for this
// 		chain of programs. This limit is defined in the kernel by the
// 		macro **MAX_TAIL_CALL_CNT** (not accessible to user space),
// 		which is currently set to 33.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_clone_redirect(struct sk_buff *skb, u32 ifindex, u64 flags)
// 	Description
// 		Clone and redirect the packet associated to *skb* to another
// 		net device of index *ifindex*. Both ingress and egress
// 		interfaces can be used for redirection. The **BPF_F_INGRESS**
// 		value in *flags* is used to make the distinction (ingress path
// 		is selected if the flag is present, egress path otherwise).
// 		This is the only flag supported for now.
//
// 		In comparison with **bpf_redirect**\ () helper,
// 		**bpf_clone_redirect**\ () has the associated cost of
// 		duplicating the packet buffer, but this can be executed out of
// 		the eBPF program. Conversely, **bpf_redirect**\ () is more
// 		efficient, but it is handled through an action code where the
// 		redirection happens only after the eBPF program has returned.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure. Positive
// 		error indicates a potential drop or congestion in the target
// 		device. The particular positive error codes are not defined.
//
// u64 bpf_get_current_pid_tgid(void)
// 	Description
// 		Get the current pid and tgid.
// 	Return
// 		A 64-bit integer containing the current tgid and pid, and
// 		created as such:
// 		*current_task*\ **->tgid << 32 \|**
// 		*current_task*\ **->pid**.
//
// u64 bpf_get_current_uid_gid(void)
// 	Description
// 		Get the current uid and gid.
// 	Return
// 		A 64-bit integer containing the current GID and UID, and
// 		created as such: *current_gid* **<< 32 \|** *current_uid*.
//
// long bpf_get_current_comm(void *buf, u32 size_of_buf)
// 	Description
// 		Copy the **comm** attribute of the current task into *buf* of
// 		*size_of_buf*. The **comm** attribute contains the name of
// 		the executable (excluding the path) for the current task. The
// 		*size_of_buf* must be strictly positive. On success, the
// 		helper makes sure that the *buf* is NUL-terminated. On failure,
// 		it is filled with zeroes.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u32 bpf_get_cgroup_classid(struct sk_buff *skb)
// 	Description
// 		Retrieve the classid for the current task, i.e. for the net_cls
// 		cgroup to which *skb* belongs.
//
// 		This helper can be used on TC egress path, but not on ingress.
//
// 		The net_cls cgroup provides an interface to tag network packets
// 		based on a user-provided identifier for all traffic coming from
// 		the tasks belonging to the related cgroup. See also the related
// 		kernel documentation, available from the Linux sources in file
// 		*Documentation/admin-guide/cgroup-v1/net_cls.rst*.
//
// 		The Linux kernel has two versions for cgroups: there are
// 		cgroups v1 and cgroups v2. Both are available to users, who can
// 		use a mixture of them, but note that the net_cls cgroup is for
// 		cgroup v1 only. This makes it incompatible with BPF programs
// 		run on cgroups, which is a cgroup-v2-only feature (a socket can
// 		only hold data for one version of cgroups at a time).
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_CGROUP_NET_CLASSID** configuration option set to
// 		"**y**" or to "**m**".
// 	Return
// 		The classid, or 0 for the default unconfigured classid.
//
// long bpf_skb_vlan_push(struct sk_buff *skb, __be16 vlan_proto, u16 vlan_tci)
// 	Description
// 		Push a *vlan_tci* (VLAN tag control information) of protocol
// 		*vlan_proto* to the packet associated to *skb*, then update
// 		the checksum. Note that if *vlan_proto* is different from
// 		**ETH_P_8021Q** and **ETH_P_8021AD**, it is considered to
// 		be **ETH_P_8021Q**.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_vlan_pop(struct sk_buff *skb)
// 	Description
// 		Pop a VLAN header from the packet associated to *skb*.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_get_tunnel_key(struct sk_buff *skb, struct bpf_tunnel_key *key, u32 size, u64 flags)
// 	Description
// 		Get tunnel metadata. This helper takes a pointer *key* to an
// 		empty **struct bpf_tunnel_key** of **size**, that will be
// 		filled with tunnel metadata for the packet associated to *skb*.
// 		The *flags* can be set to **BPF_F_TUNINFO_IPV6**, which
// 		indicates that the tunnel is based on IPv6 protocol instead of
// 		IPv4.
//
// 		The **struct bpf_tunnel_key** is an object that generalizes the
// 		principal parameters used by various tunneling protocols into a
// 		single struct. This way, it can be used to easily make a
// 		decision based on the contents of the encapsulation header,
// 		"summarized" in this struct. In particular, it holds the IP
// 		address of the remote end (IPv4 or IPv6, depending on the case)
// 		in *key*\ **->remote_ipv4** or *key*\ **->remote_ipv6**. Also,
// 		this struct exposes the *key*\ **->tunnel_id**, which is
// 		generally mapped to a VNI (Virtual Network Identifier), making
// 		it programmable together with the **bpf_skb_set_tunnel_key** * 		() helper.
//
// 		Let's imagine that the following code is part of a program
// 		attached to the TC ingress interface, on one end of a GRE
// 		tunnel, and is supposed to filter out all messages coming from
// 		remote ends with IPv4 address other than 10.0.0.1:
//
// 		::
//
// 			int ret;
// 			struct bpf_tunnel_key key = {};
//
// 			ret = bpf_skb_get_tunnel_key(skb, &key, sizeof(key), 0);
// 			if (ret < 0)
// 				return TC_ACT_SHOT;	// drop packet
//
// 			if (key.remote_ipv4 != 0x0a000001)
// 				return TC_ACT_SHOT;	// drop packet
//
// 			return TC_ACT_OK;		// accept packet
//
// 		This interface can also be used with all encapsulation devices
// 		that can operate in "collect metadata" mode: instead of having
// 		one network device per specific configuration, the "collect
// 		metadata" mode only requires a single device where the
// 		configuration can be extracted from this helper.
//
// 		This can be used together with various tunnels such as VXLan,
// 		Geneve, GRE or IP in IP (IPIP).
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_set_tunnel_key(struct sk_buff *skb, struct bpf_tunnel_key *key, u32 size, u64 flags)
// 	Description
// 		Populate tunnel metadata for packet associated to *skb.* The
// 		tunnel metadata is set to the contents of *key*, of *size*. The
// 		*flags* can be set to a combination of the following values:
//
// 		**BPF_F_TUNINFO_IPV6**
// 			Indicate that the tunnel is based on IPv6 protocol
// 			instead of IPv4.
// 		**BPF_F_ZERO_CSUM_TX**
// 			For IPv4 packets, add a flag to tunnel metadata
// 			indicating that checksum computation should be skipped
// 			and checksum set to zeroes.
// 		**BPF_F_DONT_FRAGMENT**
// 			Add a flag to tunnel metadata indicating that the
// 			packet should not be fragmented.
// 		**BPF_F_SEQ_NUMBER**
// 			Add a flag to tunnel metadata indicating that a
// 			sequence number should be added to tunnel header before
// 			sending the packet. This flag was added for GRE
// 			encapsulation, but might be used with other protocols
// 			as well in the future.
// 		**BPF_F_NO_TUNNEL_KEY**
// 			Add a flag to tunnel metadata indicating that no tunnel
// 			key should be set in the resulting tunnel header.
//
// 		Here is a typical usage on the transmit path:
//
// 		::
//
// 			struct bpf_tunnel_key key;
// 			     populate key ...
// 			bpf_skb_set_tunnel_key(skb, &key, sizeof(key), 0);
// 			bpf_clone_redirect(skb, vxlan_dev_ifindex, 0);
//
// 		See also the description of the **bpf_skb_get_tunnel_key**\ ()
// 		helper for additional information.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_perf_event_read(struct bpf_map *map, u64 flags)
// 	Description
// 		Read the value of a perf event counter. This helper relies on a
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. The nature of
// 		the perf event counter is selected when *map* is updated with
// 		perf event file descriptors. The *map* is an array whose size
// 		is the number of available CPUs, and each cell contains a value
// 		relative to one CPU. The value to retrieve is indicated by
// 		*flags*, that contains the index of the CPU to look up, masked
// 		with **BPF_F_INDEX_MASK**. Alternatively, *flags* can be set to
// 		**BPF_F_CURRENT_CPU** to indicate that the value for the
// 		current CPU should be retrieved.
//
// 		Note that before Linux 4.13, only hardware perf event can be
// 		retrieved.
//
// 		Also, be aware that the newer helper
// 		**bpf_perf_event_read_value**\ () is recommended over
// 		**bpf_perf_event_read**\ () in general. The latter has some ABI
// 		quirks where error and counter value are used as a return code
// 		(which is wrong to do since ranges may overlap). This issue is
// 		fixed with **bpf_perf_event_read_value**\ (), which at the same
// 		time provides more features over the **bpf_perf_event_read** * 		() interface. Please refer to the description of
// 		**bpf_perf_event_read_value**\ () for details.
// 	Return
// 		The value of the perf event counter read from the map, or a
// 		negative error code in case of failure.
//
// long bpf_redirect(u32 ifindex, u64 flags)
// 	Description
// 		Redirect the packet to another net device of index *ifindex*.
// 		This helper is somewhat similar to **bpf_clone_redirect** * 		(), except that the packet is not cloned, which provides
// 		increased performance.
//
// 		Except for XDP, both ingress and egress interfaces can be used
// 		for redirection. The **BPF_F_INGRESS** value in *flags* is used
// 		to make the distinction (ingress path is selected if the flag
// 		is present, egress path otherwise). Currently, XDP only
// 		supports redirection to the egress interface, and accepts no
// 		flag at all.
//
// 		The same effect can also be attained with the more generic
// 		**bpf_redirect_map**\ (), which uses a BPF map to store the
// 		redirect target instead of providing it directly to the helper.
// 	Return
// 		For XDP, the helper returns **XDP_REDIRECT** on success or
// 		**XDP_ABORTED** on error. For other program types, the values
// 		are **TC_ACT_REDIRECT** on success or **TC_ACT_SHOT** on
// 		error.
//
// u32 bpf_get_route_realm(struct sk_buff *skb)
// 	Description
// 		Retrieve the realm or the route, that is to say the
// 		**tclassid** field of the destination for the *skb*. The
// 		identifier retrieved is a user-provided tag, similar to the
// 		one used with the net_cls cgroup (see description for
// 		**bpf_get_cgroup_classid**\ () helper), but here this tag is
// 		held by a route (a destination entry), not by a task.
//
// 		Retrieving this identifier works with the clsact TC egress hook
// 		(see also **tc-bpf(8)**), or alternatively on conventional
// 		classful egress qdiscs, but not on TC ingress path. In case of
// 		clsact TC egress hook, this has the advantage that, internally,
// 		the destination entry has not been dropped yet in the transmit
// 		path. Therefore, the destination entry does not need to be
// 		artificially held via **netif_keep_dst**\ () for a classful
// 		qdisc until the *skb* is freed.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_IP_ROUTE_CLASSID** configuration option.
// 	Return
// 		The realm of the route for the packet associated to *skb*, or 0
// 		if none was found.
//
// long bpf_perf_event_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)
// 	Description
// 		Write raw *data* blob into a special BPF perf event held by
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. This perf
// 		event must have the following attributes: **PERF_SAMPLE_RAW**
// 		as **sample_type**, **PERF_TYPE_SOFTWARE** as **type**, and
// 		**PERF_COUNT_SW_BPF_OUTPUT** as **config**.
//
// 		The *flags* are used to indicate the index in *map* for which
// 		the value must be put, masked with **BPF_F_INDEX_MASK**.
// 		Alternatively, *flags* can be set to **BPF_F_CURRENT_CPU**
// 		to indicate that the index of the current CPU core should be
// 		used.
//
// 		The value to write, of *size*, is passed through eBPF stack and
// 		pointed by *data*.
//
// 		The context of the program *ctx* needs also be passed to the
// 		helper.
//
// 		On user space, a program willing to read the values needs to
// 		call **perf_event_open**\ () on the perf event (either for
// 		one or for all CPUs) and to store the file descriptor into the
// 		*map*. This must be done before the eBPF program can send data
// 		into it. An example is available in file
// 		*samples/bpf/trace_output_user.c* in the Linux kernel source
// 		tree (the eBPF program counterpart is in
// 		*samples/bpf/trace_output.bpf.c*).
//
// 		**bpf_perf_event_output**\ () achieves better performance
// 		than **bpf_trace_printk**\ () for sharing data with user
// 		space, and is much better suitable for streaming data from eBPF
// 		programs.
//
// 		Note that this helper is not restricted to tracing use cases
// 		and can be used with programs attached to TC or XDP as well,
// 		where it allows for passing data to user space listeners. Data
// 		can be:
//
// 		* Only custom structs,
// 		* Only the packet payload, or
// 		* A combination of both.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_load_bytes(const void *skb, u32 offset, void *to, u32 len)
// 	Description
// 		This helper was provided as an easy way to load data from a
// 		packet. It can be used to load *len* bytes from *offset* from
// 		the packet associated to *skb*, into the buffer pointed by
// 		*to*.
//
// 		Since Linux 4.7, usage of this helper has mostly been replaced
// 		by "direct packet access", enabling packet data to be
// 		manipulated with *skb*\ **->data** and *skb*\ **->data_end**
// 		pointing respectively to the first byte of packet data and to
// 		the byte after the last byte of packet data. However, it
// 		remains useful if one wishes to read large quantities of data
// 		at once from a packet into the eBPF stack.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_get_stackid(void *ctx, struct bpf_map *map, u64 flags)
// 	Description
// 		Walk a user or a kernel stack and return its id. To achieve
// 		this, the helper needs *ctx*, which is a pointer to the context
// 		on which the tracing program is executed, and a pointer to a
// 		*map* of type **BPF_MAP_TYPE_STACK_TRACE**.
//
// 		The last argument, *flags*, holds the number of stack frames to
// 		skip (from 0 to 255), masked with
// 		**BPF_F_SKIP_FIELD_MASK**. The next bits can be used to set
// 		a combination of the following flags:
//
// 		**BPF_F_USER_STACK**
// 			Collect a user space stack instead of a kernel stack.
// 		**BPF_F_FAST_STACK_CMP**
// 			Compare stacks by hash only.
// 		**BPF_F_REUSE_STACKID**
// 			If two different stacks hash into the same *stackid*,
// 			discard the old one.
//
// 		The stack id retrieved is a 32 bit long integer handle which
// 		can be further combined with other data (including other stack
// 		ids) and used as a key into maps. This can be useful for
// 		generating a variety of graphs (such as flame graphs or off-cpu
// 		graphs).
//
// 		For walking a stack, this helper is an improvement over
// 		**bpf_probe_read**\ (), which can be used with unrolled loops
// 		but is not efficient and consumes a lot of eBPF instructions.
// 		Instead, **bpf_get_stackid**\ () can collect up to
// 		**PERF_MAX_STACK_DEPTH** both kernel and user frames. Note that
// 		this limit can be controlled with the **sysctl** program, and
// 		that it should be manually increased in order to profile long
// 		user stacks (such as stacks for Java programs). To do so, use:
//
// 		::
//
// 			# sysctl kernel.perf_event_max_stack=<new value>
// 	Return
// 		The positive or null stack id on success, or a negative error
// 		in case of failure.
//
// s64 bpf_csum_diff(__be32 *from, u32 from_size, __be32 *to, u32 to_size, __wsum seed)
// 	Description
// 		Compute a checksum difference, from the raw buffer pointed by
// 		*from*, of length *from_size* (that must be a multiple of 4),
// 		towards the raw buffer pointed by *to*, of size *to_size*
// 		(same remark). An optional *seed* can be added to the value
// 		(this can be cascaded, the seed may come from a previous call
// 		to the helper).
//
// 		This is flexible enough to be used in several ways:
//
// 		* With *from_size* == 0, *to_size* > 0 and *seed* set to
// 		  checksum, it can be used when pushing new data.
// 		* With *from_size* > 0, *to_size* == 0 and *seed* set to
// 		  checksum, it can be used when removing data from a packet.
// 		* With *from_size* > 0, *to_size* > 0 and *seed* set to 0, it
// 		  can be used to compute a diff. Note that *from_size* and
// 		  *to_size* do not need to be equal.
//
// 		This helper can be used in combination with
// 		**bpf_l3_csum_replace**\ () and **bpf_l4_csum_replace**\ (), to
// 		which one can feed in the difference computed with
// 		**bpf_csum_diff**\ ().
// 	Return
// 		The checksum result, or a negative error code in case of
// 		failure.
//
// long bpf_skb_get_tunnel_opt(struct sk_buff *skb, void *opt, u32 size)
// 	Description
// 		Retrieve tunnel options metadata for the packet associated to
// 		*skb*, and store the raw tunnel option data to the buffer *opt*
// 		of *size*.
//
// 		This helper can be used with encapsulation devices that can
// 		operate in "collect metadata" mode (please refer to the related
// 		note in the description of **bpf_skb_get_tunnel_key**\ () for
// 		more details). A particular example where this can be used is
// 		in combination with the Geneve encapsulation protocol, where it
// 		allows for pushing (with **bpf_skb_get_tunnel_opt**\ () helper)
// 		and retrieving arbitrary TLVs (Type-Length-Value headers) from
// 		the eBPF program. This allows for full customization of these
// 		headers.
// 	Return
// 		The size of the option data retrieved.
//
// long bpf_skb_set_tunnel_opt(struct sk_buff *skb, void *opt, u32 size)
// 	Description
// 		Set tunnel options metadata for the packet associated to *skb*
// 		to the option data contained in the raw buffer *opt* of *size*.
//
// 		See also the description of the **bpf_skb_get_tunnel_opt**\ ()
// 		helper for additional information.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_change_proto(struct sk_buff *skb, __be16 proto, u64 flags)
// 	Description
// 		Change the protocol of the *skb* to *proto*. Currently
// 		supported are transition from IPv4 to IPv6, and from IPv6 to
// 		IPv4. The helper takes care of the groundwork for the
// 		transition, including resizing the socket buffer. The eBPF
// 		program is expected to fill the new headers, if any, via
// 		**skb_store_bytes**\ () and to recompute the checksums with
// 		**bpf_l3_csum_replace**\ () and **bpf_l4_csum_replace** * 		(). The main case for this helper is to perform NAT64
// 		operations out of an eBPF program.
//
// 		Internally, the GSO type is marked as dodgy so that headers are
// 		checked and segments are recalculated by the GSO/GRO engine.
// 		The size for GSO target is adapted as well.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_change_type(struct sk_buff *skb, u32 type)
// 	Description
// 		Change the packet type for the packet associated to *skb*. This
// 		comes down to setting *skb*\ **->pkt_type** to *type*, except
// 		the eBPF program does not have a write access to *skb* * 		**->pkt_type** beside this helper. Using a helper here allows
// 		for graceful handling of errors.
//
// 		The major use case is to change incoming *skb*s to
// 		**PACKET_HOST** in a programmatic way instead of having to
// 		recirculate via **redirect**\ (..., **BPF_F_INGRESS**), for
// 		example.
//
// 		Note that *type* only allows certain values. At this time, they
// 		are:
//
// 		**PACKET_HOST**
// 			Packet is for us.
// 		**PACKET_BROADCAST**
// 			Send packet to all.
// 		**PACKET_MULTICAST**
// 			Send packet to group.
// 		**PACKET_OTHERHOST**
// 			Send packet to someone else.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_under_cgroup(struct sk_buff *skb, struct bpf_map *map, u32 index)
// 	Description
// 		Check whether *skb* is a descendant of the cgroup2 held by
// 		*map* of type **BPF_MAP_TYPE_CGROUP_ARRAY**, at *index*.
// 	Return
// 		The return value depends on the result of the test, and can be:
//
// 		* 0, if the *skb* failed the cgroup2 descendant test.
// 		* 1, if the *skb* succeeded the cgroup2 descendant test.
// 		* A negative error code, if an error occurred.
//
// u32 bpf_get_hash_recalc(struct sk_buff *skb)
// 	Description
// 		Retrieve the hash of the packet, *skb*\ **->hash**. If it is
// 		not set, in particular if the hash was cleared due to mangling,
// 		recompute this hash. Later accesses to the hash can be done
// 		directly with *skb*\ **->hash**.
//
// 		Calling **bpf_set_hash_invalid**\ (), changing a packet
// 		prototype with **bpf_skb_change_proto**\ (), or calling
// 		**bpf_skb_store_bytes**\ () with the
// 		**BPF_F_INVALIDATE_HASH** are actions susceptible to clear
// 		the hash and to trigger a new computation for the next call to
// 		**bpf_get_hash_recalc**\ ().
// 	Return
// 		The 32-bit hash.
//
// u64 bpf_get_current_task(void)
// 	Description
// 		Get the current task.
// 	Return
// 		A pointer to the current task struct.
//
// long bpf_probe_write_user(void *dst, const void *src, u32 len)
// 	Description
// 		Attempt in a safe way to write *len* bytes from the buffer
// 		*src* to *dst* in memory. It only works for threads that are in
// 		user context, and *dst* must be a valid user space address.
//
// 		This helper should not be used to implement any kind of
// 		security mechanism because of TOC-TOU attacks, but rather to
// 		debug, divert, and manipulate execution of semi-cooperative
// 		processes.
//
// 		Keep in mind that this feature is meant for experiments, and it
// 		has a risk of crashing the system and running programs.
// 		Therefore, when an eBPF program using this helper is attached,
// 		a warning including PID and process name is printed to kernel
// 		logs.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_current_task_under_cgroup(struct bpf_map *map, u32 index)
// 	Description
// 		Check whether the probe is being run is the context of a given
// 		subset of the cgroup2 hierarchy. The cgroup2 to test is held by
// 		*map* of type **BPF_MAP_TYPE_CGROUP_ARRAY**, at *index*.
// 	Return
// 		The return value depends on the result of the test, and can be:
//
// 		* 1, if current task belongs to the cgroup2.
// 		* 0, if current task does not belong to the cgroup2.
// 		* A negative error code, if an error occurred.
//
// long bpf_skb_change_tail(struct sk_buff *skb, u32 len, u64 flags)
// 	Description
// 		Resize (trim or grow) the packet associated to *skb* to the
// 		new *len*. The *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		The basic idea is that the helper performs the needed work to
// 		change the size of the packet, then the eBPF program rewrites
// 		the rest via helpers like **bpf_skb_store_bytes**\ (),
// 		**bpf_l3_csum_replace**\ (), **bpf_l3_csum_replace**\ ()
// 		and others. This helper is a slow path utility intended for
// 		replies with control messages. And because it is targeted for
// 		slow path, the helper itself can afford to be slow: it
// 		implicitly linearizes, unclones and drops offloads from the
// 		*skb*.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_pull_data(struct sk_buff *skb, u32 len)
// 	Description
// 		Pull in non-linear data in case the *skb* is non-linear and not
// 		all of *len* are part of the linear section. Make *len* bytes
// 		from *skb* readable and writable. If a zero value is passed for
// 		*len*, then all bytes in the linear part of *skb* will be made
// 		readable and writable.
//
// 		This helper is only needed for reading and writing with direct
// 		packet access.
//
// 		For direct packet access, testing that offsets to access
// 		are within packet boundaries (test on *skb*\ **->data_end**) is
// 		susceptible to fail if offsets are invalid, or if the requested
// 		data is in non-linear parts of the *skb*. On failure the
// 		program can just bail out, or in the case of a non-linear
// 		buffer, use a helper to make the data available. The
// 		**bpf_skb_load_bytes**\ () helper is a first solution to access
// 		the data. Another one consists in using **bpf_skb_pull_data**
// 		to pull in once the non-linear parts, then retesting and
// 		eventually access the data.
//
// 		At the same time, this also makes sure the *skb* is uncloned,
// 		which is a necessary condition for direct write. As this needs
// 		to be an invariant for the write part only, the verifier
// 		detects writes and adds a prologue that is calling
// 		**bpf_skb_pull_data()** to effectively unclone the *skb* from
// 		the very beginning in case it is indeed cloned.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// s64 bpf_csum_update(struct sk_buff *skb, __wsum csum)
// 	Description
// 		Add the checksum *csum* into *skb*\ **->csum** in case the
// 		driver has supplied a checksum for the entire packet into that
// 		field. Return an error otherwise. This helper is intended to be
// 		used in combination with **bpf_csum_diff**\ (), in particular
// 		when the checksum needs to be updated after data has been
// 		written into the packet through direct packet access.
// 	Return
// 		The checksum on success, or a negative error code in case of
// 		failure.
//
// void bpf_set_hash_invalid(struct sk_buff *skb)
// 	Description
// 		Invalidate the current *skb*\ **->hash**. It can be used after
// 		mangling on headers through direct packet access, in order to
// 		indicate that the hash is outdated and to trigger a
// 		recalculation the next time the kernel tries to access this
// 		hash or when the **bpf_get_hash_recalc**\ () helper is called.
// 	Return
// 		void.
//
// long bpf_get_numa_node_id(void)
// 	Description
// 		Return the id of the current NUMA node. The primary use case
// 		for this helper is the selection of sockets for the local NUMA
// 		node, when the program is attached to sockets using the
// 		**SO_ATTACH_REUSEPORT_EBPF** option (see also **socket(7)**),
// 		but the helper is also available to other eBPF program types,
// 		similarly to **bpf_get_smp_processor_id**\ ().
// 	Return
// 		The id of current NUMA node.
//
// long bpf_skb_change_head(struct sk_buff *skb, u32 len, u64 flags)
// 	Description
// 		Grows headroom of packet associated to *skb* and adjusts the
// 		offset of the MAC header accordingly, adding *len* bytes of
// 		space. It automatically extends and reallocates memory as
// 		required.
//
// 		This helper can be used on a layer 3 *skb* to push a MAC header
// 		for redirection into a layer 2 device.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_adjust_head(struct xdp_buff *xdp_md, int delta)
// 	Description
// 		Adjust (move) *xdp_md*\ **->data** by *delta* bytes. Note that
// 		it is possible to use a negative value for *delta*. This helper
// 		can be used to prepare the packet for pushing or popping
// 		headers.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_str(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Copy a NUL terminated string from an unsafe kernel address
// 		*unsafe_ptr* to *dst*. See **bpf_probe_read_kernel_str**\ () for
// 		more details.
//
// 		Generally, use **bpf_probe_read_user_str**\ () or
// 		**bpf_probe_read_kernel_str**\ () instead.
// 	Return
// 		On success, the strictly positive length of the string,
// 		including the trailing NUL character. On error, a negative
// 		value.
//
// u64 bpf_get_socket_cookie(struct sk_buff *skb)
// 	Description
// 		If the **struct sk_buff** pointed by *skb* has a known socket,
// 		retrieve the cookie (generated by the kernel) of this socket.
// 		If no cookie has been set yet, generate a new cookie. Once
// 		generated, the socket cookie remains stable for the life of the
// 		socket. This helper can be useful for monitoring per socket
// 		networking traffic statistics as it provides a global socket
// 		identifier that can be assumed unique.
// 	Return
// 		A 8-byte long unique number on success, or 0 if the socket
// 		field is missing inside *skb*.
//
// u64 bpf_get_socket_cookie(struct bpf_sock_addr *ctx)
// 	Description
// 		Equivalent to bpf_get_socket_cookie() helper that accepts
// 		*skb*, but gets socket from **struct bpf_sock_addr** context.
// 	Return
// 		A 8-byte long unique number.
//
// u64 bpf_get_socket_cookie(struct bpf_sock_ops *ctx)
// 	Description
// 		Equivalent to **bpf_get_socket_cookie**\ () helper that accepts
// 		*skb*, but gets socket from **struct bpf_sock_ops** context.
// 	Return
// 		A 8-byte long unique number.
//
// u64 bpf_get_socket_cookie(struct sock *sk)
// 	Description
// 		Equivalent to **bpf_get_socket_cookie**\ () helper that accepts
// 		*sk*, but gets socket from a BTF **struct sock**. This helper
// 		also works for sleepable programs.
// 	Return
// 		A 8-byte long unique number or 0 if *sk* is NULL.
//
// u32 bpf_get_socket_uid(struct sk_buff *skb)
// 	Description
// 		Get the owner UID of the socked associated to *skb*.
// 	Return
// 		The owner UID of the socket associated to *skb*. If the socket
// 		is **NULL**, or if it is not a full socket (i.e. if it is a
// 		time-wait or a request socket instead), **overflowuid** value
// 		is returned (note that **overflowuid** might also be the actual
// 		UID value for the socket).
//
// long bpf_set_hash(struct sk_buff *skb, u32 hash)
// 	Description
// 		Set the full hash for *skb* (set the field *skb*\ **->hash**)
// 		to value *hash*.
// 	Return
// 		0
//
// long bpf_setsockopt(void *bpf_socket, int level, int optname, void *optval, int optlen)
// 	Description
// 		Emulate a call to **setsockopt()** on the socket associated to
// 		*bpf_socket*, which must be a full socket. The *level* at
// 		which the option resides and the name *optname* of the option
// 		must be specified, see **setsockopt(2)** for more information.
// 		The option value of length *optlen* is pointed by *optval*.
//
// 		*bpf_socket* should be one of the following:
//
// 		* **struct bpf_sock_ops** for **BPF_PROG_TYPE_SOCK_OPS**.
// 		* **struct bpf_sock_addr** for **BPF_CGROUP_INET4_CONNECT**,
// 		  **BPF_CGROUP_INET6_CONNECT** and **BPF_CGROUP_UNIX_CONNECT**.
//
// 		This helper actually implements a subset of **setsockopt()**.
// 		It supports the following *level*\ s:
//
// 		* **SOL_SOCKET**, which supports the following *optname*\ s:
// 		  **SO_RCVBUF**, **SO_SNDBUF**, **SO_MAX_PACING_RATE**,
// 		  **SO_PRIORITY**, **SO_RCVLOWAT**, **SO_MARK**,
// 		  **SO_BINDTODEVICE**, **SO_KEEPALIVE**, **SO_REUSEADDR**,
// 		  **SO_REUSEPORT**, **SO_BINDTOIFINDEX**, **SO_TXREHASH**.
// 		* **IPPROTO_TCP**, which supports the following *optname*\ s:
// 		  **TCP_CONGESTION**, **TCP_BPF_IW**,
// 		  **TCP_BPF_SNDCWND_CLAMP**, **TCP_SAVE_SYN**,
// 		  **TCP_KEEPIDLE**, **TCP_KEEPINTVL**, **TCP_KEEPCNT**,
// 		  **TCP_SYNCNT**, **TCP_USER_TIMEOUT**, **TCP_NOTSENT_LOWAT**,
// 		  **TCP_NODELAY**, **TCP_MAXSEG**, **TCP_WINDOW_CLAMP**,
// 		  **TCP_THIN_LINEAR_TIMEOUTS**, **TCP_BPF_DELACK_MAX**,
// 		  **TCP_BPF_RTO_MIN**, **TCP_BPF_SOCK_OPS_CB_FLAGS**.
// 		* **IPPROTO_IP**, which supports *optname* **IP_TOS**.
// 		* **IPPROTO_IPV6**, which supports the following *optname*\ s:
// 		  **IPV6_TCLASS**, **IPV6_AUTOFLOWLABEL**.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_adjust_room(struct sk_buff *skb, s32 len_diff, u32 mode, u64 flags)
// 	Description
// 		Grow or shrink the room for data in the packet associated to
// 		*skb* by *len_diff*, and according to the selected *mode*.
//
// 		By default, the helper will reset any offloaded checksum
// 		indicator of the skb to CHECKSUM_NONE. This can be avoided
// 		by the following flag:
//
// 		* **BPF_F_ADJ_ROOM_NO_CSUM_RESET**: Do not reset offloaded
// 		  checksum data of the skb to CHECKSUM_NONE.
//
// 		There are two supported modes at this time:
//
// 		* **BPF_ADJ_ROOM_MAC**: Adjust room at the mac layer
// 		  (room space is added or removed between the layer 2 and
// 		  layer 3 headers).
//
// 		* **BPF_ADJ_ROOM_NET**: Adjust room at the network layer
// 		  (room space is added or removed between the layer 3 and
// 		  layer 4 headers).
//
// 		The following flags are supported at this time:
//
// 		* **BPF_F_ADJ_ROOM_FIXED_GSO**: Do not adjust gso_size.
// 		  Adjusting mss in this way is not allowed for datagrams.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L3_IPV4**,
// 		  **BPF_F_ADJ_ROOM_ENCAP_L3_IPV6**:
// 		  Any new space is reserved to hold a tunnel header.
// 		  Configure skb offsets and other fields accordingly.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L4_GRE**,
// 		  **BPF_F_ADJ_ROOM_ENCAP_L4_UDP**:
// 		  Use with ENCAP_L3 flags to further specify the tunnel type.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L2**\ (*len*):
// 		  Use with ENCAP_L3/L4 flags to further specify the tunnel
// 		  type; *len* is the length of the inner MAC header.
//
// 		* **BPF_F_ADJ_ROOM_ENCAP_L2_ETH**:
// 		  Use with BPF_F_ADJ_ROOM_ENCAP_L2 flag to further specify the
// 		  L2 type as Ethernet.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_L3_IPV4**,
// 		  **BPF_F_ADJ_ROOM_DECAP_L3_IPV6**:
// 		  Indicate the new IP header version after decapsulating the
// 		  outer IP header. Used when the inner and outer IP versions
// 		  are different. These flags only trigger a protocol change
// 		  without clearing any tunnel-specific GSO flags.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_L4_GRE**:
// 		  Clear GRE tunnel GSO flags (SKB_GSO_GRE and SKB_GSO_GRE_CSUM)
// 		  when decapsulating a GRE tunnel.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_L4_UDP**:
// 		  Clear UDP tunnel GSO flags (SKB_GSO_UDP_TUNNEL and
// 		  SKB_GSO_UDP_TUNNEL_CSUM) when decapsulating a UDP tunnel.
//
// 		* **BPF_F_ADJ_ROOM_DECAP_IPXIP4**:
// 		  Clear IPIP/SIT tunnel GSO flag (SKB_GSO_IPXIP4) when decapsulating
// 		  a tunnel with an outer IPv4 header (IPv4-in-IPv4 or IPv6-in-IPv4).
//
// 		* **BPF_F_ADJ_ROOM_DECAP_IPXIP6**:
// 		  Clear IPv6 encapsulation tunnel GSO flag (SKB_GSO_IPXIP6) when
// 		  decapsulating a tunnel with an outer IPv6 header (IPv6-in-IPv6
// 		  or IPv4-in-IPv6).
//
// 		When using the decapsulation flags above, the skb->encapsulation
// 		flag is automatically cleared if all tunnel-specific GSO flags
// 		(SKB_GSO_UDP_TUNNEL, SKB_GSO_UDP_TUNNEL_CSUM, SKB_GSO_GRE,
// 		SKB_GSO_GRE_CSUM, SKB_GSO_IPXIP4, SKB_GSO_IPXIP6) have been
// 		removed from the packet. This handles cases where all tunnel
// 		layers have been decapsulated.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_redirect_map(struct bpf_map *map, u64 key, u64 flags)
// 	Description
// 		Redirect the packet to the endpoint referenced by *map* at
// 		index *key*. Depending on its type, this *map* can contain
// 		references to net devices (for forwarding packets through other
// 		ports), or to CPUs (for redirecting XDP frames to another CPU;
// 		but this is only implemented for native XDP (with driver
// 		support) as of this writing).
//
// 		The lower two bits of *flags* are used as the return code if
// 		the map lookup fails. This is so that the return value can be
// 		one of the XDP program return codes up to **XDP_TX**, as chosen
// 		by the caller. The higher bits of *flags* can be set to
// 		BPF_F_BROADCAST or BPF_F_EXCLUDE_INGRESS as defined below.
//
// 		With BPF_F_BROADCAST the packet will be broadcasted to all the
// 		interfaces in the map, with BPF_F_EXCLUDE_INGRESS the ingress
// 		interface will be excluded when do broadcasting.
//
// 		See also **bpf_redirect**\ (), which only supports redirecting
// 		to an ifindex, but doesn't require a map to do so.
// 	Return
// 		**XDP_REDIRECT** on success, or the value of the two lower bits
// 		of the *flags* argument on error.
//
// long bpf_sk_redirect_map(struct sk_buff *skb, struct bpf_map *map, u32 key, u64 flags)
// 	Description
// 		Redirect the packet to the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKMAP**) at index *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress path otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_sock_map_update(struct bpf_sock_ops *skops, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		Add an entry to, or update a *map* referencing sockets. The
// 		*skops* is used as a new value for the entry associated to
// 		*key*. *flags* is one of:
//
// 		**BPF_NOEXIST**
// 			The entry for *key* must not exist in the map.
// 		**BPF_EXIST**
// 			The entry for *key* must already exist in the map.
// 		**BPF_ANY**
// 			No condition on the existence of the entry for *key*.
//
// 		If the *map* has eBPF programs (parser and verdict), those will
// 		be inherited by the socket being added. If the socket is
// 		already attached to eBPF programs, this results in an error.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_adjust_meta(struct xdp_buff *xdp_md, int delta)
// 	Description
// 		Adjust the address pointed by *xdp_md*\ **->data_meta** by
// 		*delta* (which can be positive or negative). Note that this
// 		operation modifies the address stored in *xdp_md*\ **->data**,
// 		so the latter must be loaded only after the helper has been
// 		called.
//
// 		The use of *xdp_md*\ **->data_meta** is optional and programs
// 		are not required to use it. The rationale is that when the
// 		packet is processed with XDP (e.g. as DoS filter), it is
// 		possible to push further meta data along with it before passing
// 		to the stack, and to give the guarantee that an ingress eBPF
// 		program attached as a TC classifier on the same device can pick
// 		this up for further post-processing. Since TC works with socket
// 		buffers, it remains possible to set from XDP the **mark** or
// 		**priority** pointers, or other pointers for the socket buffer.
// 		Having this scratch space generic and programmable allows for
// 		more flexibility as the user is free to store whatever meta
// 		data they need.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_perf_event_read_value(struct bpf_map *map, u64 flags, struct bpf_perf_event_value *buf, u32 buf_size)
// 	Description
// 		Read the value of a perf event counter, and store it into *buf*
// 		of size *buf_size*. This helper relies on a *map* of type
// 		**BPF_MAP_TYPE_PERF_EVENT_ARRAY**. The nature of the perf event
// 		counter is selected when *map* is updated with perf event file
// 		descriptors. The *map* is an array whose size is the number of
// 		available CPUs, and each cell contains a value relative to one
// 		CPU. The value to retrieve is indicated by *flags*, that
// 		contains the index of the CPU to look up, masked with
// 		**BPF_F_INDEX_MASK**. Alternatively, *flags* can be set to
// 		**BPF_F_CURRENT_CPU** to indicate that the value for the
// 		current CPU should be retrieved.
//
// 		This helper behaves in a way close to
// 		**bpf_perf_event_read**\ () helper, save that instead of
// 		just returning the value observed, it fills the *buf*
// 		structure. This allows for additional data to be retrieved: in
// 		particular, the enabled and running times (in *buf* * 		**->enabled** and *buf*\ **->running**, respectively) are
// 		copied. In general, **bpf_perf_event_read_value**\ () is
// 		recommended over **bpf_perf_event_read**\ (), which has some
// 		ABI issues and provides fewer functionalities.
//
// 		These values are interesting, because hardware PMU (Performance
// 		Monitoring Unit) counters are limited resources. When there are
// 		more PMU based perf events opened than available counters,
// 		kernel will multiplex these events so each event gets certain
// 		percentage (but not all) of the PMU time. In case that
// 		multiplexing happens, the number of samples or counter value
// 		will not reflect the case compared to when no multiplexing
// 		occurs. This makes comparison between different runs difficult.
// 		Typically, the counter value should be normalized before
// 		comparing to other experiments. The usual normalization is done
// 		as follows.
//
// 		::
//
// 			normalized_counter = counter * t_enabled / t_running
//
// 		Where t_enabled is the time enabled for event and t_running is
// 		the time running for event since last normalization. The
// 		enabled and running times are accumulated since the perf event
// 		open. To achieve scaling factor between two invocations of an
// 		eBPF program, users can use CPU id as the key (which is
// 		typical for perf array usage model) to remember the previous
// 		value and do the calculation inside the eBPF program.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_perf_prog_read_value(struct bpf_perf_event_data *ctx, struct bpf_perf_event_value *buf, u32 buf_size)
// 	Description
// 		For an eBPF program attached to a perf event, retrieve the
// 		value of the event counter associated to *ctx* and store it in
// 		the structure pointed by *buf* and of size *buf_size*. Enabled
// 		and running times are also stored in the structure (see
// 		description of helper **bpf_perf_event_read_value**\ () for
// 		more details).
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_getsockopt(void *bpf_socket, int level, int optname, void *optval, int optlen)
// 	Description
// 		Emulate a call to **getsockopt()** on the socket associated to
// 		*bpf_socket*, which must be a full socket. The *level* at
// 		which the option resides and the name *optname* of the option
// 		must be specified, see **getsockopt(2)** for more information.
// 		The retrieved value is stored in the structure pointed by
// 		*opval* and of length *optlen*.
//
// 		*bpf_socket* should be one of the following:
//
// 		* **struct bpf_sock_ops** for **BPF_PROG_TYPE_SOCK_OPS**.
// 		* **struct bpf_sock_addr** for **BPF_CGROUP_INET4_CONNECT**,
// 		  **BPF_CGROUP_INET6_CONNECT** and **BPF_CGROUP_UNIX_CONNECT**.
//
// 		This helper actually implements a subset of **getsockopt()**.
// 		It supports the same set of *optname*\ s that is supported by
// 		the **bpf_setsockopt**\ () helper.  The exceptions are
// 		**TCP_BPF_*** is **bpf_setsockopt**\ () only and
// 		**TCP_SAVED_SYN** is **bpf_getsockopt**\ () only.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_override_return(struct pt_regs *regs, u64 rc)
// 	Description
// 		Used for error injection, this helper uses kprobes to override
// 		the return value of the probed function, and to set it to *rc*.
// 		The first argument is the context *regs* on which the kprobe
// 		works.
//
// 		This helper works by setting the PC (program counter)
// 		to an override function which is run in place of the original
// 		probed function. This means the probed function is not run at
// 		all. The replacement function just returns with the required
// 		value.
//
// 		This helper has security implications, and thus is subject to
// 		restrictions. It is only available if the kernel was compiled
// 		with the **CONFIG_BPF_KPROBE_OVERRIDE** configuration
// 		option, and in this case it only works on functions tagged with
// 		**ALLOW_ERROR_INJECTION** in the kernel code.
// 	Return
// 		0
//
// long bpf_sock_ops_cb_flags_set(struct bpf_sock_ops *bpf_sock, int argval)
// 	Description
// 		Attempt to set the value of the **bpf_sock_ops_cb_flags** field
// 		for the full TCP socket associated to *bpf_sock_ops* to
// 		*argval*.
//
// 		The primary use of this field is to determine if there should
// 		be calls to eBPF programs of type
// 		**BPF_PROG_TYPE_SOCK_OPS** at various points in the TCP
// 		code. A program of the same type can change its value, per
// 		connection and as necessary, when the connection is
// 		established. This field is directly accessible for reading, but
// 		this helper must be used for updates in order to return an
// 		error if an eBPF program tries to set a callback that is not
// 		supported in the current kernel.
//
// 		*argval* is a flag array which can combine these flags:
//
// 		* **BPF_SOCK_OPS_RTO_CB_FLAG** (retransmission time out)
// 		* **BPF_SOCK_OPS_RETRANS_CB_FLAG** (retransmission)
// 		* **BPF_SOCK_OPS_STATE_CB_FLAG** (TCP state change)
// 		* **BPF_SOCK_OPS_RTT_CB_FLAG** (every RTT)
//
// 		Therefore, this function can be used to clear a callback flag by
// 		setting the appropriate bit to zero. e.g. to disable the RTO
// 		callback:
//
// 		**bpf_sock_ops_cb_flags_set(bpf_sock,**
// 			**bpf_sock->bpf_sock_ops_cb_flags & ~BPF_SOCK_OPS_RTO_CB_FLAG)**
//
// 		Here are some examples of where one could call such eBPF
// 		program:
//
// 		* When RTO fires.
// 		* When a packet is retransmitted.
// 		* When the connection terminates.
// 		* When a packet is sent.
// 		* When a packet is received.
// 	Return
// 		Code **-EINVAL** if the socket is not a full TCP socket;
// 		otherwise, a positive number containing the bits that could not
// 		be set is returned (which comes down to 0 if all bits were set
// 		as required).
//
// long bpf_msg_redirect_map(struct sk_msg_buff *msg, struct bpf_map *map, u32 key, u64 flags)
// 	Description
// 		This helper is used in programs implementing policies at the
// 		socket level. If the message *msg* is allowed to pass (i.e. if
// 		the verdict eBPF program returns **SK_PASS**), redirect it to
// 		the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKMAP**) at index *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress path otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_msg_apply_bytes(struct sk_msg_buff *msg, u32 bytes)
// 	Description
// 		For socket policies, apply the verdict of the eBPF program to
// 		the next *bytes* (number of bytes) of message *msg*.
//
// 		For example, this helper can be used in the following cases:
//
// 		* A single **sendmsg**\ () or **sendfile**\ () system call
// 		  contains multiple logical messages that the eBPF program is
// 		  supposed to read and for which it should apply a verdict.
// 		* An eBPF program only cares to read the first *bytes* of a
// 		  *msg*. If the message has a large payload, then setting up
// 		  and calling the eBPF program repeatedly for all bytes, even
// 		  though the verdict is already known, would create unnecessary
// 		  overhead.
//
// 		When called from within an eBPF program, the helper sets a
// 		counter internal to the BPF infrastructure, that is used to
// 		apply the last verdict to the next *bytes*. If *bytes* is
// 		smaller than the current data being processed from a
// 		**sendmsg**\ () or **sendfile**\ () system call, the first
// 		*bytes* will be sent and the eBPF program will be re-run with
// 		the pointer for start of data pointing to byte number *bytes*
// 		**+ 1**. If *bytes* is larger than the current data being
// 		processed, then the eBPF verdict will be applied to multiple
// 		**sendmsg**\ () or **sendfile**\ () calls until *bytes* are
// 		consumed.
//
// 		Note that if a socket closes with the internal counter holding
// 		a non-zero value, this is not a problem because data is not
// 		being buffered for *bytes* and is sent as it is received.
// 	Return
// 		0
//
// long bpf_msg_cork_bytes(struct sk_msg_buff *msg, u32 bytes)
// 	Description
// 		For socket policies, prevent the execution of the verdict eBPF
// 		program for message *msg* until *bytes* (byte number) have been
// 		accumulated.
//
// 		This can be used when one needs a specific number of bytes
// 		before a verdict can be assigned, even if the data spans
// 		multiple **sendmsg**\ () or **sendfile**\ () calls. The extreme
// 		case would be a user calling **sendmsg**\ () repeatedly with
// 		1-byte long message segments. Obviously, this is bad for
// 		performance, but it is still valid. If the eBPF program needs
// 		*bytes* bytes to validate a header, this helper can be used to
// 		prevent the eBPF program to be called again until *bytes* have
// 		been accumulated.
// 	Return
// 		0
//
// long bpf_msg_pull_data(struct sk_msg_buff *msg, u32 start, u32 end, u64 flags)
// 	Description
// 		For socket policies, pull in non-linear data from user space
// 		for *msg* and set pointers *msg*\ **->data** and *msg* * 		**->data_end** to *start* and *end* bytes offsets into *msg*,
// 		respectively.
//
// 		If a program of type **BPF_PROG_TYPE_SK_MSG** is run on a
// 		*msg* it can only parse data that the (**data**, **data_end**)
// 		pointers have already consumed. For **sendmsg**\ () hooks this
// 		is likely the first scatterlist element. But for calls relying
// 		on the **sendpage** handler (e.g. **sendfile**\ ()) this will
// 		be the range (**0**, **0**) because the data is shared with
// 		user space and by default the objective is to avoid allowing
// 		user space to modify data while (or after) eBPF verdict is
// 		being decided. This helper can be used to pull in data and to
// 		set the start and end pointer to given values. Data will be
// 		copied if necessary (i.e. if data was not linear and if start
// 		and end pointers do not point to the same chunk).
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_bind(struct bpf_sock_addr *ctx, struct sockaddr *addr, int addr_len)
// 	Description
// 		Bind the socket associated to *ctx* to the address pointed by
// 		*addr*, of length *addr_len*. This allows for making outgoing
// 		connection from the desired IP address, which can be useful for
// 		example when all processes inside a cgroup should use one
// 		single IP address on a host that has multiple IP configured.
//
// 		This helper works for IPv4 and IPv6, TCP and UDP sockets. The
// 		domain (*addr*\ **->sa_family**) must be **AF_INET** (or
// 		**AF_INET6**). It's advised to pass zero port (**sin_port**
// 		or **sin6_port**) which triggers IP_BIND_ADDRESS_NO_PORT-like
// 		behavior and lets the kernel efficiently pick up an unused
// 		port as long as 4-tuple is unique. Passing non-zero port might
// 		lead to degraded performance.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_adjust_tail(struct xdp_buff *xdp_md, int delta)
// 	Description
// 		Adjust (move) *xdp_md*\ **->data_end** by *delta* bytes. It is
// 		possible to both shrink and grow the packet tail.
// 		Shrink done via *delta* being a negative integer.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_skb_get_xfrm_state(struct sk_buff *skb, u32 index, struct bpf_xfrm_state *xfrm_state, u32 size, u64 flags)
// 	Description
// 		Retrieve the XFRM state (IP transform framework, see also
// 		**ip-xfrm(8)**) at *index* in XFRM "security path" for *skb*.
//
// 		The retrieved value is stored in the **struct bpf_xfrm_state**
// 		pointed by *xfrm_state* and of length *size*.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_XFRM** configuration option.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_get_stack(void *ctx, void *buf, u32 size, u64 flags)
// 	Description
// 		Return a user or a kernel stack in bpf program provided buffer.
// 		To achieve this, the helper needs *ctx*, which is a pointer
// 		to the context on which the tracing program is executed.
// 		To store the stacktrace, the bpf program provides *buf* with
// 		a nonnegative *size*.
//
// 		The last argument, *flags*, holds the number of stack frames to
// 		skip (from 0 to 255), masked with
// 		**BPF_F_SKIP_FIELD_MASK**. The next bits can be used to set
// 		the following flags:
//
// 		**BPF_F_USER_STACK**
// 			Collect a user space stack instead of a kernel stack.
// 		**BPF_F_USER_BUILD_ID**
// 			Collect (build_id, file_offset) instead of ips for user
// 			stack, only valid if **BPF_F_USER_STACK** is also
// 			specified.
//
// 			*file_offset* is an offset relative to the beginning
// 			of the executable or shared object file backing the vma
// 			which the *ip* falls in. It is *not* an offset relative
// 			to that object's base address. Accordingly, it must be
// 			adjusted by adding (sh_addr - sh_offset), where
// 			sh_{addr,offset} correspond to the executable section
// 			containing *file_offset* in the object, for comparisons
// 			to symbols' st_value to be valid.
//
// 		**bpf_get_stack**\ () can collect up to
// 		**PERF_MAX_STACK_DEPTH** both kernel and user frames, subject
// 		to sufficient large buffer size. Note that
// 		this limit can be controlled with the **sysctl** program, and
// 		that it should be manually increased in order to profile long
// 		user stacks (such as stacks for Java programs). To do so, use:
//
// 		::
//
// 			# sysctl kernel.perf_event_max_stack=<new value>
// 	Return
// 		The non-negative copied *buf* length equal to or less than
// 		*size* on success, or a negative error in case of failure.
//
// long bpf_skb_load_bytes_relative(const void *skb, u32 offset, void *to, u32 len, u32 start_header)
// 	Description
// 		This helper is similar to **bpf_skb_load_bytes**\ () in that
// 		it provides an easy way to load *len* bytes from *offset*
// 		from the packet associated to *skb*, into the buffer pointed
// 		by *to*. The difference to **bpf_skb_load_bytes**\ () is that
// 		a fifth argument *start_header* exists in order to select a
// 		base offset to start from. *start_header* can be one of:
//
// 		**BPF_HDR_START_MAC**
// 			Base offset to load data from is *skb*'s mac header.
// 		**BPF_HDR_START_NET**
// 			Base offset to load data from is *skb*'s network header.
//
// 		In general, "direct packet access" is the preferred method to
// 		access packet data, however, this helper is in particular useful
// 		in socket filters where *skb*\ **->data** does not always point
// 		to the start of the mac header and where "direct packet access"
// 		is not available.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_fib_lookup(void *ctx, struct bpf_fib_lookup *params, int plen, u32 flags)
// 	Description
// 		Do FIB lookup in kernel tables using parameters in *params*.
// 		If lookup is successful and result shows packet is to be
// 		forwarded, the neighbor tables are searched for the nexthop.
// 		If successful (ie., FIB lookup shows forwarding and nexthop
// 		is resolved), the nexthop address is returned in ipv4_dst
// 		or ipv6_dst based on family, smac is set to mac address of
// 		egress device, dmac is set to nexthop mac address, rt_metric
// 		is set to metric from route (IPv4/IPv6 only), and ifindex
// 		is set to the device index of the nexthop from the FIB lookup.
//
// 		*plen* argument is the size of the passed in struct.
// 		*flags* argument can be a combination of one or more of the
// 		following values:
//
// 		**BPF_FIB_LOOKUP_DIRECT**
// 			Do a direct table lookup vs full lookup using FIB
// 			rules.
// 		**BPF_FIB_LOOKUP_TBID**
// 			Used with BPF_FIB_LOOKUP_DIRECT.
// 			Use the routing table ID present in *params*->tbid
// 			for the fib lookup.
// 		**BPF_FIB_LOOKUP_OUTPUT**
// 			Perform lookup from an egress perspective (default is
// 			ingress).
// 		**BPF_FIB_LOOKUP_SKIP_NEIGH**
// 			Skip the neighbour table lookup. *params*->dmac
// 			and *params*->smac will not be set as output. A common
// 			use case is to call **bpf_redirect_neigh**\ () after
// 			doing **bpf_fib_lookup**\ ().
// 		**BPF_FIB_LOOKUP_SRC**
// 			Derive and set source IP addr in *params*->ipv{4,6}_src
// 			for the nexthop. If the src addr cannot be derived,
// 			**BPF_FIB_LKUP_RET_NO_SRC_ADDR** is returned. In this
// 			case, *params*->dmac and *params*->smac are not set either.
// 		**BPF_FIB_LOOKUP_MARK**
// 			Use the mark present in *params*->mark for the fib lookup.
// 			This option should not be used with BPF_FIB_LOOKUP_DIRECT,
// 			as it only has meaning for full lookups.
// 		**BPF_FIB_LOOKUP_VLAN**
// 			If the fib lookup resolves to a VLAN device whose
// 			parent is a real (non-VLAN) device, set
// 			*params*->h_vlan_proto and *params*->h_vlan_TCI from
// 			the VLAN device and replace *params*->ifindex with the
// 			parent's ifindex. *params*->h_vlan_TCI carries the VID
// 			only, with PCP and DEI bits zero; a consumer wanting to
// 			set egress priority writes PCP itself. *params*->smac is
// 			the VLAN device's own address, which can differ from the
// 			parent's. Only the immediate parent is resolved; if it
// 			is itself a VLAN device (QinQ) or in another namespace,
// 			the egress cannot be reduced to a physical device plus
// 			one tag and the lookup returns
// 			**BPF_FIB_LKUP_RET_VLAN_FAILURE** with *params*->ifindex
// 			left at the input. To obtain the VLAN device's own
// 			ifindex, repeat the lookup without
// 			**BPF_FIB_LOOKUP_VLAN**, re-initializing *params*
// 			first: output fields overwrite the inputs they share
// 			storage with. The swap and the vlan fields
// 			are written only on success; other output fields keep
// 			the helper's existing behaviour, so a frag-needed result
// 			still reports the route mtu in *params*->mtu_result.
// 			This flag is only valid for XDP programs; tc programs
// 			receive -EINVAL since they can redirect to the VLAN
// 			device directly.
// 		**BPF_FIB_LOOKUP_VLAN_INPUT**
// 			Treat *params*->h_vlan_proto and *params*->h_vlan_TCI
// 			as an input VLAN tag and run the lookup as if ingress
// 			had happened on the VLAN subinterface carrying that tag
// 			on *params*->ifindex. The VID is the low 12 bits of
// 			*params*->h_vlan_TCI; *params*->h_vlan_proto must be
// 			ETH_P_8021Q or ETH_P_8021AD in network byte order, else
// 			**-EINVAL**. If *params*->ifindex is itself a VLAN
// 			device, its inner (QinQ) subinterface is matched; for a
// 			bond or team, pass the master's ifindex. An unmatched
// 			tag, a down device, or one in another namespace returns
// 			**BPF_FIB_LKUP_RET_NOT_FWDED**, mirroring real ingress.
// 			A VID of 0 is looked up literally, so do not set this
// 			flag for priority-tagged frames. Cannot be combined with
// 			**BPF_FIB_LOOKUP_TBID** or **BPF_FIB_LOOKUP_OUTPUT**
// 			(returns **-EINVAL**).
//
// 		*ctx* is either **struct xdp_md** for XDP programs or
// 		**struct sk_buff** tc cls_act programs.
// 	Return
// 		* < 0 if any input argument is invalid
// 		*   0 on success (packet is forwarded, nexthop neighbor exists)
// 		* > 0 one of **BPF_FIB_LKUP_RET_** codes explaining why the
// 		  packet is not forwarded or needs assist from full stack
//
// 		If lookup fails with BPF_FIB_LKUP_RET_FRAG_NEEDED, then the MTU
// 		was exceeded and output params->mtu_result contains the MTU.
//
// long bpf_sock_hash_update(struct bpf_sock_ops *skops, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		Add an entry to, or update a sockhash *map* referencing sockets.
// 		The *skops* is used as a new value for the entry associated to
// 		*key*. *flags* is one of:
//
// 		**BPF_NOEXIST**
// 			The entry for *key* must not exist in the map.
// 		**BPF_EXIST**
// 			The entry for *key* must already exist in the map.
// 		**BPF_ANY**
// 			No condition on the existence of the entry for *key*.
//
// 		If the *map* has eBPF programs (parser and verdict), those will
// 		be inherited by the socket being added. If the socket is
// 		already attached to eBPF programs, this results in an error.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_msg_redirect_hash(struct sk_msg_buff *msg, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		This helper is used in programs implementing policies at the
// 		socket level. If the message *msg* is allowed to pass (i.e. if
// 		the verdict eBPF program returns **SK_PASS**), redirect it to
// 		the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKHASH**) using hash *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress path otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_sk_redirect_hash(struct sk_buff *skb, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		This helper is used in programs implementing policies at the
// 		skb socket level. If the sk_buff *skb* is allowed to pass (i.e.
// 		if the verdict eBPF program returns **SK_PASS**), redirect it
// 		to the socket referenced by *map* (of type
// 		**BPF_MAP_TYPE_SOCKHASH**) using hash *key*. Both ingress and
// 		egress interfaces can be used for redirection. The
// 		**BPF_F_INGRESS** value in *flags* is used to make the
// 		distinction (ingress path is selected if the flag is present,
// 		egress otherwise). This is the only flag supported for now.
// 	Return
// 		**SK_PASS** on success, or **SK_DROP** on error.
//
// long bpf_lwt_push_encap(struct sk_buff *skb, u32 type, void *hdr, u32 len)
// 	Description
// 		Encapsulate the packet associated to *skb* within a Layer 3
// 		protocol header. This header is provided in the buffer at
// 		address *hdr*, with *len* its size in bytes. *type* indicates
// 		the protocol of the header and can be one of:
//
// 		**BPF_LWT_ENCAP_SEG6**
// 			IPv6 encapsulation with Segment Routing Header
// 			(**struct ipv6_sr_hdr**). *hdr* only contains the SRH,
// 			the IPv6 header is computed by the kernel.
// 		**BPF_LWT_ENCAP_SEG6_INLINE**
// 			Only works if *skb* contains an IPv6 packet. Insert a
// 			Segment Routing Header (**struct ipv6_sr_hdr**) inside
// 			the IPv6 header.
// 		**BPF_LWT_ENCAP_IP**
// 			IP encapsulation (GRE/GUE/IPIP/etc). The outer header
// 			must be IPv4 or IPv6, followed by zero or more
// 			additional headers, up to **LWT_BPF_MAX_HEADROOM**
// 			total bytes in all prepended headers. Please note that
// 			if **skb_is_gso**\ (*skb*) is true, no more than two
// 			headers can be prepended, and the inner header, if
// 			present, should be either GRE or UDP/GUE.
//
// 		**BPF_LWT_ENCAP_SEG6**\ \* types can be called by BPF programs
// 		of type **BPF_PROG_TYPE_LWT_IN**; **BPF_LWT_ENCAP_IP** type can
// 		be called by bpf programs of types **BPF_PROG_TYPE_LWT_IN** and
// 		**BPF_PROG_TYPE_LWT_XMIT**.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_lwt_seg6_store_bytes(struct sk_buff *skb, u32 offset, const void *from, u32 len)
// 	Description
// 		Store *len* bytes from address *from* into the packet
// 		associated to *skb*, at *offset*. Only the flags, tag and TLVs
// 		inside the outermost IPv6 Segment Routing Header can be
// 		modified through this helper.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_lwt_seg6_adjust_srh(struct sk_buff *skb, u32 offset, s32 delta)
// 	Description
// 		Adjust the size allocated to TLVs in the outermost IPv6
// 		Segment Routing Header contained in the packet associated to
// 		*skb*, at position *offset* by *delta* bytes. Only offsets
// 		after the segments are accepted. *delta* can be as well
// 		positive (growing) as negative (shrinking).
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_lwt_seg6_action(struct sk_buff *skb, u32 action, void *param, u32 param_len)
// 	Description
// 		Apply an IPv6 Segment Routing action of type *action* to the
// 		packet associated to *skb*. Each action takes a parameter
// 		contained at address *param*, and of length *param_len* bytes.
// 		*action* can be one of:
//
// 		**SEG6_LOCAL_ACTION_END_X**
// 			End.X action: Endpoint with Layer-3 cross-connect.
// 			Type of *param*: **struct in6_addr**.
// 		**SEG6_LOCAL_ACTION_END_T**
// 			End.T action: Endpoint with specific IPv6 table lookup.
// 			Type of *param*: **int**.
// 		**SEG6_LOCAL_ACTION_END_B6**
// 			End.B6 action: Endpoint bound to an SRv6 policy.
// 			Type of *param*: **struct ipv6_sr_hdr**.
// 		**SEG6_LOCAL_ACTION_END_B6_ENCAP**
// 			End.B6.Encap action: Endpoint bound to an SRv6
// 			encapsulation policy.
// 			Type of *param*: **struct ipv6_sr_hdr**.
//
// 		A call to this helper is susceptible to change the underlying
// 		packet buffer. Therefore, at load time, all checks on pointers
// 		previously done by the verifier are invalidated and must be
// 		performed again, if the helper is used in combination with
// 		direct packet access.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_rc_repeat(void *ctx)
// 	Description
// 		This helper is used in programs implementing IR decoding, to
// 		report a successfully decoded repeat key message. This delays
// 		the generation of a key up event for previously generated
// 		key down event.
//
// 		Some IR protocols like NEC have a special IR message for
// 		repeating last button, for when a button is held down.
//
// 		The *ctx* should point to the lirc sample as passed into
// 		the program.
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_BPF_LIRC_MODE2** configuration option set to
// 		"**y**".
// 	Return
// 		0
//
// long bpf_rc_keydown(void *ctx, u32 protocol, u64 scancode, u32 toggle)
// 	Description
// 		This helper is used in programs implementing IR decoding, to
// 		report a successfully decoded key press with *scancode*,
// 		*toggle* value in the given *protocol*. The scancode will be
// 		translated to a keycode using the rc keymap, and reported as
// 		an input key down event. After a period a key up event is
// 		generated. This period can be extended by calling either
// 		**bpf_rc_keydown**\ () again with the same values, or calling
// 		**bpf_rc_repeat**\ ().
//
// 		Some protocols include a toggle bit, in case the button was
// 		released and pressed again between consecutive scancodes.
//
// 		The *ctx* should point to the lirc sample as passed into
// 		the program.
//
// 		The *protocol* is the decoded protocol number (see
// 		**enum rc_proto** for some predefined values).
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_BPF_LIRC_MODE2** configuration option set to
// 		"**y**".
// 	Return
// 		0
//
// u64 bpf_skb_cgroup_id(struct sk_buff *skb)
// 	Description
// 		Return the cgroup v2 id of the socket associated with the *skb*.
// 		This is roughly similar to the **bpf_get_cgroup_classid**\ ()
// 		helper for cgroup v1 by providing a tag resp. identifier that
// 		can be matched on or used for map lookups e.g. to implement
// 		policy. The cgroup v2 id of a given path in the hierarchy is
// 		exposed in user space through the f_handle API in order to get
// 		to the same 64-bit id.
//
// 		This helper can be used on TC egress path, but not on ingress,
// 		and is available only if the kernel was compiled with the
// 		**CONFIG_SOCK_CGROUP_DATA** configuration option.
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// u64 bpf_get_current_cgroup_id(void)
// 	Description
// 		Get the current cgroup id based on the cgroup within which
// 		the current task is running.
// 	Return
// 		A 64-bit integer containing the current cgroup id based
// 		on the cgroup within which the current task is running.
//
// void *bpf_get_local_storage(void *map, u64 flags)
// 	Description
// 		Get the pointer to the local storage area.
// 		The type and the size of the local storage is defined
// 		by the *map* argument.
// 		The *flags* meaning is specific for each map type,
// 		and has to be 0 for cgroup local storage.
//
// 		Depending on the BPF program type, a local storage area
// 		can be shared between multiple instances of the BPF program,
// 		running simultaneously.
//
// 		A user should care about the synchronization by himself.
// 		For example, by using the **BPF_ATOMIC** instructions to alter
// 		the shared data.
// 	Return
// 		A pointer to the local storage area.
//
// long bpf_sk_select_reuseport(struct sk_reuseport_md *reuse, struct bpf_map *map, void *key, u64 flags)
// 	Description
// 		Select a **SO_REUSEPORT** socket from a
// 		**BPF_MAP_TYPE_REUSEPORT_SOCKARRAY** *map*.
// 		It checks the selected socket is matching the incoming
// 		request in the socket buffer.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_skb_ancestor_cgroup_id(struct sk_buff *skb, int ancestor_level)
// 	Description
// 		Return id of cgroup v2 that is ancestor of cgroup associated
// 		with the *skb* at the *ancestor_level*.  The root cgroup is at
// 		*ancestor_level* zero and each step down the hierarchy
// 		increments the level. If *ancestor_level* == level of cgroup
// 		associated with *skb*, then return value will be same as that
// 		of **bpf_skb_cgroup_id**\ ().
//
// 		The helper is useful to implement policies based on cgroups
// 		that are upper in hierarchy than immediate cgroup associated
// 		with *skb*.
//
// 		The format of returned id and helper limitations are same as in
// 		**bpf_skb_cgroup_id**\ ().
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// struct bpf_sock *bpf_sk_lookup_tcp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)
// 	Description
// 		Look for TCP socket matching *tuple*, optionally in a child
// 		network namespace *netns*. The return value must be checked,
// 		and if non-**NULL**, released via **bpf_sk_release**\ ().
//
// 		The *ctx* should point to the context of the program, such as
// 		the skb or socket (depending on the hook in use). This is used
// 		to determine the base network namespace for the lookup.
//
// 		*tuple_size* must be one of:
//
// 		**sizeof**\ (*tuple*\ **->ipv4**)
// 			Look for an IPv4 socket.
// 		**sizeof**\ (*tuple*\ **->ipv6**)
// 			Look for an IPv6 socket.
//
// 		If the *netns* is a negative signed 32-bit integer, then the
// 		socket lookup table in the netns associated with the *ctx*
// 		will be used. For the TC hooks, this is the netns of the device
// 		in the skb. For socket hooks, this is the netns of the socket.
// 		If *netns* is any other signed 32-bit value greater than or
// 		equal to zero then it specifies the ID of the netns relative to
// 		the netns associated with the *ctx*. *netns* values beyond the
// 		range of 32-bit integers are reserved for future use.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_NET** configuration option.
// 	Return
// 		Pointer to **struct bpf_sock**, or **NULL** in case of failure.
// 		For sockets with reuseport option, the **struct bpf_sock**
// 		result is from *reuse*\ **->socks**\ [] using the hash of the
// 		tuple.
//
// struct bpf_sock *bpf_sk_lookup_udp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)
// 	Description
// 		Look for UDP socket matching *tuple*, optionally in a child
// 		network namespace *netns*. The return value must be checked,
// 		and if non-**NULL**, released via **bpf_sk_release**\ ().
//
// 		The *ctx* should point to the context of the program, such as
// 		the skb or socket (depending on the hook in use). This is used
// 		to determine the base network namespace for the lookup.
//
// 		*tuple_size* must be one of:
//
// 		**sizeof**\ (*tuple*\ **->ipv4**)
// 			Look for an IPv4 socket.
// 		**sizeof**\ (*tuple*\ **->ipv6**)
// 			Look for an IPv6 socket.
//
// 		If the *netns* is a negative signed 32-bit integer, then the
// 		socket lookup table in the netns associated with the *ctx*
// 		will be used. For the TC hooks, this is the netns of the device
// 		in the skb. For socket hooks, this is the netns of the socket.
// 		If *netns* is any other signed 32-bit value greater than or
// 		equal to zero then it specifies the ID of the netns relative to
// 		the netns associated with the *ctx*. *netns* values beyond the
// 		range of 32-bit integers are reserved for future use.
//
// 		All values for *flags* are reserved for future usage, and must
// 		be left at zero.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_NET** configuration option.
// 	Return
// 		Pointer to **struct bpf_sock**, or **NULL** in case of failure.
// 		For sockets with reuseport option, the **struct bpf_sock**
// 		result is from *reuse*\ **->socks**\ [] using the hash of the
// 		tuple.
//
// long bpf_sk_release(void *sock)
// 	Description
// 		Release the reference held by *sock*. *sock* must be a
// 		non-**NULL** pointer that was returned from
// 		**bpf_sk_lookup_xxx**\ ().
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_push_elem(struct bpf_map *map, const void *value, u64 flags)
// 	Description
// 		Push an element *value* in *map*. *flags* is one of:
//
// 		**BPF_EXIST**
// 			If the queue/stack is full, the oldest element is
// 			removed to make room for this.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_pop_elem(struct bpf_map *map, void *value)
// 	Description
// 		Pop an element from *map*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_map_peek_elem(struct bpf_map *map, void *value)
// 	Description
// 		Get an element from *map* without removing it.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_msg_push_data(struct sk_msg_buff *msg, u32 start, u32 len, u64 flags)
// 	Description
// 		For socket policies, insert *len* bytes into *msg* at offset
// 		*start*.
//
// 		If a program of type **BPF_PROG_TYPE_SK_MSG** is run on a
// 		*msg* it may want to insert metadata or options into the *msg*.
// 		This can later be read and used by any of the lower layer BPF
// 		hooks.
//
// 		This helper may fail if under memory pressure (a malloc
// 		fails) in these cases BPF programs will get an appropriate
// 		error and BPF programs will need to handle them.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_msg_pop_data(struct sk_msg_buff *msg, u32 start, u32 len, u64 flags)
// 	Description
// 		Will remove *len* bytes from a *msg* starting at byte *start*.
// 		This may result in **ENOMEM** errors under certain situations if
// 		an allocation and copy are required due to a full ring buffer.
// 		However, the helper will try to avoid doing the allocation
// 		if possible. Other errors can occur if input parameters are
// 		invalid either due to *start* byte not being valid part of *msg*
// 		payload and/or *pop* value being to large.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_rc_pointer_rel(void *ctx, s32 rel_x, s32 rel_y)
// 	Description
// 		This helper is used in programs implementing IR decoding, to
// 		report a successfully decoded pointer movement.
//
// 		The *ctx* should point to the lirc sample as passed into
// 		the program.
//
// 		This helper is only available is the kernel was compiled with
// 		the **CONFIG_BPF_LIRC_MODE2** configuration option set to
// 		"**y**".
// 	Return
// 		0
//
// long bpf_spin_lock(struct bpf_spin_lock *lock)
// 	Description
// 		Acquire a spinlock represented by the pointer *lock*, which is
// 		stored as part of a value of a map. Taking the lock allows to
// 		safely update the rest of the fields in that value. The
// 		spinlock can (and must) later be released with a call to
// 		**bpf_spin_unlock**\ (\ *lock*\ ).
//
// 		Spinlocks in BPF programs come with a number of restrictions
// 		and constraints:
//
// 		* **bpf_spin_lock** objects are only allowed inside maps of
// 		  types **BPF_MAP_TYPE_HASH** and **BPF_MAP_TYPE_ARRAY** (this
// 		  list could be extended in the future).
// 		* BTF description of the map is mandatory.
// 		* The BPF program can take ONE lock at a time, since taking two
// 		  or more could cause dead locks.
// 		* Only one **struct bpf_spin_lock** is allowed per map element.
// 		* When the lock is taken, calls (either BPF to BPF or helpers)
// 		  are not allowed.
// 		* The **BPF_LD_ABS** and **BPF_LD_IND** instructions are not
// 		  allowed inside a spinlock-ed region.
// 		* The BPF program MUST call **bpf_spin_unlock**\ () to release
// 		  the lock, on all execution paths, before it returns.
// 		* The BPF program can access **struct bpf_spin_lock** only via
// 		  the **bpf_spin_lock**\ () and **bpf_spin_unlock**\ ()
// 		  helpers. Loading or storing data into the **struct
// 		  bpf_spin_lock** *lock*\ **;** field of a map is not allowed.
// 		* To use the **bpf_spin_lock**\ () helper, the BTF description
// 		  of the map value must be a struct and have **struct
// 		  bpf_spin_lock** *anyname*\ **;** field at the top level.
// 		  Nested lock inside another struct is not allowed.
// 		* The **struct bpf_spin_lock** *lock* field in a map value must
// 		  be aligned on a multiple of 4 bytes in that value.
// 		* Syscall with command **BPF_MAP_LOOKUP_ELEM** does not copy
// 		  the **bpf_spin_lock** field to user space.
// 		* Syscall with command **BPF_MAP_UPDATE_ELEM**, or update from
// 		  a BPF program, do not update the **bpf_spin_lock** field.
// 		* **bpf_spin_lock** cannot be on the stack or inside a
// 		  networking packet (it can only be inside of a map values).
// 		* **bpf_spin_lock** is available to root only.
// 		* Tracing programs and socket filter programs cannot use
// 		  **bpf_spin_lock**\ () due to insufficient preemption checks
// 		  (but this may change in the future).
// 		* **bpf_spin_lock** is not allowed in inner maps of map-in-map.
// 	Return
// 		0
//
// long bpf_spin_unlock(struct bpf_spin_lock *lock)
// 	Description
// 		Release the *lock* previously locked by a call to
// 		**bpf_spin_lock**\ (\ *lock*\ ).
// 	Return
// 		0
//
// struct bpf_sock *bpf_sk_fullsock(struct bpf_sock *sk)
// 	Description
// 		This helper gets a **struct bpf_sock** pointer such
// 		that all the fields in this **bpf_sock** can be accessed.
// 	Return
// 		A **struct bpf_sock** pointer on success, or **NULL** in
// 		case of failure.
//
// struct bpf_tcp_sock *bpf_tcp_sock(struct bpf_sock *sk)
// 	Description
// 		This helper gets a **struct bpf_tcp_sock** pointer from a
// 		**struct bpf_sock** pointer.
// 	Return
// 		A **struct bpf_tcp_sock** pointer on success, or **NULL** in
// 		case of failure.
//
// long bpf_skb_ecn_set_ce(struct sk_buff *skb)
// 	Description
// 		Set ECN (Explicit Congestion Notification) field of IP header
// 		to **CE** (Congestion Encountered) if current value is **ECT**
// 		(ECN Capable Transport). Otherwise, do nothing. Works with IPv6
// 		and IPv4.
// 	Return
// 		1 if the **CE** flag is set (either by the current helper call
// 		or because it was already present), 0 if it is not set.
//
// struct bpf_sock *bpf_get_listener_sock(struct bpf_sock *sk)
// 	Description
// 		Return a **struct bpf_sock** pointer in **TCP_LISTEN** state.
// 		**bpf_sk_release**\ () is unnecessary and not allowed.
// 	Return
// 		A **struct bpf_sock** pointer on success, or **NULL** in
// 		case of failure.
//
// struct bpf_sock *bpf_skc_lookup_tcp(void *ctx, struct bpf_sock_tuple *tuple, u32 tuple_size, u64 netns, u64 flags)
// 	Description
// 		Look for TCP socket matching *tuple*, optionally in a child
// 		network namespace *netns*. The return value must be checked,
// 		and if non-**NULL**, released via **bpf_sk_release**\ ().
//
// 		This function is identical to **bpf_sk_lookup_tcp**\ (), except
// 		that it also returns timewait or request sockets. Use
// 		**bpf_sk_fullsock**\ () or **bpf_tcp_sock**\ () to access the
// 		full structure.
//
// 		This helper is available only if the kernel was compiled with
// 		**CONFIG_NET** configuration option.
// 	Return
// 		Pointer to **struct bpf_sock**, or **NULL** in case of failure.
// 		For sockets with reuseport option, the **struct bpf_sock**
// 		result is from *reuse*\ **->socks**\ [] using the hash of the
// 		tuple.
//
// long bpf_tcp_check_syncookie(void *sk, void *iph, u32 iph_len, struct tcphdr *th, u32 th_len)
// 	Description
// 		Check whether *iph* and *th* contain a valid SYN cookie ACK for
// 		the listening socket in *sk*.
//
// 		*iph* points to the start of the IPv4 or IPv6 header, while
// 		*iph_len* contains **sizeof**\ (**struct iphdr**) or
// 		**sizeof**\ (**struct ipv6hdr**).
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		0 if *iph* and *th* are a valid SYN cookie ACK, or a negative
// 		error otherwise.
//
// long bpf_sysctl_get_name(struct bpf_sysctl *ctx, char *buf, size_t buf_len, u64 flags)
// 	Description
// 		Get name of sysctl in /proc/sys/ and copy it into provided by
// 		program buffer *buf* of size *buf_len*.
//
// 		The buffer is always NUL terminated, unless it's zero-sized.
//
// 		If *flags* is zero, full name (e.g. "net/ipv4/tcp_mem") is
// 		copied. Use **BPF_F_SYSCTL_BASE_NAME** flag to copy base name
// 		only (e.g. "tcp_mem").
// 	Return
// 		Number of character copied (not including the trailing NUL).
//
// 		**-E2BIG** if the buffer wasn't big enough (*buf* will contain
// 		truncated name in this case).
//
// long bpf_sysctl_get_current_value(struct bpf_sysctl *ctx, char *buf, size_t buf_len)
// 	Description
// 		Get current value of sysctl as it is presented in /proc/sys
// 		(incl. newline, etc), and copy it as a string into provided
// 		by program buffer *buf* of size *buf_len*.
//
// 		The whole value is copied, no matter what file position user
// 		space issued e.g. sys_read at.
//
// 		The buffer is always NUL terminated, unless it's zero-sized.
// 	Return
// 		Number of character copied (not including the trailing NUL).
//
// 		**-E2BIG** if the buffer wasn't big enough (*buf* will contain
// 		truncated name in this case).
//
// 		**-EINVAL** if current value was unavailable, e.g. because
// 		sysctl is uninitialized and read returns -EIO for it.
//
// long bpf_sysctl_get_new_value(struct bpf_sysctl *ctx, char *buf, size_t buf_len)
// 	Description
// 		Get new value being written by user space to sysctl (before
// 		the actual write happens) and copy it as a string into
// 		provided by program buffer *buf* of size *buf_len*.
//
// 		User space may write new value at file position > 0.
//
// 		The buffer is always NUL terminated, unless it's zero-sized.
// 	Return
// 		Number of character copied (not including the trailing NUL).
//
// 		**-E2BIG** if the buffer wasn't big enough (*buf* will contain
// 		truncated name in this case).
//
// 		**-EINVAL** if sysctl is being read.
//
// long bpf_sysctl_set_new_value(struct bpf_sysctl *ctx, const char *buf, size_t buf_len)
// 	Description
// 		Override new value being written by user space to sysctl with
// 		value provided by program in buffer *buf* of size *buf_len*.
//
// 		*buf* should contain a string in same form as provided by user
// 		space on sysctl write.
//
// 		User space may write new value at file position > 0. To override
// 		the whole sysctl value file position should be set to zero.
// 	Return
// 		0 on success.
//
// 		**-E2BIG** if the *buf_len* is too big.
//
// 		**-EINVAL** if sysctl is being read.
//
// long bpf_strtol(const char *buf, size_t buf_len, u64 flags, long *res)
// 	Description
// 		Convert the initial part of the string from buffer *buf* of
// 		size *buf_len* to a long integer according to the given base
// 		and save the result in *res*.
//
// 		The string may begin with an arbitrary amount of white space
// 		(as determined by **isspace**\ (3)) followed by a single
// 		optional '**-**' sign.
//
// 		Five least significant bits of *flags* encode base, other bits
// 		are currently unused.
//
// 		Base must be either 8, 10, 16 or 0 to detect it automatically
// 		similar to user space **strtol**\ (3).
// 	Return
// 		Number of characters consumed on success. Must be positive but
// 		no more than *buf_len*.
//
// 		**-EINVAL** if no valid digits were found or unsupported base
// 		was provided.
//
// 		**-ERANGE** if resulting value was out of range.
//
// long bpf_strtoul(const char *buf, size_t buf_len, u64 flags, unsigned long *res)
// 	Description
// 		Convert the initial part of the string from buffer *buf* of
// 		size *buf_len* to an unsigned long integer according to the
// 		given base and save the result in *res*.
//
// 		The string may begin with an arbitrary amount of white space
// 		(as determined by **isspace**\ (3)).
//
// 		Five least significant bits of *flags* encode base, other bits
// 		are currently unused.
//
// 		Base must be either 8, 10, 16 or 0 to detect it automatically
// 		similar to user space **strtoul**\ (3).
// 	Return
// 		Number of characters consumed on success. Must be positive but
// 		no more than *buf_len*.
//
// 		**-EINVAL** if no valid digits were found or unsupported base
// 		was provided.
//
// 		**-ERANGE** if resulting value was out of range.
//
// void *bpf_sk_storage_get(struct bpf_map *map, void *sk, void *value, u64 flags)
// 	Description
// 		Get a bpf-local-storage from a *sk*.
//
// 		Logically, it could be thought of getting the value from
// 		a *map* with *sk* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *sk*) except this
// 		helper enforces the key must be a full socket and the map must
// 		be a **BPF_MAP_TYPE_SK_STORAGE** also.
//
// 		Underneath, the value is stored locally at *sk* instead of
// 		the *map*.  The *map* is used as the bpf-local-storage
// 		"type". The bpf-local-storage "type" (i.e. the *map*) is
// 		searched against all bpf-local-storages residing at *sk*.
//
// 		*sk* is a kernel **struct sock** pointer for LSM program.
// 		*sk* is a **struct bpf_sock** pointer for other program types.
//
// 		An optional *flags* (**BPF_SK_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf-local-storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_SK_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf-local-storage.  If *value* is
// 		**NULL**, the new bpf-local-storage will be zero initialized.
// 	Return
// 		A bpf-local-storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf-local-storage.
//
// long bpf_sk_storage_delete(struct bpf_map *map, void *sk)
// 	Description
// 		Delete a bpf-local-storage from a *sk*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf-local-storage cannot be found.
// 		**-EINVAL** if sk is not a fullsock (e.g. a request_sock).
//
// long bpf_send_signal(u32 sig)
// 	Description
// 		Send signal *sig* to the process of the current task.
// 		The signal may be delivered to any of this process's threads.
// 	Return
// 		0 on success or successfully queued.
//
// 		**-EBUSY** if work queue under nmi is full.
//
// 		**-EINVAL** if *sig* is invalid.
//
// 		**-EPERM** if no permission to send the *sig*.
//
// 		**-EAGAIN** if bpf program can try again.
//
// s64 bpf_tcp_gen_syncookie(void *sk, void *iph, u32 iph_len, struct tcphdr *th, u32 th_len)
// 	Description
// 		Try to issue a SYN cookie for the packet with corresponding
// 		IP/TCP headers, *iph* and *th*, on the listening socket in *sk*.
//
// 		*iph* points to the start of the IPv4 or IPv6 header, while
// 		*iph_len* contains **sizeof**\ (**struct iphdr**) or
// 		**sizeof**\ (**struct ipv6hdr**).
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header with options (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		On success, lower 32 bits hold the generated SYN cookie in
// 		followed by 16 bits which hold the MSS value for that cookie,
// 		and the top 16 bits are unused.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EINVAL** SYN cookie cannot be issued due to error
//
// 		**-ENOENT** SYN cookie should not be issued (no SYN flood)
//
// 		**-EOPNOTSUPP** kernel configuration does not enable SYN cookies
//
// 		**-EPROTONOSUPPORT** IP packet version is not 4 or 6
//
// long bpf_skb_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)
// 	Description
// 		Write raw *data* blob into a special BPF perf event held by
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. This perf
// 		event must have the following attributes: **PERF_SAMPLE_RAW**
// 		as **sample_type**, **PERF_TYPE_SOFTWARE** as **type**, and
// 		**PERF_COUNT_SW_BPF_OUTPUT** as **config**.
//
// 		The *flags* are used to indicate the index in *map* for which
// 		the value must be put, masked with **BPF_F_INDEX_MASK**.
// 		Alternatively, *flags* can be set to **BPF_F_CURRENT_CPU**
// 		to indicate that the index of the current CPU core should be
// 		used.
//
// 		The value to write, of *size*, is passed through eBPF stack and
// 		pointed by *data*.
//
// 		*ctx* is a pointer to in-kernel struct sk_buff.
//
// 		This helper is similar to **bpf_perf_event_output**\ () but
// 		restricted to raw_tracepoint bpf programs.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_user(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Safely attempt to read *size* bytes from user space address
// 		*unsafe_ptr* and store the data in *dst*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_kernel(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Safely attempt to read *size* bytes from kernel space address
// 		*unsafe_ptr* and store the data in *dst*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_probe_read_user_str(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Copy a NUL terminated string from an unsafe user address
// 		*unsafe_ptr* to *dst*. The *size* should include the
// 		terminating NUL byte. In case the string length is smaller than
// 		*size*, the target is not padded with further NUL bytes. If the
// 		string length is larger than *size*, just *size*-1 bytes are
// 		copied and the last byte is set to NUL.
//
// 		On success, returns the number of bytes that were written,
// 		including the terminal NUL. This makes this helper useful in
// 		tracing programs for reading strings, and more importantly to
// 		get its length at runtime. See the following snippet:
//
// 		::
//
// 			SEC("kprobe/sys_open")
// 			void bpf_sys_open(struct pt_regs *ctx)
// 			{
// 			        char buf[PATHLEN]; // PATHLEN is defined to 256
// 			        int res = bpf_probe_read_user_str(buf, sizeof(buf),
// 				                                  ctx->di);
//
// 				// Consume buf, for example push it to
// 				// userspace via bpf_perf_event_output(); we
// 				// can use res (the string length) as event
// 				// size, after checking its boundaries.
// 			}
//
// 		In comparison, using **bpf_probe_read_user**\ () helper here
// 		instead to read the string would require to estimate the length
// 		at compile time, and would often result in copying more memory
// 		than necessary.
//
// 		Another useful use case is when parsing individual process
// 		arguments or individual environment variables navigating
// 		*current*\ **->mm->arg_start** and *current* * 		**->mm->env_start**: using this helper and the return value,
// 		one can quickly iterate at the right offset of the memory area.
// 	Return
// 		On success, the strictly positive length of the output string,
// 		including the trailing NUL character. On error, a negative
// 		value.
//
// long bpf_probe_read_kernel_str(void *dst, u32 size, const void *unsafe_ptr)
// 	Description
// 		Copy a NUL terminated string from an unsafe kernel address *unsafe_ptr*
// 		to *dst*. Same semantics as with **bpf_probe_read_user_str**\ () apply.
// 	Return
// 		On success, the strictly positive length of the string, including
// 		the trailing NUL character. On error, a negative value.
//
// long bpf_tcp_send_ack(void *tp, u32 rcv_nxt)
// 	Description
// 		Send out a tcp-ack. *tp* is the in-kernel struct **tcp_sock**.
// 		*rcv_nxt* is the ack_seq to be sent out.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_send_signal_thread(u32 sig)
// 	Description
// 		Send signal *sig* to the thread corresponding to the current task.
// 	Return
// 		0 on success or successfully queued.
//
// 		**-EBUSY** if work queue under nmi is full.
//
// 		**-EINVAL** if *sig* is invalid.
//
// 		**-EPERM** if no permission to send the *sig*.
//
// 		**-EAGAIN** if bpf program can try again.
//
// u64 bpf_jiffies64(void)
// 	Description
// 		Obtain the 64bit jiffies
// 	Return
// 		The 64 bit jiffies
//
// long bpf_read_branch_records(struct bpf_perf_event_data *ctx, void *buf, u32 size, u64 flags)
// 	Description
// 		For an eBPF program attached to a perf event, retrieve the
// 		branch records (**struct perf_branch_entry**) associated to *ctx*
// 		and store it in the buffer pointed by *buf* up to size
// 		*size* bytes.
// 	Return
// 		On success, number of bytes written to *buf*. On error, a
// 		negative value.
//
// 		The *flags* can be set to **BPF_F_GET_BRANCH_RECORDS_SIZE** to
// 		instead return the number of bytes required to store all the
// 		branch entries. If this flag is set, *buf* may be NULL.
//
// 		**-EINVAL** if arguments invalid or **size** not a multiple
// 		of **sizeof**\ (**struct perf_branch_entry**\ ).
//
// 		**-ENOENT** if architecture does not support branch records.
//
// long bpf_get_ns_current_pid_tgid(u64 dev, u64 ino, struct bpf_pidns_info *nsdata, u32 size)
// 	Description
// 		Returns 0 on success, values for *pid* and *tgid* as seen from the current
// 		*namespace* will be returned in *nsdata*.
// 	Return
// 		0 on success, or one of the following in case of failure:
//
// 		**-EINVAL** if dev and inum supplied don't match dev_t and inode number
//              with nsfs of current task, or if dev conversion to dev_t lost high bits.
//
// 		**-ENOENT** if pidns does not exists for the current task.
//
// long bpf_xdp_output(void *ctx, struct bpf_map *map, u64 flags, void *data, u64 size)
// 	Description
// 		Write raw *data* blob into a special BPF perf event held by
// 		*map* of type **BPF_MAP_TYPE_PERF_EVENT_ARRAY**. This perf
// 		event must have the following attributes: **PERF_SAMPLE_RAW**
// 		as **sample_type**, **PERF_TYPE_SOFTWARE** as **type**, and
// 		**PERF_COUNT_SW_BPF_OUTPUT** as **config**.
//
// 		The *flags* are used to indicate the index in *map* for which
// 		the value must be put, masked with **BPF_F_INDEX_MASK**.
// 		Alternatively, *flags* can be set to **BPF_F_CURRENT_CPU**
// 		to indicate that the index of the current CPU core should be
// 		used.
//
// 		The value to write, of *size*, is passed through eBPF stack and
// 		pointed by *data*.
//
// 		*ctx* is a pointer to in-kernel struct xdp_buff.
//
// 		This helper is similar to **bpf_perf_eventoutput**\ () but
// 		restricted to raw_tracepoint bpf programs.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_get_netns_cookie(void *ctx)
// 	Description
// 		Retrieve the cookie (generated by the kernel) of the network
// 		namespace the input *ctx* is associated with. The network
// 		namespace cookie remains stable for its lifetime and provides
// 		a global identifier that can be assumed unique. If *ctx* is
// 		NULL, then the helper returns the cookie for the initial
// 		network namespace. The cookie itself is very similar to that
// 		of **bpf_get_socket_cookie**\ () helper, but for network
// 		namespaces instead of sockets.
// 	Return
// 		A 8-byte long opaque number.
//
// u64 bpf_get_current_ancestor_cgroup_id(int ancestor_level)
// 	Description
// 		Return id of cgroup v2 that is ancestor of the cgroup associated
// 		with the current task at the *ancestor_level*. The root cgroup
// 		is at *ancestor_level* zero and each step down the hierarchy
// 		increments the level. If *ancestor_level* == level of cgroup
// 		associated with the current task, then return value will be the
// 		same as that of **bpf_get_current_cgroup_id**\ ().
//
// 		The helper is useful to implement policies based on cgroups
// 		that are upper in hierarchy than immediate cgroup associated
// 		with the current task.
//
// 		The format of returned id and helper limitations are same as in
// 		**bpf_get_current_cgroup_id**\ ().
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// long bpf_sk_assign(struct sk_buff *skb, void *sk, u64 flags)
// 	Description
// 		Helper is overloaded depending on BPF program type. This
// 		description applies to **BPF_PROG_TYPE_SCHED_CLS** and
// 		**BPF_PROG_TYPE_SCHED_ACT** programs.
//
// 		Assign the *sk* to the *skb*. When combined with appropriate
// 		routing configuration to receive the packet towards the socket,
// 		will cause *skb* to be delivered to the specified socket.
// 		Subsequent redirection of *skb* via  **bpf_redirect**\ (),
// 		**bpf_clone_redirect**\ () or other methods outside of BPF may
// 		interfere with successful delivery to the socket.
//
// 		This operation is only valid from TC ingress path.
//
// 		The *flags* argument must be zero.
// 	Return
// 		0 on success, or a negative error in case of failure:
//
// 		**-EINVAL** if specified *flags* are not supported.
//
// 		**-ENOENT** if the socket is unavailable for assignment.
//
// 		**-ENETUNREACH** if the socket is unreachable (wrong netns).
//
// 		**-EOPNOTSUPP** if the operation is not supported, for example
// 		a call from outside of TC ingress.
//
// long bpf_sk_assign(struct bpf_sk_lookup *ctx, struct bpf_sock *sk, u64 flags)
// 	Description
// 		Helper is overloaded depending on BPF program type. This
// 		description applies to **BPF_PROG_TYPE_SK_LOOKUP** programs.
//
// 		Select the *sk* as a result of a socket lookup.
//
// 		For the operation to succeed passed socket must be compatible
// 		with the packet description provided by the *ctx* object.
//
// 		L4 protocol (**IPPROTO_TCP** or **IPPROTO_UDP**) must
// 		be an exact match. While IP family (**AF_INET** or
// 		**AF_INET6**) must be compatible, that is IPv6 sockets
// 		that are not v6-only can be selected for IPv4 packets.
//
// 		Only TCP listeners and UDP unconnected sockets can be
// 		selected. *sk* can also be NULL to reset any previous
// 		selection.
//
// 		*flags* argument can combination of following values:
//
// 		* **BPF_SK_LOOKUP_F_REPLACE** to override the previous
// 		  socket selection, potentially done by a BPF program
// 		  that ran before us.
//
// 		* **BPF_SK_LOOKUP_F_NO_REUSEPORT** to skip
// 		  load-balancing within reuseport group for the socket
// 		  being selected.
//
// 		On success *ctx->sk* will point to the selected socket.
//
// 	Return
// 		0 on success, or a negative errno in case of failure.
//
// 		* **-EAFNOSUPPORT** if socket family (*sk->family*) is
// 		  not compatible with packet family (*ctx->family*).
//
// 		* **-EEXIST** if socket has been already selected,
// 		  potentially by another program, and
// 		  **BPF_SK_LOOKUP_F_REPLACE** flag was not specified.
//
// 		* **-EINVAL** if unsupported flags were specified.
//
// 		* **-EPROTOTYPE** if socket L4 protocol
// 		  (*sk->protocol*) doesn't match packet protocol
// 		  (*ctx->protocol*).
//
// 		* **-ESOCKTNOSUPPORT** if socket is not in allowed
// 		  state (TCP listening or UDP unconnected).
//
// u64 bpf_ktime_get_boot_ns(void)
// 	Description
// 		Return the time elapsed since system boot, in nanoseconds.
// 		Does include the time the system was suspended.
// 		See: **clock_gettime**\ (**CLOCK_BOOTTIME**)
// 	Return
// 		Current *ktime*.
//
// long bpf_seq_printf(struct seq_file *m, const char *fmt, u32 fmt_size, const void *data, u32 data_len)
// 	Description
// 		**bpf_seq_printf**\ () uses seq_file **seq_printf**\ () to print
// 		out the format string.
// 		The *m* represents the seq_file. The *fmt* and *fmt_size* are for
// 		the format string itself. The *data* and *data_len* are format string
// 		arguments. The *data* are a **u64** array and corresponding format string
// 		values are stored in the array. For strings and pointers where pointees
// 		are accessed, only the pointer values are stored in the *data* array.
// 		The *data_len* is the size of *data* in bytes - must be a multiple of 8.
//
// 		Formats **%s**, **%p{i,I}{4,6}** requires to read kernel memory.
// 		Reading kernel memory may fail due to either invalid address or
// 		valid address but requiring a major memory fault. If reading kernel memory
// 		fails, the string for **%s** will be an empty string, and the ip
// 		address for **%p{i,I}{4,6}** will be 0. Not returning error to
// 		bpf program is consistent with what **bpf_trace_printk**\ () does for now.
// 	Return
// 		0 on success, or a negative error in case of failure:
//
// 		**-EBUSY** if per-CPU memory copy buffer is busy, can try again
// 		by returning 1 from bpf program.
//
// 		**-EINVAL** if arguments are invalid, or if *fmt* is invalid/unsupported.
//
// 		**-E2BIG** if *fmt* contains too many format specifiers.
//
// 		**-EOVERFLOW** if an overflow happened: The same object will be tried again.
//
// long bpf_seq_write(struct seq_file *m, const void *data, u32 len)
// 	Description
// 		**bpf_seq_write**\ () uses seq_file **seq_write**\ () to write the data.
// 		The *m* represents the seq_file. The *data* and *len* represent the
// 		data to write in bytes.
// 	Return
// 		0 on success, or a negative error in case of failure:
//
// 		**-EOVERFLOW** if an overflow happened: The same object will be tried again.
//
// u64 bpf_sk_cgroup_id(void *sk)
// 	Description
// 		Return the cgroup v2 id of the socket *sk*.
//
// 		*sk* must be a non-**NULL** pointer to a socket, e.g. one
// 		returned from **bpf_sk_lookup_xxx**\ (),
// 		**bpf_sk_fullsock**\ (), etc. The format of returned id is
// 		same as in **bpf_skb_cgroup_id**\ ().
//
// 		This helper is available only if the kernel was compiled with
// 		the **CONFIG_SOCK_CGROUP_DATA** configuration option.
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// u64 bpf_sk_ancestor_cgroup_id(void *sk, int ancestor_level)
// 	Description
// 		Return id of cgroup v2 that is ancestor of cgroup associated
// 		with the *sk* at the *ancestor_level*.  The root cgroup is at
// 		*ancestor_level* zero and each step down the hierarchy
// 		increments the level. If *ancestor_level* == level of cgroup
// 		associated with *sk*, then return value will be same as that
// 		of **bpf_sk_cgroup_id**\ ().
//
// 		The helper is useful to implement policies based on cgroups
// 		that are upper in hierarchy than immediate cgroup associated
// 		with *sk*.
//
// 		The format of returned id and helper limitations are same as in
// 		**bpf_sk_cgroup_id**\ ().
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// long bpf_ringbuf_output(void *ringbuf, void *data, u64 size, u64 flags)
// 	Description
// 		Copy *size* bytes from *data* into a ring buffer *ringbuf*.
// 		If **BPF_RB_NO_WAKEUP** is specified in *flags*, no notification
// 		of new data availability is sent.
// 		If **BPF_RB_FORCE_WAKEUP** is specified in *flags*, notification
// 		of new data availability is sent unconditionally.
// 		If **0** is specified in *flags*, an adaptive notification
// 		of new data availability is sent.
//
// 		An adaptive notification is a notification sent whenever the user-space
// 		process has caught up and consumed all available payloads. In case the user-space
// 		process is still processing a previous payload, then no notification is needed
// 		as it will process the newly added payload automatically.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// void *bpf_ringbuf_reserve(void *ringbuf, u64 size, u64 flags)
// 	Description
// 		Reserve *size* bytes of payload in a ring buffer *ringbuf*.
// 		*flags* must be 0.
// 	Return
// 		Valid pointer with *size* bytes of memory available; NULL,
// 		otherwise.
//
// void bpf_ringbuf_submit(void *data, u64 flags)
// 	Description
// 		Submit reserved ring buffer sample, pointed to by *data*.
// 		If **BPF_RB_NO_WAKEUP** is specified in *flags*, no notification
// 		of new data availability is sent.
// 		If **BPF_RB_FORCE_WAKEUP** is specified in *flags*, notification
// 		of new data availability is sent unconditionally.
// 		If **0** is specified in *flags*, an adaptive notification
// 		of new data availability is sent.
//
// 		See 'bpf_ringbuf_output()' for the definition of adaptive notification.
// 	Return
// 		Nothing. Always succeeds.
//
// void bpf_ringbuf_discard(void *data, u64 flags)
// 	Description
// 		Discard reserved ring buffer sample, pointed to by *data*.
// 		If **BPF_RB_NO_WAKEUP** is specified in *flags*, no notification
// 		of new data availability is sent. Discarded records remain in
// 		the ring buffer until consumed by user space, so a later submit
// 		using adaptive wakeup might not wake up the consumer.
// 		If **BPF_RB_FORCE_WAKEUP** is specified in *flags*, notification
// 		of new data availability is sent unconditionally.
// 		If **0** is specified in *flags*, an adaptive notification
// 		of new data availability is sent.
//
// 		See 'bpf_ringbuf_output()' for the definition of adaptive notification.
// 	Return
// 		Nothing. Always succeeds.
//
// u64 bpf_ringbuf_query(void *ringbuf, u64 flags)
// 	Description
// 		Query various characteristics of provided ring buffer. What
// 		exactly is queries is determined by *flags*:
//
// 		* **BPF_RB_AVAIL_DATA**: Amount of data not yet consumed.
// 		* **BPF_RB_RING_SIZE**: The size of ring buffer.
// 		* **BPF_RB_CONS_POS**: Consumer position (can wrap around).
// 		* **BPF_RB_PROD_POS**: Producer(s) position (can wrap around).
// 		* **BPF_RB_OVERWRITE_POS**: Overwrite position (can wrap around).
//
// 		Data returned is just a momentary snapshot of actual values
// 		and could be inaccurate, so this facility should be used to
// 		power heuristics and for reporting, not to make 100% correct
// 		calculation.
// 	Return
// 		Requested value, or 0, if *flags* are not recognized.
//
// long bpf_csum_level(struct sk_buff *skb, u64 level)
// 	Description
// 		Change the skbs checksum level by one layer up or down, or
// 		reset it entirely to none in order to have the stack perform
// 		checksum validation. The level is applicable to the following
// 		protocols: TCP, UDP, GRE, SCTP, FCOE. For example, a decap of
// 		| ETH | IP | UDP | GUE | IP | TCP | into | ETH | IP | TCP |
// 		through **bpf_skb_adjust_room**\ () helper with passing in
// 		**BPF_F_ADJ_ROOM_NO_CSUM_RESET** flag would require one	call
// 		to **bpf_csum_level**\ () with **BPF_CSUM_LEVEL_DEC** since
// 		the UDP header is removed. Similarly, an encap of the latter
// 		into the former could be accompanied by a helper call to
// 		**bpf_csum_level**\ () with **BPF_CSUM_LEVEL_INC** if the
// 		skb is still intended to be processed in higher layers of the
// 		stack instead of just egressing at tc.
//
// 		There are three supported level settings at this time:
//
// 		* **BPF_CSUM_LEVEL_INC**: Increases skb->csum_level for skbs
// 		  with CHECKSUM_UNNECESSARY.
// 		* **BPF_CSUM_LEVEL_DEC**: Decreases skb->csum_level for skbs
// 		  with CHECKSUM_UNNECESSARY.
// 		* **BPF_CSUM_LEVEL_RESET**: Resets skb->csum_level to 0 and
// 		  sets CHECKSUM_NONE to force checksum validation by the stack.
// 		* **BPF_CSUM_LEVEL_QUERY**: No-op, returns the current
// 		  skb->csum_level.
// 	Return
// 		0 on success, or a negative error in case of failure. In the
// 		case of **BPF_CSUM_LEVEL_QUERY**, the current skb->csum_level
// 		is returned or the error code -EACCES in case the skb is not
// 		subject to CHECKSUM_UNNECESSARY.
//
// struct tcp6_sock *bpf_skc_to_tcp6_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp6_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct tcp_sock *bpf_skc_to_tcp_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct tcp_timewait_sock *bpf_skc_to_tcp_timewait_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp_timewait_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct tcp_request_sock *bpf_skc_to_tcp_request_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *tcp_request_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// struct udp6_sock *bpf_skc_to_udp6_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *udp6_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// long bpf_get_task_stack(struct task_struct *task, void *buf, u32 size, u64 flags)
// 	Description
// 		Return a user or a kernel stack in bpf program provided buffer.
// 		Note: the user stack will only be populated if the *task* is
// 		the current task; all other tasks will return -EOPNOTSUPP.
// 		To achieve this, the helper needs *task*, which is a valid
// 		pointer to **struct task_struct**. To store the stacktrace, the
// 		bpf program provides *buf* with a nonnegative *size*.
//
// 		The last argument, *flags*, holds the number of stack frames to
// 		skip (from 0 to 255), masked with
// 		**BPF_F_SKIP_FIELD_MASK**. The next bits can be used to set
// 		the following flags:
//
// 		**BPF_F_USER_STACK**
// 			Collect a user space stack instead of a kernel stack.
// 			The *task* must be the current task.
// 		**BPF_F_USER_BUILD_ID**
// 			Collect buildid+offset instead of ips for user stack,
// 			only valid if **BPF_F_USER_STACK** is also specified.
//
// 		**bpf_get_task_stack**\ () can collect up to
// 		**PERF_MAX_STACK_DEPTH** both kernel and user frames, subject
// 		to sufficient large buffer size. Note that
// 		this limit can be controlled with the **sysctl** program, and
// 		that it should be manually increased in order to profile long
// 		user stacks (such as stacks for Java programs). To do so, use:
//
// 		::
//
// 			# sysctl kernel.perf_event_max_stack=<new value>
// 	Return
// 		The non-negative copied *buf* length equal to or less than
// 		*size* on success, or a negative error in case of failure.
//
// long bpf_load_hdr_opt(struct bpf_sock_ops *skops, void *searchby_res, u32 len, u64 flags)
// 	Description
// 		Load header option.  Support reading a particular TCP header
// 		option for bpf program (**BPF_PROG_TYPE_SOCK_OPS**).
//
// 		If *flags* is 0, it will search the option from the
// 		*skops*\ **->skb_data**.  The comment in **struct bpf_sock_ops**
// 		has details on what skb_data contains under different
// 		*skops*\ **->op**.
//
// 		The first byte of the *searchby_res* specifies the
// 		kind that it wants to search.
//
// 		If the searching kind is an experimental kind
// 		(i.e. 253 or 254 according to RFC6994).  It also
// 		needs to specify the "magic" which is either
// 		2 bytes or 4 bytes.  It then also needs to
// 		specify the size of the magic by using
// 		the 2nd byte which is "kind-length" of a TCP
// 		header option and the "kind-length" also
// 		includes the first 2 bytes "kind" and "kind-length"
// 		itself as a normal TCP header option also does.
//
// 		For example, to search experimental kind 254 with
// 		2 byte magic 0xeB9F, the searchby_res should be
// 		[ 254, 4, 0xeB, 0x9F, 0, 0, .... 0 ].
//
// 		To search for the standard window scale option (3),
// 		the *searchby_res* should be [ 3, 0, 0, .... 0 ].
// 		Note, kind-length must be 0 for regular option.
//
// 		Searching for No-Op (0) and End-of-Option-List (1) are
// 		not supported.
//
// 		*len* must be at least 2 bytes which is the minimal size
// 		of a header option.
//
// 		Supported flags:
//
// 		* **BPF_LOAD_HDR_OPT_TCP_SYN** to search from the
// 		  saved_syn packet or the just-received syn packet.
//
// 	Return
// 		> 0 when found, the header option is copied to *searchby_res*.
// 		The return value is the total length copied. On failure, a
// 		negative error code is returned:
//
// 		**-EINVAL** if a parameter is invalid.
//
// 		**-ENOMSG** if the option is not found.
//
// 		**-ENOENT** if no syn packet is available when
// 		**BPF_LOAD_HDR_OPT_TCP_SYN** is used.
//
// 		**-ENOSPC** if there is not enough space.  Only *len* number of
// 		bytes are copied.
//
// 		**-EFAULT** on failure to parse the header options in the
// 		packet.
//
// 		**-EPERM** if the helper cannot be used under the current
// 		*skops*\ **->op**.
//
// long bpf_store_hdr_opt(struct bpf_sock_ops *skops, const void *from, u32 len, u64 flags)
// 	Description
// 		Store header option.  The data will be copied
// 		from buffer *from* with length *len* to the TCP header.
//
// 		The buffer *from* should have the whole option that
// 		includes the kind, kind-length, and the actual
// 		option data.  The *len* must be at least kind-length
// 		long.  The kind-length does not have to be 4 byte
// 		aligned.  The kernel will take care of the padding
// 		and setting the 4 bytes aligned value to th->doff.
//
// 		This helper will check for duplicated option
// 		by searching the same option in the outgoing skb.
//
// 		This helper can only be called during
// 		**BPF_SOCK_OPS_WRITE_HDR_OPT_CB**.
//
// 	Return
// 		0 on success, or negative error in case of failure:
//
// 		**-EINVAL** If param is invalid.
//
// 		**-ENOSPC** if there is not enough space in the header.
// 		Nothing has been written
//
// 		**-EEXIST** if the option already exists.
//
// 		**-EFAULT** on failure to parse the existing header options.
//
// 		**-EPERM** if the helper cannot be used under the current
// 		*skops*\ **->op**.
//
// long bpf_reserve_hdr_opt(struct bpf_sock_ops *skops, u32 len, u64 flags)
// 	Description
// 		Reserve *len* bytes for the bpf header option.  The
// 		space will be used by **bpf_store_hdr_opt**\ () later in
// 		**BPF_SOCK_OPS_WRITE_HDR_OPT_CB**.
//
// 		If **bpf_reserve_hdr_opt**\ () is called multiple times,
// 		the total number of bytes will be reserved.
//
// 		This helper can only be called during
// 		**BPF_SOCK_OPS_HDR_OPT_LEN_CB**.
//
// 	Return
// 		0 on success, or negative error in case of failure:
//
// 		**-EINVAL** if a parameter is invalid.
//
// 		**-ENOSPC** if there is not enough space in the header.
//
// 		**-EPERM** if the helper cannot be used under the current
// 		*skops*\ **->op**.
//
// void *bpf_inode_storage_get(struct bpf_map *map, void *inode, void *value, u64 flags)
// 	Description
// 		Get a bpf_local_storage from an *inode*.
//
// 		Logically, it could be thought of as getting the value from
// 		a *map* with *inode* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *inode*) except this
// 		helper enforces the key must be an inode and the map must also
// 		be a **BPF_MAP_TYPE_INODE_STORAGE**.
//
// 		Underneath, the value is stored locally at *inode* instead of
// 		the *map*.  The *map* is used as the bpf-local-storage
// 		"type". The bpf-local-storage "type" (i.e. the *map*) is
// 		searched against all bpf_local_storage residing at *inode*.
//
// 		An optional *flags* (**BPF_LOCAL_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf_local_storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_LOCAL_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf_local_storage.  If *value* is
// 		**NULL**, the new bpf_local_storage will be zero initialized.
// 	Return
// 		A bpf_local_storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf_local_storage.
//
// int bpf_inode_storage_delete(struct bpf_map *map, void *inode)
// 	Description
// 		Delete a bpf_local_storage from an *inode*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf_local_storage cannot be found.
//
// long bpf_d_path(const struct path *path, char *buf, u32 sz)
// 	Description
// 		Return full path for given **struct path** object, which
// 		needs to be the kernel BTF *path* object. The path is
// 		returned in the provided buffer *buf* of size *sz* and
// 		is zero terminated.
//
// 	Return
// 		On success, the strictly positive length of the string,
// 		including the trailing NUL character. On error, a negative
// 		value.
//
// long bpf_copy_from_user(void *dst, u32 size, const void *user_ptr)
// 	Description
// 		Read *size* bytes from user space address *user_ptr* and store
// 		the data in *dst*. This is a wrapper of **copy_from_user**\ ().
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_snprintf_btf(char *str, u32 str_size, struct btf_ptr *ptr, u32 btf_ptr_size, u64 flags)
// 	Description
// 		Use BTF to store a string representation of *ptr*->ptr in *str*,
// 		using *ptr*->type_id.  This value should specify the type
// 		that *ptr*->ptr points to. LLVM __builtin_btf_type_id(type, 1)
// 		can be used to look up vmlinux BTF type ids. Traversing the
// 		data structure using BTF, the type information and values are
// 		stored in the first *str_size* - 1 bytes of *str*.  Safe copy of
// 		the pointer data is carried out to avoid kernel crashes during
// 		operation.  Smaller types can use string space on the stack;
// 		larger programs can use map data to store the string
// 		representation.
//
// 		The string can be subsequently shared with userspace via
// 		bpf_perf_event_output() or ring buffer interfaces.
// 		bpf_trace_printk() is to be avoided as it places too small
// 		a limit on string size to be useful.
//
// 		*flags* is a combination of
//
// 		**BTF_F_COMPACT**
// 			no formatting around type information
// 		**BTF_F_NONAME**
// 			no struct/union member names/types
// 		**BTF_F_PTR_RAW**
// 			show raw (unobfuscated) pointer values;
// 			equivalent to printk specifier %px.
// 		**BTF_F_ZERO**
// 			show zero-valued struct/union members; they
// 			are not displayed by default
//
// 	Return
// 		The number of bytes that were written (or would have been
// 		written if output had to be truncated due to string size),
// 		or a negative error in cases of failure.
//
// long bpf_seq_printf_btf(struct seq_file *m, struct btf_ptr *ptr, u32 ptr_size, u64 flags)
// 	Description
// 		Use BTF to write to seq_write a string representation of
// 		*ptr*->ptr, using *ptr*->type_id as per bpf_snprintf_btf().
// 		*flags* are identical to those used for bpf_snprintf_btf.
// 	Return
// 		0 on success or a negative error in case of failure.
//
// u64 bpf_skb_cgroup_classid(struct sk_buff *skb)
// 	Description
// 		See **bpf_get_cgroup_classid**\ () for the main description.
// 		This helper differs from **bpf_get_cgroup_classid**\ () in that
// 		the cgroup v1 net_cls class is retrieved only from the *skb*'s
// 		associated socket instead of the current process.
// 	Return
// 		The id is returned or 0 in case the id could not be retrieved.
//
// long bpf_redirect_neigh(u32 ifindex, struct bpf_redir_neigh *params, int plen, u64 flags)
// 	Description
// 		Redirect the packet to another net device of index *ifindex*
// 		and fill in L2 addresses from neighboring subsystem. This helper
// 		is somewhat similar to **bpf_redirect**\ (), except that it
// 		populates L2 addresses as well, meaning, internally, the helper
// 		relies on the neighbor lookup for the L2 address of the nexthop.
//
// 		The helper will perform a FIB lookup based on the skb's
// 		networking header to get the address of the next hop, unless
// 		this is supplied by the caller in the *params* argument. The
// 		*plen* argument indicates the len of *params* and should be set
// 		to 0 if *params* is NULL.
//
// 		The *flags* argument is reserved and must be 0. The helper is
// 		currently only supported for tc BPF program types, and enabled
// 		for IPv4 and IPv6 protocols.
// 	Return
// 		The helper returns **TC_ACT_REDIRECT** on success or
// 		**TC_ACT_SHOT** on error.
//
// void *bpf_per_cpu_ptr(const void *percpu_ptr, u32 cpu)
//     Description
//             Take a pointer to a percpu ksym, *percpu_ptr*, and return a
//             pointer to the percpu kernel variable on *cpu*. A ksym is an
//             extern variable decorated with '__ksym'. For ksym, there is a
//             global var (either static or global) defined of the same name
//             in the kernel. The ksym is percpu if the global var is percpu.
//             The returned pointer points to the global percpu var on *cpu*.
//
//             bpf_per_cpu_ptr() has the same semantic as per_cpu_ptr() in the
//             kernel, except that bpf_per_cpu_ptr() may return NULL. This
//             happens if *cpu* is larger than nr_cpu_ids. The caller of
//             bpf_per_cpu_ptr() must check the returned value.
//     Return
//             A pointer pointing to the kernel percpu variable on *cpu*, or
//             NULL, if *cpu* is invalid.
//
// void *bpf_this_cpu_ptr(const void *percpu_ptr)
// 	Description
// 		Take a pointer to a percpu ksym, *percpu_ptr*, and return a
// 		pointer to the percpu kernel variable on this cpu. See the
// 		description of 'ksym' in **bpf_per_cpu_ptr**\ ().
//
// 		bpf_this_cpu_ptr() has the same semantic as this_cpu_ptr() in
// 		the kernel. Different from **bpf_per_cpu_ptr**\ (), it would
// 		never return NULL.
// 	Return
// 		A pointer pointing to the kernel percpu variable on this cpu.
//
// long bpf_redirect_peer(u32 ifindex, u64 flags)
// 	Description
// 		Redirect the packet to another net device of index *ifindex*.
// 		This helper is somewhat similar to **bpf_redirect**\ (), except
// 		that the redirection happens to the *ifindex*' peer device. If
// 		*flags* is 0, the netns switch takes place from ingress to
// 		ingress without going through the CPU's backlog queue. If the
// 		**BPF_F_EGRESS** flag is provided then redirection happens in
// 		the egress direction of the peer device.
//
// 		*skb*\ **->mark** and *skb*\ **->tstamp** are not cleared during
// 		the netns switch.
//
// 		If the *flags* argument is 0, the helper is currently only
// 		supported for tc BPF program types at the ingress hook and for
// 		veth and netkit target device types. The peer device must reside
// 		in a different network namespace.
// 	Return
// 		The helper returns **TC_ACT_REDIRECT** on success or
// 		**TC_ACT_SHOT** on error.
//
// void *bpf_task_storage_get(struct bpf_map *map, struct task_struct *task, void *value, u64 flags)
// 	Description
// 		Get a bpf_local_storage from the *task*.
//
// 		Logically, it could be thought of as getting the value from
// 		a *map* with *task* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *task*) except this
// 		helper enforces the key must be a task_struct and the map must also
// 		be a **BPF_MAP_TYPE_TASK_STORAGE**.
//
// 		Underneath, the value is stored locally at *task* instead of
// 		the *map*.  The *map* is used as the bpf-local-storage
// 		"type". The bpf-local-storage "type" (i.e. the *map*) is
// 		searched against all bpf_local_storage residing at *task*.
//
// 		An optional *flags* (**BPF_LOCAL_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf_local_storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_LOCAL_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf_local_storage.  If *value* is
// 		**NULL**, the new bpf_local_storage will be zero initialized.
// 	Return
// 		A bpf_local_storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf_local_storage.
//
// long bpf_task_storage_delete(struct bpf_map *map, struct task_struct *task)
// 	Description
// 		Delete a bpf_local_storage from a *task*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf_local_storage cannot be found.
//
// struct task_struct *bpf_get_current_task_btf(void)
// 	Description
// 		Return a BTF pointer to the "current" task.
// 		This pointer can also be used in helpers that accept an
// 		*ARG_PTR_TO_BTF_ID* of type *task_struct*.
// 	Return
// 		Pointer to the current task.
//
// long bpf_bprm_opts_set(struct linux_binprm *bprm, u64 flags)
// 	Description
// 		Set or clear certain options on *bprm*:
//
// 		**BPF_F_BPRM_SECUREEXEC** Set the secureexec bit
// 		which sets the **AT_SECURE** auxv for glibc. The bit
// 		is cleared if the flag is not specified.
// 	Return
// 		**-EINVAL** if invalid *flags* are passed, zero otherwise.
//
// u64 bpf_ktime_get_coarse_ns(void)
// 	Description
// 		Return a coarse-grained version of the time elapsed since
// 		system boot, in nanoseconds. Does not include time the system
// 		was suspended.
//
// 		See: **clock_gettime**\ (**CLOCK_MONOTONIC_COARSE**)
// 	Return
// 		Current *ktime*.
//
// long bpf_ima_inode_hash(struct inode *inode, void *dst, u32 size)
// 	Description
// 		Returns the stored IMA hash of the *inode* (if it's available).
// 		If the hash is larger than *size*, then only *size*
// 		bytes will be copied to *dst*
// 	Return
// 		The **hash_algo** is returned on success,
// 		**-EOPNOTSUPP** if IMA is disabled or **-EINVAL** if
// 		invalid arguments are passed.
//
// struct socket *bpf_sock_from_file(struct file *file)
// 	Description
// 		If the given file represents a socket, returns the associated
// 		socket.
// 	Return
// 		A pointer to a struct socket on success or NULL if the file is
// 		not a socket.
//
// long bpf_check_mtu(void *ctx, u32 ifindex, u32 *mtu_len, s32 len_diff, u64 flags)
// 	Description
// 		Check packet size against exceeding MTU of net device (based
// 		on *ifindex*).  This helper will likely be used in combination
// 		with helpers that adjust/change the packet size.
//
// 		The argument *len_diff* can be used for querying with a planned
// 		size change. This allows to check MTU prior to changing packet
// 		ctx. Providing a *len_diff* adjustment that is larger than the
// 		actual packet size (resulting in negative packet size) will in
// 		principle not exceed the MTU, which is why it is not considered
// 		a failure.  Other BPF helpers are needed for performing the
// 		planned size change; therefore the responsibility for catching
// 		a negative packet size belongs in those helpers.
//
// 		Specifying *ifindex* zero means the MTU check is performed
// 		against the current net device.  This is practical if this isn't
// 		used prior to redirect.
//
// 		On input *mtu_len* must be a valid pointer, else verifier will
// 		reject BPF program.  If the value *mtu_len* is initialized to
// 		zero then the ctx packet size is use.  When value *mtu_len* is
// 		provided as input this specify the L3 length that the MTU check
// 		is done against. Remember XDP and TC length operate at L2, but
// 		this value is L3 as this correlate to MTU and IP-header tot_len
// 		values which are L3 (similar behavior as bpf_fib_lookup).
//
// 		The Linux kernel route table can configure MTUs on a more
// 		specific per route level, which is not provided by this helper.
// 		For route level MTU checks use the **bpf_fib_lookup**\ ()
// 		helper.
//
// 		*ctx* is either **struct xdp_md** for XDP programs or
// 		**struct sk_buff** for tc cls_act programs.
//
// 		The *flags* argument can be a combination of one or more of the
// 		following values:
//
// 		**BPF_MTU_CHK_SEGS**
// 			This flag will only works for *ctx* **struct sk_buff**.
// 			If packet context contains extra packet segment buffers
// 			(often knows as GSO skb), then MTU check is harder to
// 			check at this point, because in transmit path it is
// 			possible for the skb packet to get re-segmented
// 			(depending on net device features).  This could still be
// 			a MTU violation, so this flag enables performing MTU
// 			check against segments, with a different violation
// 			return code to tell it apart. Check cannot use len_diff.
//
// 		On return *mtu_len* pointer contains the MTU value of the net
// 		device.  Remember the net device configured MTU is the L3 size,
// 		which is returned here and XDP and TC length operate at L2.
// 		Helper take this into account for you, but remember when using
// 		MTU value in your BPF-code.
//
// 	Return
// 		* 0 on success, and populate MTU value in *mtu_len* pointer.
//
// 		* < 0 if any input argument is invalid (*mtu_len* not updated)
//
// 		MTU violations return positive values, but also populate MTU
// 		value in *mtu_len* pointer, as this can be needed for
// 		implementing PMTU handing:
//
// 		* **BPF_MTU_CHK_RET_FRAG_NEEDED**
// 		* **BPF_MTU_CHK_RET_SEGS_TOOBIG**
//
// long bpf_for_each_map_elem(struct bpf_map *map, void *callback_fn, void *callback_ctx, u64 flags)
// 	Description
// 		For each element in **map**, call **callback_fn** function with
// 		**map**, **callback_ctx** and other map-specific parameters.
// 		The **callback_fn** should be a static function and
// 		the **callback_ctx** should be a pointer to the stack.
// 		The **flags** is used to control certain aspects of the helper.
// 		Currently, the **flags** must be 0.
//
// 		The following are a list of supported map types and their
// 		respective expected callback signatures:
//
// 		BPF_MAP_TYPE_HASH, BPF_MAP_TYPE_PERCPU_HASH,
// 		BPF_MAP_TYPE_LRU_HASH, BPF_MAP_TYPE_LRU_PERCPU_HASH,
// 		BPF_MAP_TYPE_ARRAY, BPF_MAP_TYPE_PERCPU_ARRAY
//
// 		long (\*callback_fn)(struct bpf_map \*map, const void \*key, void \*value, void \*ctx);
//
// 		For per_cpu maps, the map_value is the value on the cpu where the
// 		bpf_prog is running.
//
// 		If **callback_fn** return 0, the helper will continue to the next
// 		element. If return value is 1, the helper will skip the rest of
// 		elements and return. Other return values are not used now.
//
// 	Return
// 		The number of traversed map elements for success, **-EINVAL** for
// 		invalid **flags**.
//
// long bpf_snprintf(char *str, u32 str_size, const char *fmt, u64 *data, u32 data_len)
// 	Description
// 		Outputs a string into the **str** buffer of size **str_size**
// 		based on a format string stored in a read-only map pointed by
// 		**fmt**.
//
// 		Each format specifier in **fmt** corresponds to one u64 element
// 		in the **data** array. For strings and pointers where pointees
// 		are accessed, only the pointer values are stored in the *data*
// 		array. The *data_len* is the size of *data* in bytes - must be
// 		a multiple of 8.
//
// 		Formats **%s** and **%p{i,I}{4,6}** require to read kernel
// 		memory. Reading kernel memory may fail due to either invalid
// 		address or valid address but requiring a major memory fault. If
// 		reading kernel memory fails, the string for **%s** will be an
// 		empty string, and the ip address for **%p{i,I}{4,6}** will be 0.
// 		Not returning error to bpf program is consistent with what
// 		**bpf_trace_printk**\ () does for now.
//
// 	Return
// 		The strictly positive length of the formatted string, including
// 		the trailing zero character. If the return value is greater than
// 		**str_size**, **str** contains a truncated string, guaranteed to
// 		be zero-terminated except when **str_size** is 0.
//
// 		Or **-EBUSY** if the per-CPU memory copy buffer is busy.
//
// long bpf_sys_bpf(u32 cmd, void *attr, u32 attr_size)
// 	Description
// 		Execute bpf syscall with given arguments.
// 	Return
// 		A syscall result.
//
// long bpf_btf_find_by_name_kind(char *name, int name_sz, u32 kind, int flags)
// 	Description
// 		Find BTF type with given name and kind in vmlinux BTF or in module's BTFs.
// 	Return
// 		Returns btf_id and btf_obj_fd in lower and upper 32 bits.
//
// long bpf_sys_close(u32 fd)
// 	Description
// 		Execute close syscall for given FD.
// 	Return
// 		A syscall result.
//
// long bpf_timer_init(struct bpf_timer *timer, struct bpf_map *map, u64 flags)
// 	Description
// 		Initialize the timer.
// 		First 4 bits of *flags* specify clockid.
// 		Only CLOCK_MONOTONIC, CLOCK_REALTIME, CLOCK_BOOTTIME are allowed.
// 		All other bits of *flags* are reserved.
// 		The verifier will reject the program if *timer* is not from
// 		the same *map*.
// 	Return
// 		0 on success.
// 		**-EBUSY** if *timer* is already initialized.
// 		**-EINVAL** if invalid *flags* are passed.
// 		**-EPERM** if *timer* is in a map that doesn't have any user references.
// 		The user space should either hold a file descriptor to a map with timers
// 		or pin such map in bpffs. When map is unpinned or file descriptor is
// 		closed all timers in the map will be cancelled and freed.
//
// long bpf_timer_set_callback(struct bpf_timer *timer, void *callback_fn)
// 	Description
// 		Configure the timer to call *callback_fn* static function.
// 	Return
// 		0 on success.
// 		**-EINVAL** if *timer* was not initialized with bpf_timer_init() earlier.
// 		**-EPERM** if *timer* is in a map that doesn't have any user references.
// 		The user space should either hold a file descriptor to a map with timers
// 		or pin such map in bpffs. When map is unpinned or file descriptor is
// 		closed all timers in the map will be cancelled and freed.
//
// long bpf_timer_start(struct bpf_timer *timer, u64 nsecs, u64 flags)
// 	Description
// 		Set timer expiration N nanoseconds from the current time. The
// 		configured callback will be invoked in soft irq context on some cpu
// 		and will not repeat unless another bpf_timer_start() is made.
// 		In such case the next invocation can migrate to a different cpu.
// 		Since struct bpf_timer is a field inside map element the map
// 		owns the timer. The bpf_timer_set_callback() will increment refcnt
// 		of BPF program to make sure that callback_fn code stays valid.
// 		When user space reference to a map reaches zero all timers
// 		in a map are cancelled and corresponding program's refcnts are
// 		decremented. This is done to make sure that Ctrl-C of a user
// 		process doesn't leave any timers running. If map is pinned in
// 		bpffs the callback_fn can re-arm itself indefinitely.
// 		bpf_map_update/delete_elem() helpers and user space sys_bpf commands
// 		cancel and free the timer in the given map element.
// 		The map can contain timers that invoke callback_fn-s from different
// 		programs. The same callback_fn can serve different timers from
// 		different maps if key/value layout matches across maps.
// 		Every bpf_timer_set_callback() can have different callback_fn.
//
// 		*flags* can be one of:
//
// 		**BPF_F_TIMER_ABS**
// 			Start the timer in absolute expire value instead of the
// 			default relative one.
// 		**BPF_F_TIMER_CPU_PIN**
// 			Timer will be pinned to the CPU of the caller.
//
// 	Return
// 		0 on success.
// 		**-EINVAL** if *timer* was not initialized with bpf_timer_init() earlier
// 		or invalid *flags* are passed.
//
// long bpf_timer_cancel(struct bpf_timer *timer)
// 	Description
// 		Cancel the timer and wait for callback_fn to finish if it was running.
// 	Return
// 		0 if the timer was not active.
// 		1 if the timer was active.
// 		**-EINVAL** if *timer* was not initialized with bpf_timer_init() earlier.
// 		**-EDEADLK** if callback_fn tried to call bpf_timer_cancel() on its
// 		own timer which would have led to a deadlock otherwise.
//
// u64 bpf_get_func_ip(void *ctx)
// 	Description
// 		Get address of the traced function (for tracing and kprobe programs).
//
// 		When called for kprobe program attached as uprobe it returns
// 		probe address for both entry and return uprobe.
//
// 	Return
// 		Address of the traced function for kprobe.
// 		0 for kprobes placed within the function (not at the entry).
// 		Address of the probe for uprobe and return uprobe.
//
// u64 bpf_get_attach_cookie(void *ctx)
// 	Description
// 		Get bpf_cookie value provided (optionally) during the program
// 		attachment. It might be different for each individual
// 		attachment, even if BPF program itself is the same.
// 		Expects BPF program context *ctx* as a first argument.
//
// 		Supported for the following program types:
// 			- kprobe/uprobe;
// 			- tracepoint;
// 			- perf_event.
// 	Return
// 		Value specified by user at BPF link creation/attachment time
// 		or 0, if it was not specified.
//
// long bpf_task_pt_regs(struct task_struct *task)
// 	Description
// 		Get the struct pt_regs associated with **task**.
// 	Return
// 		A pointer to struct pt_regs.
//
// long bpf_get_branch_snapshot(void *entries, u32 size, u64 flags)
// 	Description
// 		Get branch trace from hardware engines like Intel LBR. The
// 		hardware engine is stopped shortly after the helper is
// 		called. Therefore, the user need to filter branch entries
// 		based on the actual use case. To capture branch trace
// 		before the trigger point of the BPF program, the helper
// 		should be called at the beginning of the BPF program.
//
// 		The data is stored as struct perf_branch_entry into output
// 		buffer *entries*. *size* is the size of *entries* in bytes.
// 		*flags* is reserved for now and must be zero.
//
// 	Return
// 		On success, number of bytes written to *buf*. On error, a
// 		negative value.
//
// 		**-EINVAL** if *flags* is not zero.
//
// 		**-ENOENT** if architecture does not support branch records.
//
// long bpf_trace_vprintk(const char *fmt, u32 fmt_size, const void *data, u32 data_len)
// 	Description
// 		Behaves like **bpf_trace_printk**\ () helper, but takes an array of u64
// 		to format and can handle more format args as a result.
//
// 		Arguments are to be used as in **bpf_seq_printf**\ () helper.
// 	Return
// 		The number of bytes written to the buffer, or a negative error
// 		in case of failure.
//
// struct unix_sock *bpf_skc_to_unix_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *unix_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// long bpf_kallsyms_lookup_name(const char *name, int name_sz, int flags, u64 *res)
// 	Description
// 		Get the address of a kernel symbol, returned in *res*. *res* is
// 		set to 0 if the symbol is not found.
// 	Return
// 		On success, zero. On error, a negative value.
//
// 		**-EINVAL** if *flags* is not zero.
//
// 		**-EINVAL** if string *name* is not the same size as *name_sz*.
//
// 		**-ENOENT** if symbol is not found.
//
// 		**-EPERM** if caller does not have permission to obtain kernel address.
//
// long bpf_find_vma(struct task_struct *task, u64 addr, void *callback_fn, void *callback_ctx, u64 flags)
// 	Description
// 		Find vma of *task* that contains *addr*, call *callback_fn*
// 		function with *task*, *vma*, and *callback_ctx*.
// 		The *callback_fn* should be a static function and
// 		the *callback_ctx* should be a pointer to the stack.
// 		The *flags* is used to control certain aspects of the helper.
// 		Currently, the *flags* must be 0.
//
// 		The expected callback signature is
//
// 		long (\*callback_fn)(struct task_struct \*task, struct vm_area_struct \*vma, void \*callback_ctx);
//
// 	Return
// 		0 on success.
// 		**-ENOENT** if *task->mm* is NULL, or no vma contains *addr*.
// 		**-EBUSY** if failed to try lock mmap_lock.
// 		**-EINVAL** for invalid **flags**.
//
// long bpf_loop(u32 nr_loops, void *callback_fn, void *callback_ctx, u64 flags)
// 	Description
// 		For **nr_loops**, call **callback_fn** function
// 		with **callback_ctx** as the context parameter.
// 		The **callback_fn** should be a static function and
// 		the **callback_ctx** should be a pointer to the stack.
// 		The **flags** is used to control certain aspects of the helper.
// 		Currently, the **flags** must be 0. Currently, nr_loops is
// 		limited to 1 << 23 (~8 million) loops.
//
// 		long (\*callback_fn)(u64 index, void \*ctx);
//
// 		where **index** is the current index in the loop. The index
// 		is zero-indexed.
//
// 		If **callback_fn** returns 0, the helper will continue to the next
// 		loop. If return value is 1, the helper will skip the rest of
// 		the loops and return. Other return values are not used now,
// 		and will be rejected by the verifier.
//
// 	Return
// 		The number of loops performed, **-EINVAL** for invalid **flags**,
// 		**-E2BIG** if **nr_loops** exceeds the maximum number of loops.
//
// long bpf_strncmp(const char *s1, u32 s1_sz, const char *s2)
// 	Description
// 		Do strncmp() between **s1** and **s2**. **s1** doesn't need
// 		to be null-terminated and **s1_sz** is the maximum storage
// 		size of **s1**. **s2** must be a read-only string.
// 	Return
// 		An integer less than, equal to, or greater than zero
// 		if the first **s1_sz** bytes of **s1** is found to be
// 		less than, to match, or be greater than **s2**.
//
// long bpf_get_func_arg(void *ctx, u32 n, u64 *value)
// 	Description
// 		Get **n**-th argument register (zero based) of the traced function (for tracing programs)
// 		returned in **value**.
//
// 	Return
// 		0 on success.
// 		**-EINVAL** if n >= argument register count of traced function.
//
// long bpf_get_func_ret(void *ctx, u64 *value)
// 	Description
// 		Get return value of the traced function (for tracing programs)
// 		in **value**.
//
// 	Return
// 		0 on success.
// 		**-EOPNOTSUPP** for tracing programs other than BPF_TRACE_FEXIT or BPF_MODIFY_RETURN.
//
// long bpf_get_func_arg_cnt(void *ctx)
// 	Description
// 		Get number of registers of the traced function (for tracing programs) where
// 		function arguments are stored in these registers.
//
// 	Return
// 		The number of argument registers of the traced function.
//
// int bpf_get_retval(void)
// 	Description
// 		Get the BPF program's return value that will be returned to the upper layers.
//
// 		This helper is currently supported by cgroup programs and only by the hooks
// 		where BPF program's return value is returned to the userspace via errno.
// 	Return
// 		The BPF program's return value.
//
// int bpf_set_retval(int retval)
// 	Description
// 		Set the BPF program's return value that will be returned to the upper layers.
//
// 		This helper is currently supported by cgroup programs and only by the hooks
// 		where BPF program's return value is returned to the userspace via errno.
//
// 		Note that there is the following corner case where the program exports an error
// 		via bpf_set_retval but signals success via 'return 1':
//
// 			bpf_set_retval(-EPERM);
// 			return 1;
//
// 		In this case, the BPF program's return value will use helper's -EPERM. This
// 		still holds true for cgroup/bind{4,6} which supports extra 'return 3' success case.
//
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// u64 bpf_xdp_get_buff_len(struct xdp_buff *xdp_md)
// 	Description
// 		Get the total size of a given xdp buff (linear and paged area)
// 	Return
// 		The total size of a given xdp buffer.
//
// long bpf_xdp_load_bytes(struct xdp_buff *xdp_md, u32 offset, void *buf, u32 len)
// 	Description
// 		This helper is provided as an easy way to load data from a
// 		xdp buffer. It can be used to load *len* bytes from *offset* from
// 		the frame associated to *xdp_md*, into the buffer pointed by
// 		*buf*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_xdp_store_bytes(struct xdp_buff *xdp_md, u32 offset, void *buf, u32 len)
// 	Description
// 		Store *len* bytes from buffer *buf* into the frame
// 		associated to *xdp_md*, at *offset*.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// long bpf_copy_from_user_task(void *dst, u32 size, const void *user_ptr, struct task_struct *tsk, u64 flags)
// 	Description
// 		Read *size* bytes from user space address *user_ptr* in *tsk*'s
// 		address space, and stores the data in *dst*. *flags* is not
// 		used yet and is provided for future extensibility. This helper
// 		can only be used by sleepable programs.
// 	Return
// 		0 on success, or a negative error in case of failure. On error
// 		*dst* buffer is zeroed out.
//
// long bpf_skb_set_tstamp(struct sk_buff *skb, u64 tstamp, u32 tstamp_type)
// 	Description
// 		Change the __sk_buff->tstamp_type to *tstamp_type*
// 		and set *tstamp* to the __sk_buff->tstamp together.
//
// 		If there is no need to change the __sk_buff->tstamp_type,
// 		the tstamp value can be directly written to __sk_buff->tstamp
// 		instead.
//
// 		BPF_SKB_TSTAMP_DELIVERY_MONO is the only tstamp that
// 		will be kept during bpf_redirect_*().  A non zero
// 		*tstamp* must be used with the BPF_SKB_TSTAMP_DELIVERY_MONO
// 		*tstamp_type*.
//
// 		A BPF_SKB_TSTAMP_UNSPEC *tstamp_type* can only be used
// 		with a zero *tstamp*.
//
// 		Only IPv4 and IPv6 skb->protocol are supported.
//
// 		This function is most useful when it needs to set a
// 		mono delivery time to __sk_buff->tstamp and then
// 		bpf_redirect_*() to the egress of an iface.  For example,
// 		changing the (rcv) timestamp in __sk_buff->tstamp at
// 		ingress to a mono delivery time and then bpf_redirect_*()
// 		to sch_fq@phy-dev.
// 	Return
// 		0 on success.
// 		**-EINVAL** for invalid input
// 		**-EOPNOTSUPP** for unsupported protocol
//
// long bpf_ima_file_hash(struct file *file, void *dst, u32 size)
// 	Description
// 		Returns a calculated IMA hash of the *file*.
// 		If the hash is larger than *size*, then only *size*
// 		bytes will be copied to *dst*
// 	Return
// 		The **hash_algo** is returned on success,
// 		**-EOPNOTSUPP** if the hash calculation failed or **-EINVAL** if
// 		invalid arguments are passed.
//
// void *bpf_kptr_xchg(void *dst, void *ptr)
// 	Description
// 		Exchange kptr at pointer *dst* with *ptr*, and return the old value.
// 		*dst* can be map value or local kptr. *ptr* can be NULL, otherwise
// 		it must be a referenced pointer which will be released when this helper
// 		is called.
// 	Return
// 		The old value of kptr (which can be NULL). The returned pointer
// 		if not NULL, is a reference which must be released using its
// 		corresponding release function, or moved into a BPF map before
// 		program exit.
//
// void *bpf_map_lookup_percpu_elem(struct bpf_map *map, const void *key, u32 cpu)
// 	Description
// 		Perform a lookup in *percpu map* for an entry associated to
// 		*key* on *cpu*.
// 	Return
// 		Map value associated to *key* on *cpu*, or **NULL** if no entry
// 		was found or *cpu* is invalid.
//
// struct mptcp_sock *bpf_skc_to_mptcp_sock(void *sk)
// 	Description
// 		Dynamically cast a *sk* pointer to a *mptcp_sock* pointer.
// 	Return
// 		*sk* if casting is valid, or **NULL** otherwise.
//
// long bpf_dynptr_from_mem(void *data, u64 size, u64 flags, struct bpf_dynptr *ptr)
// 	Description
// 		Get a dynptr to local memory *data*.
//
// 		*data* must be a ptr to a map value.
// 		The maximum *size* supported is DYNPTR_MAX_SIZE.
// 		*flags* is currently unused.
// 	Return
// 		0 on success, -E2BIG if the size exceeds DYNPTR_MAX_SIZE,
// 		-EINVAL if flags is not 0.
//
// long bpf_ringbuf_reserve_dynptr(void *ringbuf, u32 size, u64 flags, struct bpf_dynptr *ptr)
// 	Description
// 		Reserve *size* bytes of payload in a ring buffer *ringbuf*
// 		through the dynptr interface. *flags* must be 0.
//
// 		Please note that a corresponding bpf_ringbuf_submit_dynptr or
// 		bpf_ringbuf_discard_dynptr must be called on *ptr*, even if the
// 		reservation fails. This is enforced by the verifier.
// 	Return
// 		0 on success, or a negative error in case of failure.
//
// void bpf_ringbuf_submit_dynptr(struct bpf_dynptr *ptr, u64 flags)
// 	Description
// 		Submit reserved ring buffer sample, pointed to by *data*,
// 		through the dynptr interface. This is a no-op if the dynptr is
// 		invalid/null.
//
// 		For more information on *flags*, please see
// 		'bpf_ringbuf_submit'.
// 	Return
// 		Nothing. Always succeeds.
//
// void bpf_ringbuf_discard_dynptr(struct bpf_dynptr *ptr, u64 flags)
// 	Description
// 		Discard reserved ring buffer sample through the dynptr
// 		interface. This is a no-op if the dynptr is invalid/null.
//
// 		For more information on *flags*, please see
// 		'bpf_ringbuf_discard'.
// 	Return
// 		Nothing. Always succeeds.
//
// long bpf_dynptr_read(void *dst, u64 len, const struct bpf_dynptr *src, u64 offset, u64 flags)
// 	Description
// 		Read *len* bytes from *src* into *dst*, starting from *offset*
// 		into *src*.
// 		*flags* is currently unused.
// 	Return
// 		0 on success, -E2BIG if *offset* + *len* exceeds the length
// 		of *src*'s data, -EINVAL if *src* is an invalid dynptr or if
// 		*flags* is not 0.
//
// long bpf_dynptr_write(const struct bpf_dynptr *dst, u64 offset, void *src, u64 len, u64 flags)
// 	Description
// 		Write *len* bytes from *src* into *dst*, starting from *offset*
// 		into *dst*.
//
// 		*flags* must be 0 except for skb-type dynptrs.
//
// 		For skb-type dynptrs:
// 		    *  All data slices of the dynptr are automatically
// 		       invalidated after **bpf_dynptr_write**\ (). This is
// 		       because writing may pull the skb and change the
// 		       underlying packet buffer.
//
// 		    *  For *flags*, please see the flags accepted by
// 		       **bpf_skb_store_bytes**\ ().
// 	Return
// 		0 on success, -E2BIG if *offset* + *len* exceeds the length
// 		of *dst*'s data, -EINVAL if *dst* is an invalid dynptr or if *dst*
// 		is a read-only dynptr or if *flags* is not correct. For skb-type dynptrs,
// 		other errors correspond to errors returned by **bpf_skb_store_bytes**\ ().
//
// void *bpf_dynptr_data(const struct bpf_dynptr *ptr, u64 offset, u64 len)
// 	Description
// 		Get a pointer to the underlying dynptr data.
//
// 		*len* must be a statically known value. The returned data slice
// 		is invalidated whenever the dynptr is invalidated.
//
// 		skb and xdp type dynptrs may not use bpf_dynptr_data. They should
// 		instead use bpf_dynptr_slice and bpf_dynptr_slice_rdwr.
// 	Return
// 		Pointer to the underlying dynptr data, NULL if the dynptr is
// 		read-only, if the dynptr is invalid, or if the offset and length
// 		is out of bounds.
//
// s64 bpf_tcp_raw_gen_syncookie_ipv4(struct iphdr *iph, struct tcphdr *th, u32 th_len)
// 	Description
// 		Try to issue a SYN cookie for the packet with corresponding
// 		IPv4/TCP headers, *iph* and *th*, without depending on a
// 		listening socket.
//
// 		*iph* points to the IPv4 header.
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		On success, lower 32 bits hold the generated SYN cookie in
// 		followed by 16 bits which hold the MSS value for that cookie,
// 		and the top 16 bits are unused.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EINVAL** if *th_len* is invalid.
//
// s64 bpf_tcp_raw_gen_syncookie_ipv6(struct ipv6hdr *iph, struct tcphdr *th, u32 th_len)
// 	Description
// 		Try to issue a SYN cookie for the packet with corresponding
// 		IPv6/TCP headers, *iph* and *th*, without depending on a
// 		listening socket.
//
// 		*iph* points to the IPv6 header.
//
// 		*th* points to the start of the TCP header, while *th_len*
// 		contains the length of the TCP header (at least
// 		**sizeof**\ (**struct tcphdr**)).
// 	Return
// 		On success, lower 32 bits hold the generated SYN cookie in
// 		followed by 16 bits which hold the MSS value for that cookie,
// 		and the top 16 bits are unused.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EINVAL** if *th_len* is invalid.
//
// 		**-EPROTONOSUPPORT** if CONFIG_IPV6 is not builtin.
//
// long bpf_tcp_raw_check_syncookie_ipv4(struct iphdr *iph, struct tcphdr *th)
// 	Description
// 		Check whether *iph* and *th* contain a valid SYN cookie ACK
// 		without depending on a listening socket.
//
// 		*iph* points to the IPv4 header.
//
// 		*th* points to the TCP header.
// 	Return
// 		0 if *iph* and *th* are a valid SYN cookie ACK.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EACCES** if the SYN cookie is not valid.
//
// long bpf_tcp_raw_check_syncookie_ipv6(struct ipv6hdr *iph, struct tcphdr *th)
// 	Description
// 		Check whether *iph* and *th* contain a valid SYN cookie ACK
// 		without depending on a listening socket.
//
// 		*iph* points to the IPv6 header.
//
// 		*th* points to the TCP header.
// 	Return
// 		0 if *iph* and *th* are a valid SYN cookie ACK.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EACCES** if the SYN cookie is not valid.
//
// 		**-EPROTONOSUPPORT** if CONFIG_IPV6 is not builtin.
//
// u64 bpf_ktime_get_tai_ns(void)
// 	Description
// 		A nonsettable system-wide clock derived from wall-clock time but
// 		ignoring leap seconds.  This clock does not experience
// 		discontinuities and backwards jumps caused by NTP inserting leap
// 		seconds as CLOCK_REALTIME does.
//
// 		See: **clock_gettime**\ (**CLOCK_TAI**)
// 	Return
// 		Current *ktime*.
//
// long bpf_user_ringbuf_drain(struct bpf_map *map, void *callback_fn, void *ctx, u64 flags)
// 	Description
// 		Drain samples from the specified user ring buffer, and invoke
// 		the provided callback for each such sample:
//
// 		long (\*callback_fn)(const struct bpf_dynptr \*dynptr, void \*ctx);
//
// 		If **callback_fn** returns 0, the helper will continue to try
// 		and drain the next sample, up to a maximum of
// 		BPF_MAX_USER_RINGBUF_SAMPLES samples. If the return value is 1,
// 		the helper will skip the rest of the samples and return. Other
// 		return values are not used now, and will be rejected by the
// 		verifier.
// 	Return
// 		The number of drained samples if no error was encountered while
// 		draining samples, or 0 if no samples were present in the ring
// 		buffer. If a user-space producer was epoll-waiting on this map,
// 		and at least one sample was drained, they will receive an event
// 		notification notifying them of available space in the ring
// 		buffer. If the BPF_RB_NO_WAKEUP flag is passed to this
// 		function, no wakeup notification will be sent. If the
// 		BPF_RB_FORCE_WAKEUP flag is passed, a wakeup notification will
// 		be sent even if no sample was drained.
//
// 		On failure, the returned value is one of the following:
//
// 		**-EBUSY** if the ring buffer is contended, and another calling
// 		context was concurrently draining the ring buffer.
//
// 		**-EINVAL** if user-space is not properly tracking the ring
// 		buffer due to the producer position not being aligned to 8
// 		bytes, a sample not being aligned to 8 bytes, or the producer
// 		position not matching the advertised length of a sample.
//
// 		**-E2BIG** if user-space has tried to publish a sample which is
// 		larger than the size of the ring buffer, or which cannot fit
// 		within a struct bpf_dynptr.
//
// void *bpf_cgrp_storage_get(struct bpf_map *map, struct cgroup *cgroup, void *value, u64 flags)
// 	Description
// 		Get a bpf_local_storage from the *cgroup*.
//
// 		Logically, it could be thought of as getting the value from
// 		a *map* with *cgroup* as the **key**.  From this
// 		perspective,  the usage is not much different from
// 		**bpf_map_lookup_elem**\ (*map*, **&**\ *cgroup*) except this
// 		helper enforces the key must be a cgroup struct and the map must also
// 		be a **BPF_MAP_TYPE_CGRP_STORAGE**.
//
// 		In reality, the local-storage value is embedded directly inside of the
// 		*cgroup* object itself, rather than being located in the
// 		**BPF_MAP_TYPE_CGRP_STORAGE** map. When the local-storage value is
// 		queried for some *map* on a *cgroup* object, the kernel will perform an
// 		O(n) iteration over all of the live local-storage values for that
// 		*cgroup* object until the local-storage value for the *map* is found.
//
// 		An optional *flags* (**BPF_LOCAL_STORAGE_GET_F_CREATE**) can be
// 		used such that a new bpf_local_storage will be
// 		created if one does not exist.  *value* can be used
// 		together with **BPF_LOCAL_STORAGE_GET_F_CREATE** to specify
// 		the initial value of a bpf_local_storage.  If *value* is
// 		**NULL**, the new bpf_local_storage will be zero initialized.
// 	Return
// 		A bpf_local_storage pointer is returned on success.
//
// 		**NULL** if not found or there was an error in adding
// 		a new bpf_local_storage.
//
// long bpf_cgrp_storage_delete(struct bpf_map *map, struct cgroup *cgroup)
// 	Description
// 		Delete a bpf_local_storage from a *cgroup*.
// 	Return
// 		0 on success.
//
// 		**-ENOENT** if the bpf_local_storage cannot be found.
// This helper list is effectively frozen. If you are trying to		 * add a new helper, you should add a kfunc instead which has		 * less stability guarantees. See Documentation/bpf/kfuncs.rst
// Implementation specific max size
// Attributes stored in the BTF_INT_ENCODING
// If the struct/union type info kind_flag is set, the
// following two macros are used to access bitfield_size
// and bit_offset from btf_member.offset.
// Generate SD flag bits
// task_css_check - obtain css for (task, subsys) w/ extra access conds
// @task: the target task
// @subsys_id: the target subsystem ID
// @__c: extra condition expression to be passed to rcu_dereference_check()
//
// Return the cgroup_subsys_state for the (@task, @subsys_id) pair.  The
// synchronization rules are the same as task_css_set_check().
// Max number of base types.
// Max number of all types.
// The longest tracepoint has 12 args.
// See include/trace/bpf_probe.h
//
// Also reuse this macro for maximum number of arguments a BPF function
// or a kfunc can have. Args 1-5 are passed in registers, args 6-12 via
// stack arg slots. The JIT may map some stack arg slots to registers based
// on the native calling convention (e.g., arg 6 to R9 on x86-64).
// Fits in 2048B
// Per-cpu temp buffers used by printf-like helpers to store the bprintf binary
// arguments representation.
// 8 bit slave DMA, channels 0..3
// 16 bit master DMA, ch 4(=slave input)..7
// single-channel mask (w)
// mode register (w)
// clear pointer flip-flop (w)
// single-channel mask (w)
// mode register (w)
// clear pointer flip-flop (w)
// DMA page registers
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
macro_rules! ARRAY_SIZE__13 {
    () => {
        ((core::mem::size_of::<[hlist_bl_head; 1024]>() as u64)
                / (core::mem::size_of::<hlist_bl_head>() as u64))
            .wrapping_add(__must_be_array__5!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__26 {
    () => {
        ((core::mem::size_of::<[ctl_table; 2]>() as u64)
                / (core::mem::size_of::<ctl_table>() as u64))
            .wrapping_add(__must_be_array__13!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__30 {
    () => {
        ((core::mem::size_of::<[ctl_table; 2]>() as u64)
                / (core::mem::size_of::<ctl_table>() as u64))
            .wrapping_add(__must_be_array__9!() as u64)
    };
}

const BITS_PER_LONG: i32 = 64i32;

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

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

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__406 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_207>() as i32
    };
}

macro_rules! DCACHE_OP_FLAGS {
    () => {
        (DCACHE_OP_HASH as i32) | (DCACHE_OP_COMPARE as i32)
            | (DCACHE_OP_REVALIDATE as i32) | (DCACHE_OP_WEAK_REVALIDATE as i32)
            | (DCACHE_OP_DELETE as i32) | (DCACHE_OP_PRUNE as i32)
            | (DCACHE_OP_REAL as i32)
    };
}

const DNAME_INLINE_WORDS: i32 = 5i32;

const EBUSY: i32 = 16i32;

const EINVAL: i32 = 22i32;

const ELOOP: i32 = 40i32;

const ENAMETOOLONG: i32 = 36i32;

const ENOENT: i32 = 2i32;

const ENOMEM: i32 = 12i32;

const ESTALE: i32 = 116i32;

const FS_DELETE_SELF: i32 = 0x00000400i32;

const FS_EVENTS_POSS_ON_CHILD: i32 = 0x00010000i32 | 0x00040000i32 | 0x00020000i32
    | 0x00100000i32 | 0x00000001i32 | 0x00000002i32 | 0x00000004i32 | 0x00000008i32
    | 0x00000010i32 | 0x00000020i32 | 0x00001000i32;

const FS_EVENT_ON_CHILD: i32 = 0x08000000i32;

const FS_ISDIR: i32 = 0x40000000i32;

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__5 {
    () => {
        BUILD_BUG_ON_ZERO__406!()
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
macro_rules! GENMASK_TYPE__4 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__5!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!() >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            ) as $t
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

macro_rules! GENMASK__3 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__4!(u64, $h, $l)
    };
}

const GOLDEN_RATIO_32: i32 = 0x61c88647i32;

const HASH_EARLY: i32 = 0x00000001i32;

const HASH_ZERO: i32 = 0x00000002i32;

macro_rules! INIT_HLIST_BL_HEAD {
    ($ptr:expr) => {
        unsafe {
            (*$ptr).first = core::ptr::null_mut::<hlist_bl_node>();
        }
    };
}

macro_rules! INIT_HLIST_HEAD {
    ($ptr:expr) => {
        unsafe {
            (*$ptr).first = core::ptr::null_mut::<hlist_node>();
        }
    };
}

const IN_LOOKUP_SHIFT: i32 = 10i32;

const IOP_LOOKUP: i32 = 0x0002i32;

const IOP_NOFOLLOW: i32 = 0x0004i32;

macro_rules! IS_AUTOMOUNT {
    ($inode:expr) => {
        (unsafe { (*$inode).i_flags }) & ((1i32 << 11i32) as u32)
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

macro_rules! IS_ROOT__2 {
    ($x:expr) => {
        ($x) == unsafe { (*$x).d_parent as *const dentry }
    };
}

macro_rules! IS_ROOT {
    ($x:expr) => {
        ($x) == unsafe { (*$x).d_parent }
    };
}

macro_rules! I_DIRTY {
    () => {
        (I_DIRTY_SYNC as i32) | (I_DIRTY_DATASYNC as i32) | (I_DIRTY_PAGES as i32)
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

const L1_CACHE_BYTES: i32 = 1i32 << 6i32;

const LIST_BL_LOCKMASK: u64 = 1u64;

const MAX_NUMNODES: i32 = 1i32 << 6i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

/// RCU_INITIALIZER() - statically initialize an RCU-protected global variable
/// @v: The value to statically initialize with.
macro_rules! RCU_INITIALIZER {
    ($v:expr) => {
        $v
    };
}

macro_rules! RCU_LOCKDEP_WARN {
    ($c:expr) => {
        loop {
            let __v: bool = if 0i32 != 0i32 {
                $c
            } else {
                false
            };
            if !__v {
                break;
            }
        }
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const RWSEM_WRITER_LOCKED: u64 = 1u64 << 0i32;

const SIZE_MAX: u64 = !(0i32 as u64);

const SLAB_ACCOUNT: u32 = 0u32;

/// Panic if kmem_cache_create() fails
macro_rules! SLAB_PANIC {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_PANIC as i32)
    };
}

macro_rules! SLAB_RECLAIM_ACCOUNT {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_RECLAIM_ACCOUNT as i32)
    };
}

macro_rules! S_ISDIR {
    ($m:expr) => {
        (($m) as i32) & 0o0170000 == 0o040000
    };
}

macro_rules! S_ISREG {
    ($m:expr) => {
        (($m) as i32) & 0o0170000 == 0o100000
    };
}

const TIF_NEED_RESCHED: i32 = 4i32;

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

const _BITOPS_LONG_SHIFT: i32 = 6i32;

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

macro_rules! __LOCKREF_DEAD_VAL {
    () => {
        128i32.wrapping_neg()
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

macro_rules! __SLAB_FLAG_BIT {
    ($nr:expr) => {
        (1u32 << $nr) as u32
    };
}

macro_rules! __WRITE_ONCE__9 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!($x) as *mut u32, $val)
        };
    };
}

macro_rules! __WRITE_ONCE__15 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut hlist_bl_node,
                $val,
            )
        };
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

macro_rules! __WRITE_ONCE__39 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *const u8,
                ($val) as *const u8,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__2 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut hlist_node,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__3 {
    ($x:expr, $val:expr) => {
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!($x) as *mut *mut *mut hlist_node,
                $val,
            )
        };
    };
}

macro_rules! __WRITE_ONCE__5 {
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

macro_rules! ___wait_is_interruptible {
    ($state:expr) => {
        !(1i32 != 0i32) || ($state) & (0x00000001 | 0x00000100) != 0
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

/// __acquire_shared() - function to acquire context lock shared
/// @x: context lock instance pointer
///
/// No-op function that acquires the given context lock instance @x with shared
/// access.
macro_rules! __acquire_shared {
    () => {
        __acquire_shared_ctx_lock!();
    };
}

macro_rules! __acquire_shared_ctx_lock {
    () => {};
}

macro_rules! __assume_ctx_lock {
    ($var:expr) => {
        $var;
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
        unsafe { class_rcu_is_conditional }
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

macro_rules! __must_be_array__5 {
    () => {
        core::mem::size_of::<__SlateRecord_dcache_c_3512>() as i32
    };
}

macro_rules! __must_be_array__9 {
    () => {
        core::mem::size_of::<__SlateRecord_dcache_c_242>() as i32
    };
}

macro_rules! __must_be_array__13 {
    () => {
        core::mem::size_of::<__SlateRecord_dcache_c_243>() as i32
    };
}

macro_rules! __must_be_array__23 {
    () => {
        core::mem::size_of::<__SlateRecord_dcache_c_1929_4>() as i32
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__2 {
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
macro_rules! __native_word__21 {
    () => {
        ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__5 {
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
macro_rules! __native_word__9 {
    () => {
        ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__29 {
    () => {
        ((const { core::mem::size_of::<*mut dentry>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut dentry>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut dentry>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut dentry>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word {
    () => {
        ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__6 {
    () => {
        ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__13 {
    () => {
        ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<i32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__54 {
    () => {
        ((const { core::mem::size_of::<*mut inode>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut inode>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut inode>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut inode>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__15 {
    () => {
        ((const { core::mem::size_of::<*mut fsnotify_sb_info>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut fsnotify_sb_info>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut fsnotify_sb_info>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut fsnotify_sb_info>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)
    };
}

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__3 {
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

/// Is this type a native word size -- useful for atomic operations
macro_rules! __native_word__34 {
    () => {
        ((const { core::mem::size_of::<*const u8>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*const u8>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*const u8>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*const u8>() }) as u64)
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

macro_rules! __ratelimit__13 {
    ($state:expr) => {
        unsafe { ___ratelimit($state, c"d_splice_alias_ops".as_ptr() as *const u8) }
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

/// __release_shared() - function to release context lock shared
/// @x: context lock instance pointer
///
/// No-op function that releases the given context lock instance @x with shared
/// access.
macro_rules! __release_shared {
    () => {
        __release_shared_ctx_lock!();
    };
}

macro_rules! __release_shared_ctx_lock {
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
macro_rules! __sign_use__5 {
    ($ux:expr) => {
        if is_signed_type!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32.wrapping_mul(((core::mem::size_of::<u64>() as u64) < 4) as i32),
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

macro_rules! __types_ok__5 {
    ($ux:expr, $uy:expr) => {
        __sign_use__4!($ux) & __sign_use__5!($uy)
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

/// __verify_pcpu_ptr() verifies @ptr is a percpu pointer without evaluating
/// @ptr and is invoked once before a percpu area is accessed by all
/// accessors and operations.  This is performed in the generic part of
/// percpu and arch overrides don't need to worry about it; however, if an
/// arch wants to implement an arch-specific percpu accessor or operation,
/// it may use __verify_pcpu_ptr() to verify the parameters.
///
/// + 0 is required in order to convert the pointer type from a
/// potential array type to a pointer to a single item of the array.
macro_rules! __verify_pcpu_ptr__2 {
    () => {
        let __vpp_verify: *const () = core::ptr::null_mut::<i64>() as *const ();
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

/// Remapping spinlock architecture specific functions to the corresponding
/// queued spinlock functions.
macro_rules! arch_spin_is_locked {
    ($l:expr) => {
        queued_spin_is_locked($l)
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

macro_rules! bytemask_from_count {
    ($cnt:expr) => {
        !(!0u64 << $cnt.wrapping_mul(8))
    };
}

/// check_add_overflow() - Calculate addition with overflow checking
/// @a: first addend
/// @b: second addend
/// @d: pointer to store sum
///
/// Returns true on wrap-around, false otherwise.
///
/// *@d holds the results of the attempted addition, regardless of whether
/// wrap-around occurred.
macro_rules! check_add_overflow {
    ($a:expr, $b:expr, $d:expr) => {
        __must_check_overflow(
            {
                let __t: i128 = (($a) as i128) + (($b) as i128);
                unsafe {
                    *$d = __t as u64;
                }
                ((__t as u64) as i128) != __t
            },
        )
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

macro_rules! cond_resched__12 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/fs/dcache.c".as_ptr() as *const u8,
            1729i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

macro_rules! cond_resched__19 {
    () => {
        let mut __v: i32;
        __might_resched(
            c"/home/takashi/c-corpus/linux/fs/dcache.c".as_ptr() as *const u8,
            833i32,
            0u32,
        );
        __v = _cond_resched();
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__40 {
    ($ptr:expr) => {
        {
            let mut __v: *mut dentry;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__51!() as isize)) as *mut ())
                    as *mut dentry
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
macro_rules! container_of__17 {
    ($ptr:expr) => {
        {
            let mut __v: *mut dentry;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__10!() as isize)) as *mut ())
                    as *mut dentry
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
macro_rules! container_of__21 {
    ($ptr:expr) => {
        {
            let mut __v: *mut dentry;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__27!() as isize)) as *mut ())
                    as *mut dentry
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
macro_rules! container_of__24 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__36!($type) as isize)) as *mut ())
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
macro_rules! container_of__13 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__68!($type) as isize)) as *mut ())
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
macro_rules! container_of__8 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__10!() as isize)) as *mut ())
                    as *mut $type
            };
            __v
        }
    };
}

/// cpumask_bits - get the bits in a cpumask
/// @maskp: the struct cpumask *
///
/// You should only assume nr_cpu_ids bits of this mask are valid.  This is
/// a macro so it's const-correct.
macro_rules! cpumask_bits {
    ($maskp:expr) => {
        unsafe { (*$maskp).bits.as_ptr() }
    };
}

macro_rules! current_thread_info {
    () => {
        get_current() as *mut thread_info
    };
}

macro_rules! first_node {
    ($src:expr) => {
        __first_node(
            core::ptr::addr_of_mut!($src) as *const __SlateRecord_nodemask_types_h_17,
        )
    };
}

/// flex_array_size() - Calculate size of a flexible array member
///                     within an enclosing structure.
/// @p: Pointer to the structure.
/// @member: Name of the flexible array member.
/// @count: Number of elements in the array.
///
/// Calculates size of a flexible array of @count number of @member
/// elements, at the end of structure @p.
///
/// Return: number of bytes needed or SIZE_MAX on overflow.
macro_rules! flex_array_size__8 {
    ($count:expr) => {
        size_mul(
            $count,
            (core::mem::size_of::<u8>() as u64)
                .wrapping_add(__must_be_array__23!() as u64),
        )
    };
}

/// A hash_len is a u64 with the hash of a string in the low
/// half and the length in the high half.
macro_rules! hashlen_hash {
    ($hashlen:expr) => {
        ($hashlen) as u32
    };
}

macro_rules! hashlen_len {
    ($hashlen:expr) => {
        (($hashlen) >> 32i32) as u32
    };
}

macro_rules! hlist_bl_entry {
    ($ptr:expr) => {
        container_of__40!($ptr)
    };
}

macro_rules! hlist_bl_entry__3 {
    ($ptr:expr) => {
        container_of__17!($ptr)
    };
}

macro_rules! hlist_entry__7 {
    ($ptr:expr, $type:ty) => {
        container_of__8!($ptr, $type)
    };
}

macro_rules! hlist_entry__3 {
    ($ptr:expr, $type:ty) => {
        container_of__24!($ptr, $type)
    };
}

macro_rules! hlist_entry__20 {
    ($ptr:expr) => {
        container_of__17!($ptr)
    };
}

macro_rules! hlist_entry__10 {
    ($ptr:expr) => {
        container_of__21!($ptr)
    };
}

macro_rules! hlist_entry_safe__2 {
    ($ptr:expr) => {
        {
            let mut __v: *mut dentry;
            let ____ptr: *mut hlist_node = $ptr;
            let __v2: *mut dentry = if !::slate_support::opaque_is_null(____ptr) {
                hlist_entry__10!(____ptr)
            } else {
                core::ptr::null_mut::<dentry>()
            };
            __v = __v2;
            __v
        }
    };
}

macro_rules! hlist_entry_safe__5 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            let ____ptr: *mut hlist_node = $ptr;
            let __v2: *mut dentry = if !::slate_support::opaque_is_null(____ptr) {
                hlist_entry__3!(____ptr, $type)
            } else {
                core::ptr::null_mut::<dentry>()
            };
            __v = __v2;
            __v
        }
    };
}

macro_rules! hlist_entry_safe {
    ($ptr:expr) => {
        {
            let mut __v: *mut dentry;
            let ____ptr: *mut hlist_node = $ptr;
            let __v2: *mut dentry = if !::slate_support::opaque_is_null(____ptr) {
                hlist_entry__20!(____ptr)
            } else {
                core::ptr::null_mut::<dentry>()
            };
            __v = __v2;
            __v
        }
    };
}

/// Get bit address from inode->i_state to use with wait_var_event()
/// infrastructre.
macro_rules! inode_state_wait_address {
    ($inode:expr, $bit:expr) => {
        unsafe {
            (core::ptr::addr_of_mut!((*$inode).i_state) as *mut u8)
                .wrapping_offset(($bit) as isize)
        }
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
macro_rules! is_signed_type__4 {
    () => {
        (1i32.wrapping_neg() as i32) < 1i32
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

/// kcsan_check_read - check regular read access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_read__2 {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(($ptr) as *const (), ($size) as u64, 0i32);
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

/// kcsan_check_write - check regular write access for races
///
/// @ptr: address of access
/// @size: size of access
macro_rules! kcsan_check_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access(absolute_pointer!($ptr) as *const (), $size, 1i32 << 0i32);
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

macro_rules! kcsan_wmb {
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

macro_rules! likely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! likely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__27 {
    ($ptr:expr, $type:ty) => {
        container_of__13!($ptr, $type)
    };
}

macro_rules! lock_acquire {
    () => {};
}

macro_rules! lock_acquire_exclusive {
    () => {
        lock_acquire!();
    };
}

macro_rules! lock_release {
    () => {};
}

macro_rules! lockdep_assert {
    () => {};
}

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

macro_rules! lockdep_assert_held_write {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

macro_rules! lockdep_assert_preemption_disabled {
    () => {};
}

macro_rules! lockdep_init_map {
    ($name:expr, $key:expr) => {
        $name;
        $key;
    };
}

macro_rules! might_sleep {
    () => {
        might_resched();
    };
}

/// Calculate "x * n / d" without unnecessary overflow or loss of precision.
macro_rules! mult_frac__2 {
    ($x:expr, $n:expr, $d:expr) => {
        {
            let mut __v: u64;
            let x_: u64 = $x;
            let n_: i32 = $n;
            let d_: i32 = $d;
            let q: u64 = x_ / (d_ as u64);
            let r: u64 = x_ % (d_ as u64);
            __v = q
                .wrapping_mul(n_ as u64)
                .wrapping_add(r.wrapping_mul(n_ as u64) / (d_ as u64));
            __v
        }
    };
}

macro_rules! next_node {
    ($n:expr, $src:expr) => {
        __next_node(
            $n,
            core::ptr::addr_of_mut!($src) as *const __SlateRecord_nodemask_types_h_17,
        )
    };
}

macro_rules! offsetof__51 {
    () => {
        core::mem::offset_of!(dentry, d_hash) as u64
    };
}

macro_rules! offsetof__27 {
    () => {
        core::mem::offset_of!(dentry, d_sib) as u64
    };
}

macro_rules! offsetof__18 {
    () => {
        24u64
    };
}

macro_rules! offsetof__68 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, d_lru) as u64
    };
}

macro_rules! offsetof__10 {
    () => {
        176u64
    };
}

macro_rules! offsetof__5 {
    () => {
        8u64
    };
}

macro_rules! offsetof__84 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, d_shortname.string) as u64
    };
}

macro_rules! offsetof__36 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, d_sib) as u64
    };
}

macro_rules! per_cpu_offset {
    ($x:expr) => {
        unsafe { __per_cpu_offset[($x) as usize] }
    };
}

macro_rules! preempt_count_add {
    ($val:expr) => {
        __preempt_count_add($val);
    };
}

macro_rules! preempt_count_dec_and_test {
    () => {
        __preempt_count_dec_and_test()
    };
}

macro_rules! preempt_count_inc {
    () => {
        preempt_count_add!(1i32);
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
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1, $__VA_ARGS____2);
    };
}

macro_rules! printk_index_wrap {
    ($_fmt:expr $(, $__VA_ARGS__:expr)*) => {
        let mut __v: i32;
        __printk_index_emit!();
        __v = unsafe { _printk(($_fmt) as *const u8, $($__VA_ARGS__,)*) };
    };
}

/// raw_read_seqcount() - read the raw seqcount_t counter value
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
///
/// raw_read_seqcount opens a read critical section of the given
/// seqcount_t, without any lockdep checking, and without checking or
/// masking the sequence counter LSB. Calling code is responsible for
/// handling that.
///
/// Return: count to be passed to read_seqcount_retry()
macro_rules! raw_read_seqcount {
    ($s:expr) => {
        {
            let mut __v: u32;
            let __seq: u32 = seqprop_sequence!($s);
            kcsan_atomic_next(1000i32);
            __v = __seq;
            __v
        }
    };
}

/// raw_seqcount_begin() - begin a seqcount_t read critical section w/o
///                        lockdep and w/o counter stabilization
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
///
/// raw_seqcount_begin opens a read critical section of the given
/// seqcount_t. Unlike read_seqcount_begin(), this function will not wait
/// for the count to stabilize. If a writer is active when it begins, it
/// will fail the read_seqcount_retry() at the end of the read critical
/// section instead of stabilizing at the beginning of it.
///
/// Use this only in special kernel hot paths where the read section is
/// small and has a high probability of success through other external
/// means. It will save a single branching instruction.
///
/// Return: count to be passed to read_seqcount_retry()
/// 									 * If the counter is odd, let read_seqcount_retry() fail		 * by decrementing the counter.
macro_rules! raw_seqcount_begin {
    ($s:expr) => {
        {
            let mut __v: u32;
            __v = raw_read_seqcount!($s) & (!1i32 as u32);
            __v
        }
    };
}

macro_rules! raw_spin_is_locked {
    ($lock:expr) => {
        unsafe { arch_spin_is_locked!(core::ptr::addr_of_mut!((*$lock).raw_lock)) }
    };
}

macro_rules! raw_spin_lock {
    ($lock:expr) => {
        unsafe { _raw_spin_lock($lock) };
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

macro_rules! rcu_lock_acquire {
    () => {};
}

macro_rules! rcu_lock_release {
    () => {};
}

/// read_seqcount_retry() - end a seqcount_t read critical section
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
/// @start: count, from read_seqcount_begin()
///
/// read_seqcount_retry closes the read critical section of given
/// seqcount_t.  If the critical section was invalid, it must be ignored
/// (and typically retried).
///
/// Return: true if a read section retry is required, else false
macro_rules! read_seqcount_retry__2 {
    ($s:expr, $start:expr) => {
        do_read_seqcount_retry(seqprop_const_ptr__2!($s), $start)
    };
}

/// read_seqcount_retry() - end a seqcount_t read critical section
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
/// @start: count, from read_seqcount_begin()
///
/// read_seqcount_retry closes the read critical section of given
/// seqcount_t.  If the critical section was invalid, it must be ignored
/// (and typically retried).
///
/// Return: true if a read section retry is required, else false
macro_rules! read_seqcount_retry {
    ($s:expr, $start:expr) => {
        do_read_seqcount_retry(seqprop_const_ptr!($s), $start)
    };
}

macro_rules! register_sysctl_init {
    ($path:expr, $table:expr) => {
        unsafe {
            __register_sysctl_init(
                ($path) as *const u8,
                $table,
                c"vm_dcache_sysctls".as_ptr() as *const u8,
                ARRAY_SIZE__30!(),
            )
        };
    };
}

macro_rules! register_sysctl_init__6 {
    ($path:expr, $table:expr) => {
        unsafe {
            __register_sysctl_init(
                ($path) as *const u8,
                $table,
                c"fs_dcache_sysctls".as_ptr() as *const u8,
                ARRAY_SIZE__26!(),
            )
        };
    };
}

macro_rules! seqcount_LOCKNAME_init {
    ($s:expr) => {
        let ____s: *mut seqcount_spinlock = $s;
        unsafe {
            seqcount_init!(core::ptr::addr_of_mut!((*____s).seqcount));
        }
    };
}

macro_rules! seqcount_acquire {
    () => {
        lock_acquire_exclusive!();
    };
}

macro_rules! seqcount_init {
    ($s:expr) => {
        __seqcount_init($s, None, None);
    };
}

macro_rules! seqcount_release {
    () => {
        lock_release!();
    };
}

macro_rules! seqcount_spinlock_init {
    ($s:expr) => {
        seqcount_LOCKNAME_init!($s);
    };
}

macro_rules! seqprop_assert {
    ($s:expr) => {
        __seqprop_spinlock_assert(($s) as *const seqcount_spinlock);
    };
}

macro_rules! seqprop_const_ptr {
    ($s:expr) => {
        __seqprop_spinlock_const_ptr(($s) as *const seqcount_spinlock)
    };
}

macro_rules! seqprop_const_ptr__2 {
    ($s:expr) => {
        __seqprop_spinlock_const_ptr($s)
    };
}

macro_rules! seqprop_preemptible {
    ($s:expr) => {
        __seqprop_spinlock_preemptible(($s) as *const seqcount_spinlock)
    };
}

macro_rules! seqprop_ptr {
    ($s:expr) => {
        __seqprop_spinlock_ptr($s)
    };
}

macro_rules! seqprop_sequence__2 {
    ($s:expr) => {
        __seqprop_spinlock_sequence($s)
    };
}

macro_rules! seqprop_sequence {
    ($s:expr) => {
        __seqprop_spinlock_sequence(($s) as *const seqcount_spinlock)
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

macro_rules! spin_acquire {
    () => {
        lock_acquire_exclusive!();
    };
}

macro_rules! spin_lock_nested {
    ($lock:expr, $subclass:expr) => {
        raw_spin_lock_nested!(spinlock_check($lock), $subclass);
        __release!();
        __acquire!();
    };
}

macro_rules! spin_release {
    () => {
        lock_release!();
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

/// struct_size() - Calculate size of structure with trailing flexible array.
/// @p: Pointer to the structure.
/// @member: Name of the array member.
/// @count: Number of elements in the array.
///
/// Calculates size of memory needed for structure of @p followed by an
/// array of @count number of @member elements.
///
/// Return: number of bytes needed or SIZE_MAX on overflow.
macro_rules! struct_size__4 {
    ($count:expr) => {
        size_add(24u64, flex_array_size__8!($count))
    };
}

/// struct_size_t() - Calculate size of structure with trailing flexible array
/// @type: structure type name.
/// @member: Name of the array member.
/// @count: Number of elements in the array.
///
/// Calculates size of memory needed for structure @type followed by an
/// array of @count number of @member elements. Prefer using struct_size()
/// when possible instead, to keep calculations associated with a specific
/// instance variable of type @type.
///
/// Return: number of bytes needed or SIZE_MAX on overflow.
macro_rules! struct_size_t__9 {
    ($count:expr) => {
        struct_size__4!($count)
    };
}

/// swap - swap values of @a and @b
/// @a: first value
/// @b: second value
macro_rules! swap {
    ($a:expr, $b:expr) => {
        let __tmp: u64 = $a;
        $a = $b;
        $b = __tmp;
    };
}

/// swap - swap values of @a and @b
/// @a: first value
/// @b: second value
macro_rules! swap__4 {
    ($a:expr, $b:expr) => {
        let __tmp: *const u8 = $a;
        $a = $b;
        $b = __tmp;
    };
}

macro_rules! test_bit__4 {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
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

macro_rules! unlikely__4 {
    ($x:expr) => {
        !(!(($x) != None)) as i64
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! unlikely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
    };
}

/// wake_up_var_locked - wake up waiters for a variable while holding a spinlock or mutex
/// @var: the address of the variable being waited on
/// @lock: The spinlock or mutex what protects the variable
///
/// Send a wake up for the given variable which should be waited for with
/// wait_var_event_spinlock() or wait_var_event_mutex().  Unlike wake_up_var(),
/// no extra barriers are needed as the locking provides sufficient sequencing.
macro_rules! wake_up_var_locked {
    ($var:expr) => {
        wake_up_var_protected!($var);
    };
}

/// wake_up_var_protected - wake up waiters for a variable asserting that it is safe
/// @var: the address of the variable being waited on
/// @cond: the condition which afirms this is safe
///
/// When waking waiters which use wait_var_event_any_lock() the waker must be
/// holding the reelvant lock to avoid races.  This version of wake_up_var()
/// asserts that the relevant lock is held and so no barrier is needed.
/// The @cond is only tested when CONFIG_LOCKDEP is enabled.
macro_rules! wake_up_var_protected {
    ($var:expr) => {
        lockdep_assert!();
        unsafe { wake_up_var(($var) as *mut ()) };
    };
}

/// write_seqcount_invalidate() - invalidate in-progress seqcount_t read
///                               side operations
/// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
///
/// After write_seqcount_invalidate, no seqcount_t read side operations
/// will complete successfully and see data older than this.
macro_rules! write_seqcount_invalidate {
    ($s:expr) => {
        do_write_seqcount_invalidate(seqprop_ptr!($s));
    };
}

unsafe extern "C" {
    static mut __per_cpu_offset: [u64; 64];
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut __SCK__might_resched: static_call_key;
    static mut node_states: [__SlateRecord_nodemask_types_h_17; 6];
    static mut __cpu_possible_mask: cpumask;
    static cpuinfo_op: seq_operations;
    static mut __preempt_count: u64;
    static mut __SCK__preempt_schedule: static_call_key;
    static mut __SCK__cond_resched: static_call_key;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static sysctl_vals: [i32; 0];
    static mut _data: [u8; 0];
    static mut _sdata: [u8; 0];
    static mut _edata: [u8; 0];
    static mut kstat: kernel_stat;
    static mut hashdist: bool;
    static mut mount_lock: seqlock;
    static mut __start_runtime_shift_d_hash_shift: [i32; 0];
    static mut __stop_runtime_shift_d_hash_shift: [i32; 0];
    static mut __start_runtime_ptr_dentry_hashtable: [i32; 0];
    static mut __stop_runtime_ptr_dentry_hashtable: [i32; 0];
    static mut __start_runtime_ptr___dentry_cache: [i32; 0];
    static mut __stop_runtime_ptr___dentry_cache: [i32; 0];
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn ___ratelimit(arg0: *mut ratelimit_state, arg1: *const u8) -> i32;
    fn __bad_size_call_parameter();
    fn __compiletime_assert_0();
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __cmpxchg_wrong_size();
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn _find_first_bit(arg0: *const u64, arg1: u64) -> u64;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn _kstrtoul(arg0: *const u8, arg1: u32, arg2: *mut u64) -> i32;
    fn kstrtoull(arg0: *const u8, arg1: u32, arg2: *mut u64) -> i32;
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn __cond_resched() -> i32;
    fn __SCT__might_resched() -> i32;
    fn __compiletime_assert_14();
    fn __compiletime_assert_15();
    fn __compiletime_assert_16();
    fn __compiletime_assert_19();
    fn __compiletime_assert_20();
    fn __compiletime_assert_28();
    fn __compiletime_assert_29();
    fn __compiletime_assert_30();
    fn __compiletime_assert_31();
    fn __compiletime_assert_32();
    fn __compiletime_assert_33();
    fn __compiletime_assert_34();
    fn __compiletime_assert_48();
    fn __compiletime_assert_51();
    fn _raw_spin_lock(arg0: *mut raw_spinlock);
    fn _raw_spin_trylock(arg0: *mut raw_spinlock) -> i32;
    fn _raw_spin_unlock(arg0: *mut raw_spinlock);
    fn schedule();
    fn __SCT__cond_resched() -> i32;
    fn prepare_to_wait_event(
        arg0: *mut wait_queue_head,
        arg1: *mut wait_queue_entry,
        arg2: i32,
    ) -> i64;
    fn finish_wait(arg0: *mut wait_queue_head, arg1: *mut wait_queue_entry);
    fn mutex_trylock(arg0: *mut mutex) -> i32;
    fn mutex_unlock(arg0: *mut mutex);
    fn __compiletime_assert_110();
    fn __compiletime_assert_111();
    fn __compiletime_assert_112();
    fn __compiletime_assert_113();
    fn __compiletime_assert_114();
    fn __compiletime_assert_115();
    fn __compiletime_assert_116();
    fn __compiletime_assert_117();
    fn __compiletime_assert_118();
    fn __compiletime_assert_119();
    fn __compiletime_assert_120();
    fn __compiletime_assert_121();
    fn __compiletime_assert_122();
    fn __compiletime_assert_123();
    fn __compiletime_assert_124();
    fn __compiletime_assert_125();
    fn __compiletime_assert_126();
    fn __compiletime_assert_127();
    fn __compiletime_assert_128();
    fn call_rcu(
        arg0: *mut callback_head,
        arg1: Option<unsafe extern "C" fn(*mut callback_head)>,
    );
    fn __rcu_read_lock();
    fn __rcu_read_unlock();
    fn rcu_is_watching() -> bool;
    fn kvfree_call_rcu(arg0: *mut kvfree_rcu_head, arg1: *mut ());
    fn down_read_trylock(arg0: *mut rw_semaphore) -> i32;
    fn up_read(arg0: *mut rw_semaphore);
    fn __init_swait_queue_head(
        arg0: *mut swait_queue_head,
        arg1: *const u8,
        arg2: *mut lock_class_key,
    );
    fn wait_for_completion(arg0: *mut completion);
    fn complete(arg0: *mut completion);
    fn __kmem_cache_create_args(
        arg0: *const u8,
        arg1: u32,
        arg2: *mut kmem_cache_args,
        arg3: u32,
    ) -> *mut kmem_cache;
    fn kfree(arg0: *const ());
    fn __compiletime_assert_257();
    fn __builtin_unreachable();
    fn kmem_cache_alloc_lru_noprof(
        arg0: *mut kmem_cache,
        arg1: *mut list_lru,
        arg2: u32,
    ) -> *mut ();
    fn kmem_cache_free(arg0: *mut kmem_cache, arg1: *mut ());
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn cache_get_priv_group(arg0: *mut cacheinfo) -> *const attribute_group;
    fn proc_dointvec_minmax(
        arg0: *const ctl_table,
        arg1: i32,
        arg2: *mut (),
        arg3: *mut u64,
        arg4: *mut i64,
    ) -> i32;
    fn proc_doulongvec_minmax(
        arg0: *const ctl_table,
        arg1: i32,
        arg2: *mut (),
        arg3: *mut u64,
        arg4: *mut i64,
    ) -> i32;
    fn __register_sysctl_init(
        arg0: *const u8,
        arg1: *const ctl_table,
        arg2: *const u8,
        arg3: u64,
    );
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_376();
    fn list_lru_add_obj(arg0: *mut list_lru, arg1: *mut list_head) -> bool;
    fn list_lru_del_obj(arg0: *mut list_lru, arg1: *mut list_head) -> bool;
    fn list_lru_count_node(arg0: *mut list_lru, arg1: i32) -> u64;
    fn list_lru_isolate(arg0: *mut list_lru_one, arg1: *mut list_head);
    fn list_lru_isolate_move(
        arg0: *mut list_lru_one,
        arg1: *mut list_head,
        arg2: *mut list_head,
    );
    fn list_lru_walk_one(
        arg0: *mut list_lru,
        arg1: i32,
        arg2: *mut mem_cgroup,
        arg3: Option<unsafe extern "C" fn(*mut list_head, *mut list_lru_one, *mut ()) -> u32>,
        arg4: *mut (),
        arg5: *mut u64,
    ) -> u64;
    fn list_lru_walk_node(
        arg0: *mut list_lru,
        arg1: i32,
        arg2: Option<unsafe extern "C" fn(*mut list_head, *mut list_lru_one, *mut ()) -> u32>,
        arg3: *mut (),
        arg4: *mut u64,
    ) -> u64;
    fn __compiletime_assert_400();
    fn __compiletime_assert_408();
    fn __compiletime_assert_409();
    fn __compiletime_assert_410();
    fn lockref_get(arg0: *mut lockref);
    fn lockref_put_return(arg0: *mut lockref) -> i32;
    fn lockref_get_not_zero(arg0: *mut lockref) -> bool;
    fn lockref_mark_dead(arg0: *mut lockref);
    fn lockref_get_not_dead(arg0: *mut lockref) -> bool;
    fn __compiletime_assert_411();
    fn __compiletime_assert_412();
    fn full_name_hash(arg0: *const (), arg1: *const u8, arg2: u32) -> u32;
    fn hashlen_string(arg0: *const (), arg1: *const u8) -> u64;
    fn __compiletime_assert_413();
    fn __compiletime_assert_414();
    fn init_wait_var_entry(arg0: *mut wait_bit_queue_entry, arg1: *mut (), arg2: i32);
    fn wake_up_var(arg0: *mut ());
    fn __var_waitqueue(arg0: *mut ()) -> *mut wait_queue_head;
    fn __compiletime_assert_419();
    fn inode_init();
    fn inode_init_early();
    fn files_init();
    fn files_maxfiles_init();
    fn __compiletime_assert_424();
    fn __compiletime_assert_425();
    fn __mark_inode_dirty(arg0: *mut inode, arg1: i32);
    fn drop_nlink(arg0: *mut inode);
    fn iput(arg0: *mut inode);
    fn __compiletime_assert_519();
    fn fsnotify(
        arg0: u32,
        arg1: *const (),
        arg2: i32,
        arg3: *mut inode,
        arg4: *const qstr,
        arg5: *mut inode,
        arg6: u32,
    ) -> i32;
    fn __fsnotify_inode_delete(arg0: *mut inode);
    fn __compiletime_assert_520();
    fn security_d_instantiate(arg0: *mut dentry, arg1: *mut inode);
    fn alloc_large_system_hash(
        arg0: *const u8,
        arg1: u64,
        arg2: u64,
        arg3: i32,
        arg4: i32,
        arg5: *mut u32,
        arg6: *mut u32,
        arg7: u64,
        arg8: u64,
    ) -> *mut ();
    fn bdev_cache_init();
    fn chrdev_init();
    fn filename_init();
    fn mnt_init();
    fn simple_dname(arg0: *mut dentry, arg1: *mut u8, arg2: i32) -> *mut u8;
    fn __lookup_mnt(arg0: *mut vfsmount, arg1: *mut dentry) -> *mut mount;
    fn __detach_mounts(arg0: *mut dentry);
    fn __compiletime_assert_664();
    fn __compiletime_assert_665();
    fn __compiletime_assert_667();
    fn __compiletime_assert_669();
    fn __compiletime_assert_670();
    fn __compiletime_assert_671();
    fn __compiletime_assert_672();
    fn __compiletime_assert_673();
    fn __compiletime_assert_690();
    fn __compiletime_assert_699();
    fn __compiletime_assert_713();
    fn __compiletime_assert_714();
    fn __compiletime_assert_739();
    fn __compiletime_assert_741();
    fn __compiletime_assert_743();
    fn __compiletime_assert_745();
    fn __compiletime_assert_748();
    fn __compiletime_assert_750();
    fn __compiletime_assert_753();
    fn __compiletime_assert_754();
    fn __compiletime_assert_755();
    fn __compiletime_assert_756();
    fn __compiletime_assert_757();
    fn __compiletime_assert_758();
    fn __compiletime_assert_768();
    fn __compiletime_assert_798();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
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
struct kvfree_rcu_head {
    next: *mut kvfree_rcu_head,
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

fn kcsan_nestable_atomic_begin() {}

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

fn kcsan_nestable_atomic_end() {}

fn kcsan_atomic_next(n: i32) {}

fn kcsan_check_access(ptr: *const (), size: u64, r#type: i32) {}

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
fn read_word_at_a_time(addr: *const ()) -> u64 {
    // open-coded instrument_read(addr, 1)
    kasan_check_read(addr, 1u32);
    kcsan_check_read__2!(addr, 1i32);
    // This load can race with concurrent stores to out-of-bounds memory,
    // but READ_ONCE() can't be used because it requires higher alignment
    // than plain loads in arm64 builds with LTO.
    unsafe { *(addr as *mut u64) }
}

#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely!(overflow) != 0
}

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
fn size_add(addend1: u64, addend2: u64) -> u64 {
    let mut bytes: u64 = 0;
    if check_add_overflow!(addend1, addend2, core::ptr::addr_of_mut!(bytes)) {
        return SIZE_MAX;
    }
    bytes
}

// __set_flex_counter() - Set the counter associated with the given flexible
//                        array member that has been annoated by __counted_by().
// @FAM: Instance of flexible array member within a given struct.
// @COUNT: Value to store to the __counted_by annotated @FAM_PTR's counter.
//
// This is a no-op if no annotation exists. Count needs to be checked with
// overflows_flex_counter_type() before using this function.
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
struct io_bitmap {}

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
struct lockdep_map {}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_static_call_types_h_65 {
    r#type: u64,
    mods: *mut static_call_mod,
    sites: *mut static_call_site,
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

impl ratelimit_state {
    const ZERO: Self = Self {
        lock: raw_spinlock::ZERO,
        interval: 0i32,
        burst: 0i32,
        rs_n_left: __SlateRecord_types_h_188::ZERO,
        missed: __SlateRecord_types_h_188::ZERO,
        flags: 0u32,
        begin: 0u64,
    };
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct cacheline_padding {
    x: [u8; 0],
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

// Format: <modname>__<counter>_<line>_<fn>
// Format: __<prefix>__<iid><id>
#[repr(C)]
#[derive(Clone, Copy)]
struct obs_kernel_param {
    str: *const u8,
    setup_func: Option<unsafe extern "C" fn(*mut u8) -> i32>,
    early: i32,
}

// Only for really core code.  See moduleparam.h for the normal way.
//
// Force the alignment so the compiler doesn't space elements of the
// obs_kernel_param "array" too far apart in .init.setup.
// NOTE: __setup functions return values:
// @fn returns 1 (or non-zero) if the option argument is "handled"
// and returns 0 if the option argument is "not handled".
#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_site {
    addr: i32,
    key: i32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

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
unsafe extern "C" fn __WARN_validate_printf(fmt: *const u8, mut __va_args: ...) {}

// inhibit tail-call optimization
#[repr(C)]
#[derive(Clone, Copy)]
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
}

fn kmsan_unpoison_memory(address: *const (), size: u64) {}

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
fn arch___clear_bit(nr: u64, addr: *mut u64) {
    unsafe {
        core::arch::asm!(
            " btrq  {1:r},({0:r})",
            in(reg) addr as *mut i64,
            in(reg) nr,
            options(nostack, att_syntax),
        );
    }
}

#[inline(always)]
fn arch___clear_bit_unlock(nr: i64, addr: *mut u64) {
    arch___clear_bit(nr as u64, addr);
}

#[inline(always)]
fn arch_test_and_set_bit(nr: i64, addr: *mut u64) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock  btsq  {2:r}, ({0:r})\nsetc {1}",
                in(reg) addr,
                lateout(reg_byte) __t0,
                in(reg) nr,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
    __v0
}

#[inline(always)]
fn arch_test_and_set_bit_lock(nr: i64, addr: *mut u64) -> bool {
    arch_test_and_set_bit(nr, addr)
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_67 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_207 {}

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

// ffz - find first zero bit in word
// @word: The word to search
//
// Undefined if no zero exists, so code should check against ~0UL first.
#[inline(always)]
fn instrument_write(v: *const (), size: u64) {
    kasan_check_write(v, size as u32);
    kcsan_check_write!(v, size);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct perf_event {}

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

// instrument_get_user() - add instrumentation to get_user()-like macros
// @to: destination variable, may not be address-taken
//
// get_user() and friends are fragile, so it may depend on the implementation
// whether the instrumentation happens before or after the data is copied from
// the userspace.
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
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    instrument_atomic_read(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_bit(nr, addr)
}

fn __clear_bit_unlock(nr: i64, addr: *mut u64) {
    kcsan_release!();
    instrument_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch___clear_bit_unlock(nr, addr);
}

fn test_and_set_bit_lock(nr: i64, addr: *mut u64) -> bool {
    instrument_atomic_read_write(
        addr.wrapping_offset(BIT_WORD!(nr) as isize) as *const (),
        core::mem::size_of::<i64>() as u64,
    );
    arch_test_and_set_bit_lock(nr, addr)
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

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
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct desc_struct {
    limit0: u16,
    base0: u16,
    __slate_bits_0: __slate_bits::__SlateBits125U0,
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn ERR_CAST(ptr: *const ()) -> *mut () {
    // cast away the const
    ptr as *mut ()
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
    __slate_bits_0: __slate_bits::__SlateBits130U0,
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
struct sem_undo_list {}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__5!((*v).counter, i);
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

#[inline(always)]
fn arch_atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "lock decl ({0:r})\nsete {1}",
                in(reg) core::ptr::addr_of_mut!((*v).counter),
                lateout(reg_byte) __t0,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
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

#[inline(always)]
fn raw_atomic_inc(v: *mut __SlateRecord_types_h_188) {
    arch_atomic_inc(v);
}

#[inline(always)]
fn raw_atomic_try_cmpxchg(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    arch_atomic_try_cmpxchg(v, old, new)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hrtimer_clock_base {}

#[inline(always)]
fn raw_atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    arch_atomic_dec_and_test(v)
}

#[inline(always)]
fn raw_atomic_fetch_add_unless(
    v: *mut __SlateRecord_types_h_188,
    a: i32,
    u: i32,
) -> i32 {
    let mut c: i32 = raw_atomic_read(v as *const __SlateRecord_types_h_188);
    while !(unlikely!(c == u) != 0) {
        if {
            let __t0 = c.wrapping_add(a);
            raw_atomic_try_cmpxchg(v, &mut c, __t0)
        } {
            break;
        }
    }
    c
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

#[inline(always)]
fn raw_atomic_add_unless(v: *mut __SlateRecord_types_h_188, a: i32, u: i32) -> bool {
    raw_atomic_fetch_add_unless(v, a, u) != u
}

#[inline(always)]
fn raw_atomic_inc_not_zero(v: *mut __SlateRecord_types_h_188) -> bool {
    raw_atomic_add_unless(v, 1i32, 0i32)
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

#[inline(always)]
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

#[inline(always)]
fn atomic_inc(v: *mut __SlateRecord_types_h_188) {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc(v);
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
fn atomic_dec_and_test(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_dec_and_test(v)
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
fn atomic_inc_not_zero(v: *mut __SlateRecord_types_h_188) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_inc_not_zero(v)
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

#[inline(always)]
fn find_first_bit(addr: *const u64, size: u64) -> u64 {
    if small_const_nbits!(size) {
        let val: u64 = (unsafe { *addr }) & GENMASK__3!(size.wrapping_sub(1), 0i32);
        return if val != 0 { __ffs!(val) } else { size };
    }
    unsafe { _find_first_bit(addr, size) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cpumask {
    bits: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_nodemask_types_h_17 {
    bits: [u64; 1],
}

fn kstrtoul(s: *const u8, base: u32, res: *mut u64) -> i32 {
    // We want to shortcut function call, but
    // __builtin_types_compatible_p(unsigned long, unsigned long long) = 0.
    if ((const { core::mem::size_of::<u64>() }) as u64)
        == ((const { core::mem::size_of::<u64>() }) as u64)
        && ((const { core::mem::align_of::<u64>() }) as u64)
            == ((const { core::mem::align_of::<u64>() }) as u64) {
        return unsafe { kstrtoull(s, base, res as *mut u64) };
    } else {
        return unsafe { _kstrtoul(s, base, res) };
    }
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

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__might_resched_13: *mut () = core::ptr::addr_of_mut!(__SCK__might_resched)
    as *mut ();

fn __might_resched(file: *const u8, line: i32, offsets: u32) {}

// LIST_HEAD - definition of a &struct list_head with initialization values
// @name: name of the list_head
fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_14() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word__2!()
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

#[repr(C)]
#[derive(Clone, Copy)]
struct workqueue_struct {}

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
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_16() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, new);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[inline(always)]
fn list_add(new: *mut list_head, head: *mut list_head) {
    __list_add(new, head, unsafe { (*head).next });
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

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_19() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, next);
    }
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

fn __list_del_entry(entry: *mut list_head) {
    if !__list_del_entry_valid(entry) {
        return;
    }
    unsafe { __list_del((*entry).prev, (*entry).next) };
}

fn list_del_init(entry: *mut list_head) {
    __list_del_entry(entry);
    INIT_LIST_HEAD(entry);
}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word__2!()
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
fn INIT_HLIST_NODE(h: *mut hlist_node) {
    unsafe {
        (*h).next = core::ptr::null_mut::<hlist_node>();
        (*h).pprev = core::ptr::null_mut::<*mut hlist_node>();
    }
}

fn hlist_unhashed(h: *const hlist_node) -> i32 {
    ::slate_support::opaque_is_null(unsafe { (*h).pprev }) as i32
}

fn hlist_empty(h: *const hlist_head) -> i32 {
    let mut __v0: *mut hlist_node;
    if !(__native_word__6!()
        || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_28() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*h).first) as *const *mut hlist_node,
        )
    };
    ::slate_support::opaque_is_null(__v0) as i32
}

fn __hlist_del(n: *mut hlist_node) {
    let next: *mut hlist_node = unsafe { (*n).next };
    let pprev: *mut *mut hlist_node = unsafe { (*n).pprev };
    if !(__native_word__6!()
        || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_29() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!(*pprev, next);
    }
    if !::slate_support::opaque_is_null(next) {
        if !(__native_word__9!()
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_30() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__3!((*next).pprev, pprev);
        }
    }
}

fn hlist_del_init(n: *mut hlist_node) {
    if hlist_unhashed(n as *const hlist_node) == 0 {
        __hlist_del(n);
        INIT_HLIST_NODE(n);
    }
}

fn hlist_add_head(n: *mut hlist_node, h: *mut hlist_head) {
    let first: *mut hlist_node = unsafe { (*h).first };
    if !(__native_word__6!()
        || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_31() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*n).next, first);
    }
    if !::slate_support::opaque_is_null(first) {
        if !(__native_word__9!()
            || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_32() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__3!((*first).pprev, core::ptr::addr_of_mut!((*n).next));
        }
    }
    if !(__native_word__6!()
        || ((const { core::mem::size_of::<*mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_33() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__2!((*h).first, n);
    }
    if !(__native_word__9!()
        || ((const { core::mem::size_of::<*mut *mut hlist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_34() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__3!((*n).pprev, core::ptr::addr_of_mut!((*h).first));
    }
}

// hlist_for_each_entry	- iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_node within the struct.
// hlist_for_each_entry_continue - iterate over a hlist continuing after current point
// @pos:	the type * to use as a loop cursor.
// @member:	the name of the hlist_node within the struct.
// hlist_for_each_entry_from - iterate over a hlist continuing from current point
// @pos:	the type * to use as a loop cursor.
// @member:	the name of the hlist_node within the struct.
// No static inline type checking - see Subtlety (1) above.
#[inline(always)]
fn __first_node(srcp: *const __SlateRecord_nodemask_types_h_17) -> u32 {
    let mut __v0: u64;
    let __UNIQUE_ID_x__46: i32 = MAX_NUMNODES;
    let __UNIQUE_ID_y__47: u64 = find_first_bit(
        unsafe { (*srcp).bits.as_ptr() },
        MAX_NUMNODES as u64,
    );
    if __types_ok__5!(__UNIQUE_ID_x__46, __UNIQUE_ID_y__47) == 0 {
        unsafe { __compiletime_assert_48() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__46 as u64) < __UNIQUE_ID_y__47 {
        __UNIQUE_ID_x__46 as u64
    } else {
        __UNIQUE_ID_y__47
    };
    __v0 as u32
}

#[inline(always)]
fn __next_node(n: i32, srcp: *const __SlateRecord_nodemask_types_h_17) -> u32 {
    let mut __v0: u64;
    let __UNIQUE_ID_x__49: i32 = MAX_NUMNODES;
    let __UNIQUE_ID_y__50: u64 = find_next_bit(
        unsafe { (*srcp).bits.as_ptr() },
        MAX_NUMNODES as u64,
        n.wrapping_add(1) as u64,
    );
    if __types_ok__5!(__UNIQUE_ID_x__49, __UNIQUE_ID_y__50) == 0 {
        unsafe { __compiletime_assert_51() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if (__UNIQUE_ID_x__49 as u64) < __UNIQUE_ID_y__50 {
        __UNIQUE_ID_x__49 as u64
    } else {
        __UNIQUE_ID_y__50
    };
    __v0 as u32
}

#[inline(always)]
fn native_pause() {
    unsafe {
        core::arch::asm!("pause", options(nostack, att_syntax));
    }
}

#[inline(always)]
fn cpu_relax() {
    native_pause();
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
    __slate_bits_0: __slate_bits::__SlateBits131U0,
    pkru: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __kernel_timespec {
    tv_sec: i64,
    tv_nsec: i64,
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
struct timespec64 {
    tv_sec: i64,
    tv_nsec: i64,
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
struct restart_block {
    arch_data: u64,
    r#fn: Option<unsafe extern "C" fn(*mut restart_block) -> i64>,
    __slate_anon_2: __SlateRecord_restart_block_h_29,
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
struct reclaim_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct thread_info {
    flags: u64,
    syscall_work: u64,
    status: u32,
    cpu: u32,
}

// 32-bit address space on 64 bits
// Thread-synchronous status.
//
// This is different from the flags in that nobody else
// ever touches our thread-synchronous status, so we don't
// have to worry about atomic accesses.
// 32bit syscall active (64BIT)
// regs poked by 32-bit ptracer
#[inline(always)]
fn tif_test_bit(bit: i32) -> bool {
    arch_test_bit(
        bit as u64,
        unsafe { core::ptr::addr_of_mut!((*current_thread_info!()).flags) as *const u64 },
    )
}

#[inline(always)]
fn tif_need_resched() -> bool {
    tif_test_bit(TIF_NEED_RESCHED)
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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

#[inline(always)]
fn __preempt_count_dec_and_test() -> bool {
    let mut __v0: bool;
    let mut c: bool = false;
    {
        let __t0: u8;
        unsafe {
            core::arch::asm!(
                "decq %gs:{0}(%rip)\nsete {1}",
                sym __preempt_count,
                lateout(reg_byte) __t0,
                options(nostack, att_syntax),
            );
        }
        c = __t0 != 0;
    }
    __v0 = c;
    __v0
}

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
// preempt_disable_nested - Disable preemption inside a normally preempt disabled section
//
// Use for code which requires preemption protection inside a critical
// section which has preemption disabled implicitly on non-PREEMPT_RT
// enabled kernels, by e.g.:
//  - holding a spinlock/rwlock
//  - soft interrupt context
//  - regular interrupt handlers
//
// On PREEMPT_RT enabled kernels spinlock/rwlock held sections, soft
// interrupt context and regular interrupt handlers are preemptible and
// only prevent migration. preempt_disable_nested() ensures that preemption
// is disabled for cases which require CPU local serialization even on
// PREEMPT_RT. For non-PREEMPT_RT kernels this is a NOP.
//
// The use cases are code sequences which are not serialized by a
// particular lock instance, e.g.:
//  - seqcount write side critical sections where the seqcount is not
//    associated to a particular lock and therefore the automatic
//    protection mechanism does not work. This prevents a live lock
//    against a preempting high priority reader.
//  - RMW per CPU variable updates like vmstat.
//
// Macro to avoid header recursion hell vs. lockdep
#[inline(always)]
fn preempt_enable_nested() {
    if IS_ENABLED!() != 0 {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_57: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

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
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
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
struct futex_unlock_cs_ranges {
    cs_ranges: [futex_unlock_cs_range; 2],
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
struct __call_single_node {
    llist: llist_node,
    __slate_anon_1: __SlateRecord_smp_types_h_60,
    src: u16,
    dst: u16,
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
struct gendisk {}

#[repr(C)]
#[derive(Clone, Copy)]
struct plist_node {
    prio: i32,
    prio_list: list_head,
    node_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct uprobe {}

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

#[inline(always)]
fn queued_spin_is_locked(lock: *mut qspinlock) -> i32 {
    // Any !0 state indicates it is locked, even if _Q_LOCKED_VAL
    // isn't immediately observable.
    atomic_read(
        unsafe {
            core::ptr::addr_of_mut!((*lock).__slate_anon_0.val)
                as *const __SlateRecord_types_h_188
        },
    )
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

#[inline(always)]
fn spin_trylock(lock: *mut spinlock) -> i32 {
    unsafe { raw_spin_trylock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock)) }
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

#[inline(always)]
fn spin_unlock(lock: *mut spinlock) {
    unsafe {
        raw_spin_unlock!(core::ptr::addr_of_mut!((*lock).__slate_anon_0.rlock));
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
struct arch_tlbflush_unmap_batch {
    cpumask: cpumask,
    unmapped_pages: bool,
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
struct page_frag {
    page: *mut page,
    offset: u32,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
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
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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
struct seqcount {
    sequence: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_raw_spinlock {
    seqcount: seqcount,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seqcount_spinlock {
    seqcount: seqcount,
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
struct seqcount_rwlock {
    seqcount: seqcount,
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
struct seqcount_mutex {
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
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
    __slate_bits_0: __slate_bits::__SlateBits295U0,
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
struct mnt_idmap {}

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
    __slate_bits_0: __slate_bits::__SlateBits76U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits76U1,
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
    __slate_bits_2: __slate_bits::__SlateBits76U2,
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
#[inline(always)]
fn _cond_resched() -> i32 {
    let mut __v0: Option<unsafe extern "C" fn() -> i32>;
    __v0 = unsafe {
        core::mem::transmute::<*const (), Option<unsafe extern "C" fn() -> i32>>(
            __SCT__cond_resched as *const (),
        )
    };
    unsafe { __v0.unwrap()() }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__cond_resched_88: *mut () = core::ptr::addr_of_mut!(__SCK__cond_resched)
    as *mut ();

#[inline(always)]
fn need_resched() -> bool {
    unlikely!(tif_need_resched()) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_cache_time {
    runtime: u64,
    epoch: u64,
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
struct hlist_nulls_node {
    next: *mut hlist_nulls_node,
    pprev: *mut *mut hlist_nulls_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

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
struct key_type {}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

fn __seqcount_init(s: *mut seqcount, name: Option<&u8>, key: Option<&lock_class_key>) {
    // Make sure we are not reinitializing a held lock:
    lockdep_init_map!(
        name.map_or(core::ptr::null::<u8>(), |name| name as *const u8),
        key
            .map_or(
                core::ptr::null_mut::<lock_class_key>(),
                |key| (key as *const lock_class_key) as *mut lock_class_key,
            )
    );
    unsafe {
        (*s).sequence = 0;
    }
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

// SEQCNT_ZERO() - static initializer for seqcount_t
// @name: Name of the seqcount_t instance
// SEQCOUNT_LOCKNAME()	- Instantiate seqcount_LOCKNAME_t and helpers
// seqprop_LOCKNAME_*()	- Property accessors for seqcount_LOCKNAME_t
//
// @lockname:		"LOCKNAME" part of seqcount_LOCKNAME_t
// @locktype:		LOCKNAME canonical C data type
// @preemptible:	preemptibility of above locktype
// @lockbase:		prefix for associated lock/unlock
// 									 * Re-read the sequence counter since the (possibly			 * preempted) writer made progress.
// PREEMPT_RT relies on the above LOCK+UNLOCK
fn __seqprop_ptr(s: &seqcount) -> &seqcount {
    s
}

fn __seqprop_const_ptr(s: &seqcount) -> &seqcount {
    s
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

fn __seqprop_sequence(s: &seqcount) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_110() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word!() {
        unsafe { __compiletime_assert_111() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cred_h_147 {
    non_rcu: i32,
    rcu: callback_head,
}

fn __seqprop_preemptible(s: &seqcount) -> bool {
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct pidfs_attr {}

fn __seqprop_assert(s: &seqcount) {
    lockdep_assert_preemption_disabled!();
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
fn __seqprop_raw_spinlock_ptr(s: &seqcount_raw_spinlock) -> *mut seqcount {
    core::ptr::addr_of!((*s).seqcount) as *mut seqcount
}

#[inline(always)]
fn __seqprop_raw_spinlock_const_ptr(s: &seqcount_raw_spinlock) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_raw_spinlock_sequence(s: &seqcount_raw_spinlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_112() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word!() {
        unsafe { __compiletime_assert_113() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if false && unlikely__2!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_114() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word!() {
            unsafe { __compiletime_assert_115() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

#[inline(always)]
fn __seqprop_raw_spinlock_preemptible(s: &seqcount_raw_spinlock) -> bool {
    if IS_ENABLED!() == 0 {
        return false;
    }
    false
}

#[inline(always)]
fn __seqprop_raw_spinlock_assert(s: &seqcount_raw_spinlock) {}

#[inline(always)]
fn __seqprop_spinlock_ptr(s: *mut seqcount_spinlock) -> *mut seqcount {
    unsafe { core::ptr::addr_of_mut!((*s).seqcount) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_struct {}

#[inline(always)]
fn __seqprop_spinlock_const_ptr(s: *const seqcount_spinlock) -> *const seqcount {
    unsafe { core::ptr::addr_of!((*s).seqcount) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

#[inline(always)]
fn __seqprop_spinlock_sequence(s: *const seqcount_spinlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_116() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*s).seqcount.sequence) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word!() {
        unsafe { __compiletime_assert_117() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if false && unlikely__2!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_118() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of!((*s).seqcount.sequence) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word!() {
            unsafe { __compiletime_assert_119() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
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

#[inline(always)]
fn __seqprop_spinlock_preemptible(s: *const seqcount_spinlock) -> bool {
    if IS_ENABLED!() == 0 {
        return false;
    }
    false
}

#[inline(always)]
fn __seqprop_spinlock_assert(s: *const seqcount_spinlock) {}

#[inline(always)]
fn __seqprop_rwlock_ptr(s: &seqcount_rwlock) -> *mut seqcount {
    core::ptr::addr_of!((*s).seqcount) as *mut seqcount
}

#[inline(always)]
fn __seqprop_rwlock_const_ptr(s: &seqcount_rwlock) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_rwlock_sequence(s: &seqcount_rwlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_120() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word!() {
        unsafe { __compiletime_assert_121() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if false && unlikely__2!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_122() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word!() {
            unsafe { __compiletime_assert_123() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

#[inline(always)]
fn __seqprop_rwlock_preemptible(s: &seqcount_rwlock) -> bool {
    if IS_ENABLED!() == 0 {
        return false;
    }
    false
}

#[inline(always)]
fn __seqprop_rwlock_assert(s: &seqcount_rwlock) {}

#[inline(always)]
fn __seqprop_mutex_ptr(s: &seqcount_mutex) -> *mut seqcount {
    core::ptr::addr_of!((*s).seqcount) as *mut seqcount
}

#[inline(always)]
fn __seqprop_mutex_const_ptr(s: &seqcount_mutex) -> *const seqcount {
    core::ptr::addr_of!((*s).seqcount) as *const seqcount
}

#[inline(always)]
fn __seqprop_mutex_sequence(s: &seqcount_mutex) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_124() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = unsafe {
        core::ptr::read_volatile(
            (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
        )
    };
    let ___p1: u32 = __v1;
    if !__native_word!() {
        unsafe { __compiletime_assert_125() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    __v0 = ___p1;
    let mut seq: u32 = __v0;
    if IS_ENABLED!() == 0 {
        return seq;
    }
    if true && unlikely__2!(seq & 1) != 0 {
        let mut __v2: u32;
        let mut __v3: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_126() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                (core::ptr::addr_of!((*s).seqcount.sequence) as *const u32) as *const u32,
            )
        };
        let ___p1: u32 = __v3;
        if !__native_word!() {
            unsafe { __compiletime_assert_127() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v2 = ___p1;
        seq = __v2;
    }
    seq
}

#[inline(always)]
fn __seqprop_mutex_preemptible(s: &seqcount_mutex) -> bool {
    if IS_ENABLED!() == 0 {
        return true;
    }
    false
}

#[inline(always)]
fn __seqprop_mutex_assert(s: &seqcount_mutex) {}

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
fn do___read_seqcount_retry(s: *const seqcount, start: u32) -> i32 {
    kcsan_atomic_next(0i32);
    let mut __v0: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_128() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(core::ptr::addr_of!((*s).sequence) as *const u32)
    };
    ((__v0 != start) as i64) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
}

fn do_read_seqcount_retry(s: *const seqcount, start: u32) -> i32 {
    kcsan_rmb!();
    kcsan_rmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    do___read_seqcount_retry(s, start)
}

// raw_write_seqcount_begin() - start a seqcount_t write section w/o lockdep
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Context: check write_seqcount_begin()
fn do_raw_write_seqcount_begin(s: *mut seqcount) {
    kcsan_nestable_atomic_begin();
    unsafe {
        (*s).sequence = (*s).sequence.wrapping_add(1);
    }
    kcsan_wmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
}

// raw_write_seqcount_end() - end a seqcount_t write section w/o lockdep
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Context: check write_seqcount_end()
fn do_raw_write_seqcount_end(s: *mut seqcount) {
    kcsan_wmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
        (*s).sequence = (*s).sequence.wrapping_add(1);
    }
    kcsan_nestable_atomic_end();
}

// write_seqcount_begin_nested() - start a seqcount_t write section with
//                                 custom lockdep nesting level
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
// @subclass: lockdep nesting level
//
// See Documentation/locking/lockdep-design.rst
// Context: check write_seqcount_begin()
fn do_write_seqcount_begin_nested(s: *mut seqcount, subclass: i32) {
    seqcount_acquire!();
    do_raw_write_seqcount_begin(s);
}

// write_seqcount_begin() - start a seqcount_t write side critical section
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Context: sequence counter write side sections must be serialized and
// non-preemptible. Preemption will be automatically disabled if and
// only if the seqcount write serialization lock is associated, and
// preemptible.  If readers can be invoked from hardirq or softirq
// context, interrupts or bottom halves must be respectively disabled.
fn do_write_seqcount_begin(s: *mut seqcount) {
    do_write_seqcount_begin_nested(s, 0i32);
}

// write_seqcount_end() - end a seqcount_t write side critical section
// @s: Pointer to seqcount_t or any of the seqcount_LOCKNAME_t variants
//
// Context: Preemption will be automatically re-enabled if and only if
// the seqcount write serialization lock is associated, and preemptible.
fn do_write_seqcount_end(s: *mut seqcount) {
    seqcount_release!();
    do_raw_write_seqcount_end(s);
}

fn do_write_seqcount_invalidate(s: *mut seqcount) {
    kcsan_wmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    kcsan_nestable_atomic_begin();
    unsafe {
        (*s).sequence = (*s).sequence.wrapping_add(2);
    }
    kcsan_nestable_atomic_end();
}

// seqlock_init() - dynamic initializer for seqlock_t
// @sl: Pointer to the seqlock_t instance
// DEFINE_SEQLOCK(sl) - Define a statically allocated seqlock_t
// @sl: Name of the seqlock_t instance
fn read_seqbegin(sl: *const seqlock) -> u32 {
    let mut __v0: u32;
    let mut __v1: u32;
    let mut __seq: u32 = 0;
    loop {
        let __v2: u32 = unsafe {
            seqprop_sequence__2!(core::ptr::addr_of!((*sl).seqcount))
        };
        __seq = __v2;
        if ((__v2 & 1 != 0) as i64) == 0 {
            break;
        }
        cpu_relax();
    }
    kcsan_atomic_next(1000i32);
    __v1 = __seq;
    __v0 = __v1;
    __v0
}

fn read_seqretry(sl: *const seqlock, start: u32) -> u32 {
    unsafe { read_seqcount_retry__2!(core::ptr::addr_of!((*sl).seqcount), start) as u32 }
}

fn write_seqlock(sl: *mut seqlock) {
    spin_lock(unsafe { core::ptr::addr_of_mut!((*sl).lock) });
    do_write_seqcount_begin(unsafe { core::ptr::addr_of_mut!((*sl).seqcount.seqcount) });
}

fn write_sequnlock(sl: *mut seqlock) {
    do_write_seqcount_end(unsafe { core::ptr::addr_of_mut!((*sl).seqcount.seqcount) });
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*sl).lock) });
}

fn read_seqlock_excl(sl: *mut seqlock) {
    spin_lock(unsafe { core::ptr::addr_of_mut!((*sl).lock) });
}

fn read_sequnlock_excl(sl: *mut seqlock) {
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*sl).lock) });
}

// read_seqlock_excl_irqsave() - start a non-interruptible seqlock_t
// 				 locking reader section
// @lock:  Pointer to seqlock_t
// @flags: Stack-allocated storage for saving caller's local interrupt
//         state, to be passed to read_sequnlock_excl_irqrestore().
//
// _irqsave variant of read_seqlock_excl(). Use this only if the seqlock_t
// write side section, *or other read sections*, can be invoked from a
// hardirq context.
fn read_seqbegin_or_lock(lock: *mut seqlock, seq: *mut i32) {
    if (unsafe { *seq }) & 1 == 0 {
        unsafe {
            *seq = read_seqbegin(lock as *const seqlock) as i32;
        }
    } else {
        read_seqlock_excl(lock);
    } // Even
    // Odd
}

fn need_seqretry(lock: *mut seqlock, seq: i32) -> i32 {
    (seq & 1 == 0 && read_seqretry(lock as *const seqlock, seq as u32) != 0) as i32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct export_operations {}

fn done_seqretry(lock: *mut seqlock, seq: i32) {
    if seq & 1 != 0 {
        read_sequnlock_excl(lock);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kstatfs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mtd_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct super_dev {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
}

fn rcu_read_lock_held() -> i32 {
    1
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fserror_event {}

// Dependency order vs. p above.
// Dependency order vs. p above.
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
#[inline(always)]
fn rcu_read_lock() {
    unsafe { __rcu_read_lock() };
    __acquire_shared!();
    rcu_lock_acquire!();
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
}

fn rcu_read_unlock() {
    RCU_LOCKDEP_WARN!(!unsafe { rcu_is_watching() });
    rcu_lock_release!(); // Keep acq info for rls diags.
    __release_shared!();
    unsafe { __rcu_read_unlock() };
}

// kfree_rcu() - kfree an object after a grace period.
// @ptr: pointer to kfree for double-argument invocations.
// @rhf: the name of the struct rcu_head within the type of @ptr.
//
// Many rcu callbacks functions just call kfree() on the base structure.
// These functions are trivial, but their size adds up, and furthermore
// when they are used in a kernel module, that module must invoke the
// high-latency rcu_barrier() function at module-unload time.
//
// The kfree_rcu() function handles this issue. In order to have a universal
// callback function handling different offsets of rcu_head, the callback needs
// to determine the starting address of the freed object, which can be a large
// kmalloc or vmalloc allocation. To allow simply aligning the pointer down to
// page boundary for those, only offsets up to 4095 bytes can be accommodated.
// If the offset is larger than 4095 bytes, a compile-time error will
// be generated in kvfree_rcu_arg_2(). If this error is triggered, you can
// either fall back to use of call_rcu() or rearrange the structure to
// position the rcu_head structure into the first 4096 bytes.
//
// The object to be freed can be allocated either by kmalloc(),
// kmalloc_nolock(), or kmem_cache_alloc().
//
// Note that the allowable offset might decrease in the future.
//
// The BUILD_BUG_ON check must not involve any function calls, hence the
// checks are done in macros here.
// The BUILD_BUG_ON() makes sure the rcu_head offset can be handled. See the
// comment of kfree_rcu() for details.
static class_rcu_is_conditional: bool = false;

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
struct __SlateRecord_rcupdate_h_1216 {
    lock: *mut (),
}

#[inline(always)]
fn class_rcu_destructor(_T: *mut __SlateRecord_rcupdate_h_1216) {
    rcu_read_unlock();
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_dcache_h_50 {
    __slate_anon_0: __SlateRecord_dcache_h_51,
    hash_len: u64,
}

impl __SlateRecord_dcache_h_50 {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_dcache_h_51::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_dcache_h_51 {
    hash: u32,
    len: u32,
}

impl __SlateRecord_dcache_h_51 {
    const ZERO: Self = Self {
        hash: 0u32,
        len: 0u32,
    };
}

#[inline(always)]
fn class_rcu_lock_ptr(_T: &__SlateRecord_rcupdate_h_1216) -> *mut () {
    let mut _ptr: *mut () = unsafe {
        (*(core::ptr::addr_of!((*_T).lock) as *mut *mut ()) as u64) as *mut ()
    };
    if IS_ERR(_ptr as *const ()) {
        _ptr = core::ptr::null_mut::<()>();
    }
    _ptr
}

#[inline(always)]
fn class_rcu_constructor() -> __SlateRecord_rcupdate_h_1216 {
    let mut _t: __SlateRecord_rcupdate_h_1216 = __SlateRecord_rcupdate_h_1216 {
        lock: 1i32 as *mut (),
    };
    let _T: *mut __SlateRecord_rcupdate_h_1216 = core::ptr::addr_of_mut!(_t);
    rcu_read_lock();
    return _t;
}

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
                "156: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 156b - ., 3; .popsection\n# {0}",
                const 156i32,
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
                "157: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 157b - ., 4; .popsection\n# {0}",
                const 157i32,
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
struct request_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct swait_queue_head {
    lock: raw_spinlock,
    task_list: list_head,
}

impl swait_queue_head {
    const ZERO: Self = Self {
        lock: raw_spinlock::ZERO,
        task_list: list_head::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct completion {
    done: u32,
    wait: swait_queue_head,
}

impl completion {
    const ZERO: Self = Self {
        done: 0u32,
        wait: swait_queue_head::ZERO,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct swap_info_struct {}

fn mem_alloc_profiling_enabled() -> bool {
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_parameter_spec {}

#[repr(C)]
#[derive(Clone, Copy)]
struct file_kattr {}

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
struct delayed_work {
    work: work_struct,
    timer: timer_list,
    wq: *mut workqueue_struct,
    cpu: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_work {
    work: work_struct,
    rcu: callback_head,
    wq: *mut workqueue_struct,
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
struct io_uring_cmd {}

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
struct arch_uprobe {
    __slate_anon_0: __SlateRecord_uprobes_h_31,
    ops: *const uprobe_xol_ops,
    __slate_anon_2: __SlateRecord_uprobes_h_38,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct arch_uprobe_task {
    saved_scratch_register: u64,
    saved_trap_nr: u32,
    saved_tf: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobes_state {
    xol_area: *mut xol_area,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sock {}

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
struct uts_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ipc_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits425U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct time_namespace {}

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
struct proc_ns_operations {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_ns_common_types_h_112 {
    __ns_ref: refcount_struct,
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
union __SlateRecord_fsnotify_backend_h_570 {
    obj: *mut (),
    destroy_next: *mut fsnotify_mark_connector,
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
struct percpu_ref_data {
    count: __SlateRecord_types_h_195,
    release: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    confirm_switch: Option<unsafe extern "C" fn(*mut percpu_ref)>,
    __slate_bits_0: __slate_bits::__SlateBits456U0,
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
struct folio_queue {}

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

#[inline(always)]
fn bit_spin_lock(bitnum: i32, addr: *mut u64) {
    // Assuming the lock is uncontended, this never enters
    // the body of the outer loop. If it is contended, then
    // within the inner loop a non-atomic test is used to
    // busywait with less bus contention for a good time to
    // attempt to acquire the lock bit.
    preempt_count_inc!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    while unlikely!(test_and_set_bit_lock(bitnum as i64, addr)) != 0 {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
        loop {
            cpu_relax();
            if (if (unsafe {
                __slate_intrinsic_a39e427d3b6c2df4(bitnum)
                    && __slate_intrinsic_1cfe0293d0a2af8d((addr as u64) != 0)
            }) && (addr as u64) != 0
                && unsafe { __slate_intrinsic_f217c4720f04f6db(*(addr as *const u64)) } {
                const_test_bit(bitnum as u64, addr as *const u64) as i32
            } else {
                _test_bit(bitnum as u64, addr as *const u64) as i32
            }) == 0 {
                break;
            }
        }
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
    __acquire!();
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_214: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[inline(always)]
fn __bit_spin_unlock(bitnum: i32, addr: *mut u64) {
    __clear_bit_unlock(bitnum as i64, addr);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if unlikely!(preempt_count_dec_and_test!()) != 0 {
        unsafe {
            core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
        }
    }
    __release!();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_217: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

fn bit_spin_is_locked(bitnum: i32, addr: *mut u64) -> i32 {
    test_bit__4!(bitnum, addr)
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
struct module_param_attrs {}

fn __hash_32_generic(val: u32) -> u32 {
    val.wrapping_mul(GOLDEN_RATIO_32 as u32)
}

fn hash_32(val: u32, bits: u32) -> u32 {
    // High bits are more random, so use them.
    __hash_32_generic(val) >> 32u32.wrapping_sub(bits)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache_args {
    align: u32,
    useroffset: u32,
    usersize: u32,
    freeptr_offset: u32,
    use_freeptr_offset: bool,
    ctor: Option<unsafe extern "C" fn(*mut ())>,
    sheaf_capacity: u32,
}

// To whitelist a single field for copying to/from usercopy, use this
// macro instead for KMEM_CACHE() above.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_slab_h_532 {}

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
            unsafe { __compiletime_assert_257() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "258: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 258b - ., 3; .popsection\n# {0}",
                const 258i32,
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
// __alloc_flex - Allocate an object that has a trailing flexible array
// @KMALLOC: kmalloc wrapper function to use for allocation.
// @GFP: GFP flags for the allocation.
// @TYPE: type of structure to allocate space for.
// @FAM: The name of the flexible array member of @TYPE structure.
// @COUNT: how many @FAM elements to allocate space for.
//
// Returns: Newly allocated pointer to @TYPE with @COUNT-many trailing
// @FAM elements, or NULL on failure or if @COUNT cannot be represented
// by the member of @TYPE that counts the @FAM elements (annotated via
// __counted_by()).
// kmalloc_flex - Allocate a single instance of the given flexible structure
// @VAR_OR_TYPE: Variable or type to allocate (with its flex array).
// @FAM: The name of the flexible array member of the structure.
// @COUNT: How many flexible array member elements are desired.
// @...: optional GFP flags for the allocation (GFP_KERNEL when not specified).
//
// Returns: newly allocated pointer to @VAR_OR_TYPE on success, NULL on
// failure. If @FAM has been annotated with __counted_by(), the allocation
// will immediately fail if @COUNT is larger than what the type of the
// struct's counter variable can represent.
// All kzalloc aliases for kmalloc_(obj|objs|flex).
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_pm_qos {}

#[unsafe(link_section = ".text.slate_distinct.dcache.__runtime_fixup_ptr")]
extern "C" fn __runtime_fixup_ptr(r#where: *mut (), val: u64) {
    unsafe {
        *(r#where as *mut u64) = val;
    }
}

#[unsafe(link_section = ".text.slate_distinct.dcache.__runtime_fixup_shift")]
extern "C" fn __runtime_fixup_shift(r#where: *mut (), val: u64) {
    unsafe {
        *(r#where as *mut u8) = val as u8;
    }
}

fn runtime_const_fixup(
    r#fn: Option<unsafe extern "C" fn(*mut (), u64)>,
    val: u64,
    mut start: *mut i32,
    end: *mut i32,
) {
    while start < end {
        unsafe {
            r#fn
                .unwrap()(
                ((start as *mut ()) as *const u8).wrapping_offset(*start as isize)
                    as *mut (),
                val,
            )
        };
        start = start.wrapping_offset(1 as isize);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_capability_h_24 {
    val: u64,
}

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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ctl_dir {
    header: ctl_table_header,
    root: rb_root,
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
struct cgroup_taskset {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rhash_head {
    next: *mut rhash_head,
}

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
struct disk_stats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_holder_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct partition_meta_info {}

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
struct __SlateRecord_mount_h_14 {
    mounts: rb_root,
    mnt_last_node: *mut rb_node,
    mnt_first_node: *mut rb_node,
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
union __SlateRecord_mount_h_51 {
    mnt_node: rb_node,
    mnt_rcu: callback_head,
    mnt_llist: llist_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_mount_h_85 {
    mnt_mp_list: hlist_node,
    mnt_umount: hlist_node,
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
struct __SlateRecord_dcache_c_242 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_dcache_c_243 {}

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
    __slate_bits_0: __slate_bits::__SlateBits298U0,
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
    if !(__native_word__3!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_376() };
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
union __SlateRecord_dcache_c_1632 {
    found: i64,
    victim: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_dcache_c_1929_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_dcache_c_3512 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const _SLAB_PANIC: u32 = 8;

const _SLAB_RECLAIM_ACCOUNT: u32 = 14;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const HRTIMER_MODE_ABS: u32 = 0;

const LRU_REMOVED: u32 = 0;

const LRU_ROTATE: u32 = 2;

const LRU_SKIP: u32 = 3;

const DENTRY_D_LOCK_NESTED: u32 = 1;

const DCACHE_OP_HASH: u32 = 1;

const DCACHE_OP_COMPARE: u32 = 2;

const DCACHE_OP_REVALIDATE: u32 = 4;

const DCACHE_OP_DELETE: u32 = 8;

const DCACHE_OP_PRUNE: u32 = 16;

const DCACHE_DISCONNECTED: u32 = 32;

const DCACHE_REFERENCED: u32 = 64;

const DCACHE_DONTCACHE: u32 = 128;

const DCACHE_CANT_MOUNT: u32 = 256;

const DCACHE_LOOKUP_WAITERS: u32 = 512;

const DCACHE_SHRINK_LIST: u32 = 1024;

const DCACHE_OP_WEAK_REVALIDATE: u32 = 2048;

const DCACHE_FSNOTIFY_PARENT_WATCHED: u32 = 8192;

const DCACHE_DENTRY_KILLED: u32 = 16384;

const DCACHE_MOUNTED: u32 = 32768;

const DCACHE_NEED_AUTOMOUNT: u32 = 65536;

const DCACHE_LRU_LIST: u32 = 262144;

const DCACHE_ENTRY_TYPE: u32 = 3670016;

const DCACHE_MISS_TYPE: u32 = 0;

const DCACHE_DIRECTORY_TYPE: u32 = 1048576;

const DCACHE_AUTODIR_TYPE: u32 = 1572864;

const DCACHE_REGULAR_TYPE: u32 = 2097152;

const DCACHE_SPECIAL_TYPE: u32 = 2621440;

const DCACHE_SYMLINK_TYPE: u32 = 3145728;

const DCACHE_OP_REAL: u32 = 8388608;

const DCACHE_PAR_LOOKUP: u32 = 16777216;

const DCACHE_DENTRY_CURSOR: u32 = 33554432;

const DCACHE_NORCU: u32 = 67108864;

const DCACHE_PERSISTENT: u32 = 134217728;

const MNT_SYNC_UMOUNT: u32 = 33554432;

const __I_NEW: u32 = 0;

const I_NEW: u32 = 1;

const I_DIRTY_SYNC: u32 = 16;

const I_DIRTY_DATASYNC: u32 = 32;

const I_DIRTY_PAGES: u32 = 64;

const I_FREEING: u32 = 256;

const I_CREATING: u32 = 32768;

const I_DONTCACHE: u32 = 65536;

const FSNOTIFY_EVENT_INODE: u32 = 3;

const D_WALK_CONTINUE: u32 = 0;

const D_WALK_QUIT: u32 = 1;

const D_WALK_NORETRY: u32 = 2;

const D_WALK_SKIP: u32 = 3;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(C, align(64))]
struct __SlateAlign64<T>(T);

unsafe impl<T> Sync for __SlateAlign64<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits295U0 {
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
    pub struct __SlateBits580U0 {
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
    pub struct __SlateBits456U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits759U0 {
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
    pub struct __SlateBits756U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits759U1 {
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
    pub struct __SlateBits759U2 {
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
    pub struct __SlateBits759U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits672U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits623U0 {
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
    pub struct __SlateBits130U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits425U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits76U0 {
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
    pub struct __SlateBits76U1 {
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
    pub struct __SlateBits801U0 {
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
    pub struct __SlateBits298U0 {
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
    pub struct __SlateBits76U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits125U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits131U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}

impl __slate_bits::__SlateBits130U0 {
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

impl __slate_bits::__SlateBits125U0 {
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

fn list_lru_count(lru: *mut list_lru) -> u64 {
    let mut count: i64 = 0;
    let mut nid: i32 = 0;
    nid = unsafe { first_node!(node_states[2]) as i32 };
    while nid < 1i32 << 6i32 {
        count = (count as u64).wrapping_add(unsafe { list_lru_count_node(lru, nid) })
            as i64;
        nid = unsafe { next_node!(nid, node_states[2]) as i32 };
    }
    count as u64
}

fn list_lru_shrink_walk(
    lru: *mut list_lru,
    sc: *mut shrink_control,
    isolate: Option<unsafe extern "C" fn(*mut list_head, *mut list_lru_one, *mut ()) -> u32>,
    cb_arg: *mut (),
) -> u64 {
    unsafe {
        list_lru_walk_one(
            lru,
            (*sc).nid,
            (*sc).memcg,
            isolate,
            cb_arg,
            core::ptr::addr_of_mut!((*sc).nr_to_scan),
        )
    }
}

fn list_lru_walk(
    lru: *mut list_lru,
    isolate: Option<unsafe extern "C" fn(*mut list_head, *mut list_lru_one, *mut ()) -> u32>,
    cb_arg: *mut (),
    mut nr_to_walk: u64,
) -> u64 {
    let mut isolated: i64 = 0;
    let mut nid: i32 = 0;
    nid = unsafe { first_node!(node_states[2]) as i32 };
    while nid < 1i32 << 6i32 {
        isolated = (isolated as u64)
            .wrapping_add(
                unsafe {
                    list_lru_walk_node(
                        lru,
                        nid,
                        isolate,
                        cb_arg,
                        core::ptr::addr_of_mut!(nr_to_walk),
                    )
                },
            ) as i64;
        if nr_to_walk <= 0 {
            break;
        }
        nid = unsafe { next_node!(nid, node_states[2]) as i32 };
    }
    isolated as u64
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_bl_head {
    first: *mut hlist_bl_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hlist_bl_node {
    next: *mut hlist_bl_node,
    pprev: *mut *mut hlist_bl_node,
}

fn INIT_HLIST_BL_NODE(h: *mut hlist_bl_node) {
    unsafe {
        (*h).next = core::ptr::null_mut::<hlist_bl_node>();
        (*h).pprev = core::ptr::null_mut::<*mut hlist_bl_node>();
    }
}

fn hlist_bl_unhashed(h: *const hlist_bl_node) -> bool {
    ::slate_support::opaque_is_null(unsafe { (*h).pprev })
}

fn hlist_bl_first(h: *mut hlist_bl_head) -> *mut hlist_bl_node {
    ((unsafe { (*h).first as u64 }) & !LIST_BL_LOCKMASK) as *mut hlist_bl_node
}

fn hlist_bl_set_first(h: *mut hlist_bl_head, n: *mut hlist_bl_node) {
    unsafe {
        (*h).first = ((n as u64) | LIST_BL_LOCKMASK) as *mut hlist_bl_node;
    }
}

fn hlist_bl_add_head(n: *mut hlist_bl_node, h: *mut hlist_bl_head) {
    let first: *mut hlist_bl_node = hlist_bl_first(h);
    unsafe {
        (*n).next = first;
    }
    if !::slate_support::opaque_is_null(first) {
        unsafe {
            (*first).pprev = core::ptr::addr_of_mut!((*n).next);
        }
    }
    unsafe {
        (*n).pprev = core::ptr::addr_of_mut!((*h).first);
    }
    hlist_bl_set_first(h, n);
}

fn __hlist_bl_del(n: *mut hlist_bl_node) {
    let next: *mut hlist_bl_node = unsafe { (*n).next };
    let pprev: *mut *mut hlist_bl_node = unsafe { (*n).pprev };
    // pprev may be `first`, so be careful not to lose the lock bit
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_400() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__15!(
            *pprev,
            ((next as u64) | (*pprev as u64) & LIST_BL_LOCKMASK) as *mut hlist_bl_node
        );
    }
    if !::slate_support::opaque_is_null(next) {
        unsafe {
            (*next).pprev = pprev;
        }
    }
}

fn hlist_bl_lock(b: *mut hlist_bl_head) {
    bit_spin_lock(0i32, b as *mut u64);
}

fn hlist_bl_unlock(b: *mut hlist_bl_head) {
    __bit_spin_unlock(0i32, b as *mut u64);
}

fn hlist_bl_is_locked(b: *mut hlist_bl_head) -> bool {
    bit_spin_is_locked(0i32, b as *mut u64) != 0
}

// hlist_bl_for_each_entry	- iterate over list of given type
// @tpos:	the type * to use as a loop cursor.
// @pos:	the &struct hlist_node to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_node within the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_uuid_h_19 {
    b: [u8; 16],
}

// The length of a UUID string ("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
// not including trailing NUL.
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
fn hlist_bl_set_first_rcu(h: *mut hlist_bl_head, n: *mut hlist_bl_node) {
    let _r_a_p__v: u64 = (((n as u64) | 1) as *mut hlist_bl_node) as u64;
    if false && _r_a_p__v == 0 {
        if !(__native_word__21!()
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_408() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__15!(
                *core::ptr::addr_of_mut!((*h).first),
                _r_a_p__v as *mut hlist_bl_node
            );
        }
    } else {
        kcsan_release!();
        if !__native_word__21!() {
            unsafe { __compiletime_assert_409() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if !(__native_word__21!()
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_410() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            __WRITE_ONCE__15!(
                *core::ptr::addr_of_mut!((*h).first),
                RCU_INITIALIZER!(_r_a_p__v as *mut hlist_bl_node)
            );
        }
    }
}

fn hlist_bl_add_head_rcu(n: *mut hlist_bl_node, h: *mut hlist_bl_head) {
    let mut first: *mut hlist_bl_node = core::ptr::null_mut();
    // don't need hlist_bl_first_rcu* because we're under lock
    first = hlist_bl_first(h);
    unsafe {
        (*n).next = first;
    }
    if !::slate_support::opaque_is_null(first) {
        unsafe {
            (*first).pprev = core::ptr::addr_of_mut!((*n).next);
        }
    }
    unsafe {
        (*n).pprev = core::ptr::addr_of_mut!((*h).first);
    }
    // need _rcu because we can have concurrent lock free readers
    hlist_bl_set_first_rcu(h, n);
}

// hlist_bl_for_each_entry_rcu - iterate over rcu list of given type
// @tpos:	the type * to use as a loop cursor.
// @pos:	the &struct hlist_bl_node to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the hlist_bl_node within the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct lockref {
    __slate_anon_0: __SlateRecord_lockref_h_26,
}

fn lockref_init(lockref: *mut lockref) {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    spinlock_check(
        unsafe { core::ptr::addr_of_mut!((*lockref).__slate_anon_0.__slate_anon_1.lock) },
    );
    unsafe {
        *core::ptr::addr_of_mut!((*lockref).__slate_anon_0.__slate_anon_1.lock) = *{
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
        (*lockref).__slate_anon_0.__slate_anon_1.count = 1;
    }
}

fn lockref_is_dead(l: *const lockref) -> bool {
    let mut __v0: i32;
    if !(__native_word__13!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_411() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*l).__slate_anon_0.__slate_anon_1.count) as *const i32,
        )
    };
    __v0 == __LOCKREF_DEAD_VAL!()
}

fn lockref_is_dead_or_zero(l: *const lockref) -> bool {
    let mut __v0: i32;
    if !(__native_word__13!()
        || ((const { core::mem::size_of::<i32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_412() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*l).__slate_anon_0.__slate_anon_1.count) as *const i32,
        )
    };
    let count: i32 = __v0;
    count == __LOCKREF_DEAD_VAL!() || count == 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qstr {
    __slate_anon_0: __SlateRecord_dcache_h_50,
    name: *const u8,
}

impl qstr {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_dcache_h_50::ZERO,
        name: core::ptr::null(),
    };
}

#[unsafe(no_mangle)]
static empty_name: __SlateConst<qstr> = __SlateConst(
    qstr {
        __slate_anon_0: {
            let mut __t0: __SlateRecord_dcache_h_50 = unsafe { core::mem::zeroed() };
            __t0.__slate_anon_0 = __SlateRecord_dcache_h_51 {
                len: 0u32,
                ..__SlateRecord_dcache_h_51::ZERO
            };
            __t0
        },
        name: c"".as_ptr() as *const u8,
    },
);

#[unsafe(no_mangle)]
static slash_name: __SlateConst<qstr> = __SlateConst(
    qstr {
        __slate_anon_0: {
            let mut __t0: __SlateRecord_dcache_h_50 = unsafe { core::mem::zeroed() };
            __t0.__slate_anon_0 = __SlateRecord_dcache_h_51 {
                len: 1u32,
                ..__SlateRecord_dcache_h_51::ZERO
            };
            __t0
        },
        name: c"/".as_ptr() as *const u8,
    },
);

#[unsafe(no_mangle)]
static dotdot_name: __SlateConst<qstr> = __SlateConst(
    qstr {
        __slate_anon_0: {
            let mut __t0: __SlateRecord_dcache_h_50 = unsafe { core::mem::zeroed() };
            __t0.__slate_anon_0 = __SlateRecord_dcache_h_51 {
                len: 2u32,
                ..__SlateRecord_dcache_h_51::ZERO
            };
            __t0
        },
        name: c"..".as_ptr() as *const u8,
    },
);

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

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_alloc_parallel")]
extern "C" fn d_alloc_parallel(parent: *mut dentry, name: *const qstr) -> *mut dentry {
    let hash: u32 = unsafe { (*name).__slate_anon_0.__slate_anon_0.hash };
    let b: *mut hlist_bl_head = in_lookup_hash(parent as *const dentry, hash);
    let mut node: *mut hlist_bl_node = core::ptr::null_mut();
    let new: *mut dentry = __d_alloc(unsafe { (*parent).d_sb }, name);
    let mut dentry: *mut dentry = core::ptr::null_mut();
    let mut seq: u32 = 0;
    let mut r_seq: u32 = 0;
    let mut d_seq: u32 = 0;
    if unlikely!(new.is_null()) != 0 {
        return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut dentry;
    }
    unsafe {
        (*new).d_flags |= DCACHE_PAR_LOOKUP;
    }
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    unsafe {
        (*new).d_parent = dget_dlock(parent);
    }
    unsafe {
        hlist_add_head(
            core::ptr::addr_of_mut!((*new).d_sib),
            core::ptr::addr_of_mut!((*parent).d_children),
        )
    };
    if (unsafe { (*parent).d_flags }) & DCACHE_DISCONNECTED != 0 {
        unsafe {
            (*new).d_flags |= DCACHE_DISCONNECTED;
        }
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    '__slate_break_2: loop {
        let mut __v0: u32;
        let mut __v1: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_756() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v1 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*(*parent).d_inode).__slate_anon_47.i_dir_seq)
                    as *const u32,
            )
        };
        let ___p1: u32 = __v1;
        if !__native_word!() {
            unsafe { __compiletime_assert_757() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        __v0 = ___p1;
        seq = __v0;
        r_seq = read_seqbegin(
            unsafe { core::ptr::addr_of_mut!(rename_lock.0) as *const seqlock },
        );
        rcu_read_lock();
        dentry = __d_lookup_rcu(
            parent as *const dentry,
            name,
            core::ptr::addr_of_mut!(d_seq),
        );
        if unlikely__3!(dentry) != 0 {
            if !unsafe {
                lockref_get_not_dead(core::ptr::addr_of_mut!((*dentry).d_lockref))
            } {
                rcu_read_unlock();
                continue '__slate_break_2;
            }
            rcu_read_unlock();
            if (unsafe {
                read_seqcount_retry!(core::ptr::addr_of_mut!((*dentry).d_seq), d_seq)
            }) != 0 {
                dput(dentry);
                continue '__slate_break_2;
            }
            dput(new);
            return dentry;
        }
        rcu_read_unlock();
        if unlikely__2!(
            read_seqretry(
                unsafe { core::ptr::addr_of_mut!(rename_lock.0) as *const seqlock },
                r_seq,
            )
        ) != 0 {
            continue '__slate_break_2;
        }
        if unlikely__2!(seq & 1) != 0 {
            continue '__slate_break_2;
        }
        hlist_bl_lock(b);
        let mut __v3: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_758() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v3 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*(*parent).d_inode).__slate_anon_47.i_dir_seq)
                    as *const u32,
            )
        };
        if ((__v3 != seq) as i64) != 0 {
            hlist_bl_unlock(b);
            continue '__slate_break_2;
        }
        // No changes for the parent since the beginning of d_lookup().
        // Since all removals from the chain happen with hlist_bl_lock(),
        // any potential in-lookup matches are going to stay here until
        // we unlock the chain.  All fields are stable in everything
        // we encounter.
        '__slate_break_4: {
            node = hlist_bl_first(b);
            loop {
                let __v6: bool = if !::slate_support::opaque_is_null(node) {
                    let mut __v7: i32;
                    dentry = hlist_bl_entry__3!(node);
                    __v7 = 1;
                    __v7 != 0
                } else {
                    false
                };
                if !__v6 {
                    break;
                }
                if (unsafe {
                    (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash
                }) == hash {
                    if (unsafe { (*dentry).d_parent }) == parent {
                        if d_same_name(
                            dentry as *const dentry,
                            parent as *const dentry,
                            name,
                        ) {
                            rcu_read_lock();
                            hlist_bl_unlock(b);
                            spin_lock(
                                unsafe {
                                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                },
                            );
                            rcu_read_unlock();
                            // now we can try to grab a reference
                            if unlikely!(
                                lockref_is_dead(
                                    unsafe {
                                        core::ptr::addr_of_mut!((*dentry).d_lockref)
                                            as *const lockref
                                    },
                                )
                            ) != 0 {
                                spin_unlock(
                                    unsafe {
                                        core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                    },
                                );
                                continue '__slate_break_2;
                            }
                            // somebody is likely to be still doing lookup for it;
                            // pin it and wait for them to finish
                            dget_dlock(dentry);
                            d_wait_lookup(dentry);
                            // it's not in-lookup anymore; in principle we should repeat
                            // everything from dcache lookup, but it's likely to be what
                            // d_lookup() would've found anyway.  If it is, just return it;
                            // otherwise we really have to repeat the whole thing.
                            if unlikely!(
                                (unsafe {
                                    (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash
                                }) != hash
                            ) != 0 {
                                break '__slate_break_4;
                            }
                            if unlikely!((unsafe { (*dentry).d_parent }) != parent)
                                != 0 {
                                break '__slate_break_4;
                            }
                            if unlikely__2!(d_unhashed(dentry as *const dentry)) != 0 {
                                break '__slate_break_4;
                            }
                            if unlikely!(
                                !d_same_name(
                                    dentry as *const dentry,
                                    parent as *const dentry,
                                    name,
                                )
                            ) != 0 {
                                break '__slate_break_4;
                            }
                            // OK, it *is* a hashed match; return it
                            spin_unlock(
                                unsafe {
                                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                },
                            );
                            dput(new);
                            return dentry;
                        }
                    }
                }
                node = unsafe { (*node).next };
            }
            hlist_bl_add_head(
                unsafe {
                    core::ptr::addr_of_mut!((*new).__slate_anon_15.d_in_lookup_hash)
                },
                b,
            );
            hlist_bl_unlock(b);
            return new;
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        dput(dentry);
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_parent_ino")]
extern "C" fn d_parent_ino(dentry: *mut dentry) -> u64 {
    let mut parent: *mut dentry = core::ptr::null_mut();
    let mut iparent: *mut inode = core::ptr::null_mut();
    let mut seq: u32 = 0;
    let mut ret: u64 = 0;
    {
        let mut scope: __SlateRecord_rcupdate_h_1216 = class_rcu_constructor();
        let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(scope) as *mut _;
        let __slate_cleanup_0 = ::slate_support::Guard(
            &mut || class_rcu_destructor(__slate_cleanup_ptr_0 as *mut _),
        );
        while !::slate_support::opaque_is_null(class_rcu_lock_ptr(&scope))
            || !__is_cond_ptr!() {
            if false {
                break;
            } else {
                seq = unsafe {
                    raw_seqcount_begin!(core::ptr::addr_of_mut!((*dentry).d_seq))
                };
                let mut __v4: *mut dentry;
                if !(__native_word__29!()
                    || ((const { core::mem::size_of::<*mut dentry>() }) as u64)
                        == ((const { core::mem::size_of::<i64>() }) as u64)) {
                    unsafe { __compiletime_assert_798() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                __v4 = unsafe {
                    core::ptr::read_volatile(
                        core::ptr::addr_of_mut!((*dentry).d_parent) as *const *mut dentry,
                    )
                };
                parent = __v4;
                iparent = d_inode_rcu(parent as *const dentry);
                if likely__3!(iparent) != 0 {
                    ret = unsafe { (*iparent).i_ino };
                    if (unsafe {
                        read_seqcount_retry!(
                            core::ptr::addr_of_mut!((*dentry).d_seq),
                            seq
                        )
                    }) == 0 {
                        return ret;
                    }
                }
            }
            break;
        }
    }
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    ret = unsafe { (*(*(*dentry).d_parent).d_inode).i_ino };
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    ret
}

fn dget_dlock(dentry: *mut dentry) -> *mut dentry {
    unsafe {
        (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count = (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count
            .wrapping_add(1);
    }
    dentry
}

fn dget(dentry: *mut dentry) -> *mut dentry {
    if !::slate_support::opaque_is_null(dentry) {
        unsafe { lockref_get(core::ptr::addr_of_mut!((*dentry).d_lockref)) };
    }
    dentry
}

fn dget_alias_ilocked(dentry: *mut dentry) -> bool {
    let mut __v0: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_413() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*dentry).d_flags) as *const u32,
        )
    };
    if ((__v0 & DCACHE_NORCU == 0) as i64) != 0 {
        unsafe { lockref_get(core::ptr::addr_of_mut!((*dentry).d_lockref)) };
        return true;
    }
    // NORCU dentries with zero refcount MUST NOT be grabbed
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    if (unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) > 0 {
        dget_dlock(dentry);
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        return true;
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    false
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.dget_parent")]
extern "C" fn dget_parent(dentry: *mut dentry) -> *mut dentry {
    let mut gotref: i32 = 0;
    let mut ret: *mut dentry = core::ptr::null_mut();
    let mut seq: u32 = 0;
    // Do optimistic parent lookup without any
    // locking.
    rcu_read_lock();
    seq = unsafe { raw_seqcount_begin!(core::ptr::addr_of_mut!((*dentry).d_seq)) };
    let mut __v2: *mut dentry;
    if !(__native_word__29!()
        || ((const { core::mem::size_of::<*mut dentry>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_699() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*dentry).d_parent) as *const *mut dentry,
        )
    };
    ret = __v2;
    gotref = unsafe {
        lockref_get_not_zero(core::ptr::addr_of_mut!((*ret).d_lockref)) as i32
    };
    rcu_read_unlock();
    if likely__2!(gotref) != 0 {
        if (unsafe {
            read_seqcount_retry!(core::ptr::addr_of_mut!((*dentry).d_seq), seq)
        }) == 0 {
            return ret;
        }
        dput(ret);
    }
    loop {
        rcu_read_lock();
        // Don't need rcu_dereference because we re-check it was correct under
        // the lock.
        ret = unsafe { (*dentry).d_parent };
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*ret).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        if unlikely!(ret != unsafe { (*dentry).d_parent }) != 0 {
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*ret).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            rcu_read_unlock();
            continue;
        }
        break;
    }
    rcu_read_unlock();
    if unlikely!(
        !((unsafe { (*ret).d_lockref.__slate_anon_0.__slate_anon_1.count }) != 0)
    ) != 0 {
        unsafe {
            core::arch::asm!(
                "700: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 700b - ., 3; .popsection\n# {0}",
                const 700i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_dget_parent_4,
                sym __slate_asm_string_dget_parent_5,
                const 1130i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        (*ret).d_lockref.__slate_anon_0.__slate_anon_1.count = (*ret).d_lockref.__slate_anon_0.__slate_anon_1.count
            .wrapping_add(1);
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*ret).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    ret
}

fn d_unhashed(dentry: *const dentry) -> i32 {
    hlist_bl_unhashed(unsafe { core::ptr::addr_of!((*dentry).d_hash) }) as i32
}

fn d_unlinked(dentry: *const dentry) -> i32 {
    (d_unhashed(dentry) != 0 && !IS_ROOT__2!(dentry)) as i32
}

fn d_in_lookup(dentry: *const dentry) -> i32 {
    ((unsafe { (*dentry).d_flags }) & DCACHE_PAR_LOOKUP) as i32
}

fn d_lookup_done(dentry: *mut dentry) {
    if unlikely__2!(d_in_lookup(dentry as *const dentry)) != 0 {
        __d_lookup_unhash_wake(dentry);
    }
}

fn d_mountpoint(dentry: *const dentry) -> bool {
    (unsafe { (*dentry).d_flags }) & DCACHE_MOUNTED != 0
}

fn __d_entry_type(dentry: *const dentry) -> u32 {
    (unsafe { (*dentry).d_flags }) & DCACHE_ENTRY_TYPE
}

fn d_is_miss(dentry: *const dentry) -> bool {
    __d_entry_type(dentry) == DCACHE_MISS_TYPE
}

fn d_is_negative(dentry: *const dentry) -> bool {
    // TODO: check d_is_whiteout(dentry) also.
    d_is_miss(dentry)
}

fn d_really_is_positive(dentry: *const dentry) -> bool {
    !::slate_support::opaque_is_null(unsafe { (*dentry).d_inode })
}

fn d_inode_rcu(dentry: *const dentry) -> *mut inode {
    let mut __v0: *mut inode;
    if !(__native_word__54!()
        || ((const { core::mem::size_of::<*mut inode>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_414() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*dentry).d_inode) as *const *mut inode,
        )
    };
    __v0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct name_snapshot {
    name: qstr,
    inline_name: shortname_store,
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.take_dentry_name_snapshot")]
extern "C" fn take_dentry_name_snapshot(name: *mut name_snapshot, dentry: *mut dentry) {
    let mut seq: u32 = 0;
    let mut s: *const u8 = core::ptr::null();
    rcu_read_lock();
    loop {
        let mut __v0: u32;
        let mut __v1: u32;
        let mut __seq: u32 = 0;
        loop {
            let __v2: u32 = unsafe {
                seqprop_sequence!(core::ptr::addr_of_mut!((*dentry).d_seq))
            };
            __seq = __v2;
            if ((__v2 & 1 != 0) as i64) == 0 {
                break;
            }
            cpu_relax();
        }
        kcsan_atomic_next(1000i32);
        __v1 = __seq;
        __v0 = __v1;
        seq = __v0;
        let mut __v4: *const u8;
        if !(__native_word__34!()
            || ((const { core::mem::size_of::<*const u8>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_665() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v4 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of!((*dentry).__slate_anon_4.d_name.name)
                    as *const *const u8,
            )
        };
        s = __v4;
        unsafe {
            (*name).name.__slate_anon_0.hash_len = (*dentry).__slate_anon_4.d_name.__slate_anon_0.hash_len;
            (*name).name.name = (*name).inline_name.string.as_mut_ptr() as *const u8;
        }
        if likely!(
            s == unsafe { (*dentry).d_shortname.string.as_mut_ptr() as *const u8 }
        ) != 0 {
            unsafe {
                (*name).inline_name = (*dentry).d_shortname;
            }
        } else {
            let mut p: *mut external_name = core::ptr::null_mut();
            let mut __v5: *mut external_name;
            __v5 = unsafe {
                (((s as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__18!() as isize)) as *mut ())
                    as *mut external_name
            };
            p = __v5;
            // get a valid reference
            if unlikely!(
                !atomic_inc_not_zero(unsafe { core::ptr::addr_of_mut!((*p).count) })
            ) != 0 {
                continue;
            }
            unsafe {
                (*name).name.name = s;
            }
        }
        if (unsafe {
            read_seqcount_retry!(core::ptr::addr_of_mut!((*dentry).d_seq), seq)
        }) != 0 {
            release_dentry_name_snapshot(name);
            continue;
        }
        break;
    }
    rcu_read_unlock();
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.release_dentry_name_snapshot")]
extern "C" fn release_dentry_name_snapshot(name: *mut name_snapshot) {
    if (unsafe {
        unlikely!(
            (*name).name.name != ((*name).inline_name.string.as_mut_ptr() as *const u8)
        )
    }) != 0 {
        let mut p: *mut external_name = core::ptr::null_mut();
        let mut __v0: *mut external_name;
        __v0 = unsafe {
            ((((*name).name.name as *mut ()) as *const u8)
                .wrapping_offset(-(offsetof__18!() as isize)) as *mut ())
                as *mut external_name
        };
        p = __v0;
        if unlikely!(atomic_dec_and_test(unsafe { core::ptr::addr_of_mut!((*p).count) }))
            != 0 {
            let ___p: *mut external_name = p;
            let mut ___head: *mut kvfree_rcu_head = core::ptr::null_mut();
            if !::slate_support::opaque_is_null(___p) {
                if offsetof__5!() >= 4096 {
                    unsafe { __compiletime_assert_667() };
                    unsafe { core::hint::unreachable_unchecked() };
                }
                ___head = unsafe {
                    core::ptr::addr_of_mut!((*___p).head) as *mut kvfree_rcu_head
                };
                unsafe { kvfree_call_rcu(___head, ___p as *mut ()) };
            }
        }
    }
}

fn d_first_child(dentry: *const dentry) -> *mut dentry {
    unsafe { hlist_entry_safe__5!((*dentry).d_children.first, dentry) }
}

// inode->i_lock must be held over that
#[repr(C)]
#[derive(Clone, Copy)]
struct wait_bit_key {
    flags: *mut u64,
    bit_nr: i32,
    timeout: u64,
}

impl wait_bit_key {
    const ZERO: Self = Self {
        flags: core::ptr::null_mut(),
        bit_nr: 0i32,
        timeout: 0u64,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct wait_bit_queue_entry {
    key: wait_bit_key,
    wq_entry: wait_queue_entry,
}

impl wait_bit_queue_entry {
    const ZERO: Self = Self {
        key: wait_bit_key::ZERO,
        wq_entry: wait_queue_entry::ZERO,
    };
}

// explicit shadow
// wait_var_event_any_lock - wait for a variable to be updated under a lock
// @var: the address of the variable being waited on
// @condition: condition to wait for
// @lock: the object that is locked to protect updates to the variable
// @type: prefix on lock and unlock operations
// @state: waiting state, %TASK_UNINTERRUPTIBLE etc.
//
// Wait for a condition which can only be reliably tested while holding
// a lock.  The variables assessed in the condition will normal be updated
// under the same lock, and the wake up should be signalled with
// wake_up_var_locked() under the same lock.
//
// This is similar to wait_var_event(), but assumes a lock is held
// while calling this function and while updating the variable.
//
// This must be called while the given lock is held and the lock will be
// dropped when schedule() is called to wait for a wake up, and will be
// reclaimed before testing the condition again.  The functions used to
// unlock and lock the object are constructed by appending _unlock and _lock
// to @type.
//
// Return %-ERESTARTSYS if a signal arrives which is allowed to interrupt
// the wait according to @state.
// wait_var_event_spinlock - wait for a variable to be updated under a spinlock
// @var: the address of the variable being waited on
// @condition: condition to wait for
// @lock: the spinlock which protects updates to the variable
//
// Wait for a condition which can only be reliably tested while holding
// a spinlock.  The variables assessed in the condition will normal be updated
// under the same spinlock, and the wake up should be signalled with
// wake_up_var_locked() under the same spinlock.
//
// This is similar to wait_var_event(), but assumes a spinlock is held
// while calling this function and while updating the variable.
//
// This must be called while the given lock is held and the lock will be
// dropped when schedule() is called to wait for a wake up, and will be
// reclaimed before testing the condition again.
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

fn mnt_idmap(mnt: &vfsmount) -> *mut mnt_idmap {
    // Pairs with smp_store_release() in do_idmap_mount().
    let mut __v0: *mut mnt_idmap;
    if !(__native_word__5!()
        || ((const { core::mem::size_of::<*mut mnt_idmap>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_419() };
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
struct __SlateRecord_file_ref_h_46 {
    refcnt: __SlateRecord_types_h_195,
}

// file is open for reading
// file is open for writing
// File supports atomic writes
// Write access to underlying fs
// File is embedded in backing_file object
// File is capable of returning -EAGAIN if I/O will block
// The two FMODE_NONOTIFY* define which fsnotify events should not be generated
// for an open file. These are the possible values of
// (f->f_mode & FMODE_FSNOTIFY_MASK) and their meaning:
//
// FMODE_NONOTIFY - suppress all (incl. non-permission) events.
// FMODE_NONOTIFY_PERM - suppress permission (incl. pre-content) events.
// FMODE_NONOTIFY | FMODE_NONOTIFY_PERM - suppress only FAN_ACCESS_PERM.
// Attribute flags.  These should be or-ed together to figure out what
// has been changed!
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

// XArray tags, for tagging dirty and writeback pages in the pagecache.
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

fn inode_state_read(inode: *mut inode) -> u32 {
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*inode).i_lock));
    }
    unsafe { (*inode).i_state.__state }
}

fn inode_state_set_raw(inode: *mut inode, flags: u32) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_424() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__9!((*inode).i_state.__state, (*inode).i_state.__state | flags);
    }
}

fn inode_state_set(inode: *mut inode, flags: u32) {
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*inode).i_lock));
    }
    inode_state_set_raw(inode, flags);
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_vfs_pressure_ratio: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_rename_lock: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_empty_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_slash_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_dotdot_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section\t\".initcall5.init\", \"a\"\t\t\n__initcall__kmod_dcache__662_246_init_fs_dcache_sysctls5:\t\t\t\n.long\t{5} - .\t\n.previous\t\t\t\t\t\n\n.section \".export_symbol\",\"a\" ; __export_symbol_take_dentry_name_snapshot: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_release_dentry_name_snapshot: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___d_drop: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_drop: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_mark_dontcache: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_dput: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_make_discardable: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___move_to_shrink_list: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_dget_parent: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_find_any_alias: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_find_alias: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_prune_aliases: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_shrink_dentry_list: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_shrink_dcache_sb: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_path_has_submounts: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_shrink_dcache_parent: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_invalidate: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_alloc: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_alloc_anon: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {24} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_alloc_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_set_default_d_op: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_instantiate: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_instantiate_new: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_make_root: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_obtain_alias: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {30} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_obtain_root: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {31} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_add_ci: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {32} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_same_name: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {33} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_lookup: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {34} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_delete: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {35} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_rehash: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {36} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_alloc_parallel: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {37} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol___d_lookup_unhash_wake: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {38} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_add: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {39} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_make_persistent: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {40} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_move: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {41} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_exchange: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {42} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_splice_alias: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {43} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_is_subdir: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {44} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_mark_tmpfile: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {45} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_mark_tmpfile_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {46} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_tmpfile: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {47} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_d_parent_ino: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {48} ; .previous",
    sym vfs_pressure_ratio,
    sym rename_lock,
    sym empty_name,
    sym slash_name,
    sym dotdot_name,
    sym init_fs_dcache_sysctls,
    sym take_dentry_name_snapshot,
    sym release_dentry_name_snapshot,
    sym __d_drop,
    sym d_drop,
    sym d_mark_dontcache,
    sym dput,
    sym d_make_discardable,
    sym __move_to_shrink_list,
    sym dget_parent,
    sym d_find_any_alias,
    sym d_find_alias,
    sym d_prune_aliases,
    sym shrink_dentry_list,
    sym shrink_dcache_sb,
    sym path_has_submounts,
    sym shrink_dcache_parent,
    sym d_invalidate,
    sym d_alloc,
    sym d_alloc_anon,
    sym d_alloc_name,
    sym set_default_d_op,
    sym d_instantiate,
    sym d_instantiate_new,
    sym d_make_root,
    sym d_obtain_alias,
    sym d_obtain_root,
    sym d_add_ci,
    sym d_same_name,
    sym d_lookup,
    sym d_delete,
    sym d_rehash,
    sym d_alloc_parallel,
    sym __d_lookup_unhash_wake,
    sym d_add,
    sym d_make_persistent,
    sym d_move,
    sym d_exchange,
    sym d_splice_alias,
    sym is_subdir,
    sym d_mark_tmpfile,
    sym d_mark_tmpfile_name,
    sym d_tmpfile,
    sym d_parent_ino,
    options(att_syntax),
);

fn inode_state_clear_raw(inode: *mut inode, flags: u32) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_425() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__9!((*inode).i_state.__state, (*inode).i_state.__state & !flags);
    }
}

fn inode_state_clear(inode: *mut inode, flags: u32) {
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*inode).i_lock));
    }
    inode_state_clear_raw(inode, flags);
}

fn inode_wake_up_bit(inode: *mut inode, bit: u32) {
    // Caller is responsible for correct memory barriers.
    unsafe { wake_up_var(inode_state_wait_address!(inode, bit) as *mut ()) };
}

fn inode_trylock_shared(inode: *mut inode) -> i32 {
    unsafe { down_read_trylock(core::ptr::addr_of_mut!((*inode).i_rwsem)) }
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
fn mark_inode_dirty(inode: *mut inode) {
    unsafe { __mark_inode_dirty(inode, I_DIRTY!()) };
}

fn inode_dec_link_count(inode: *mut inode) {
    unsafe { drop_nlink(inode) };
    mark_inode_dirty(inode);
}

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

fn lockdep_annotate_inode_mutex_key(inode: *mut inode) {}

#[repr(C)]
#[derive(Clone, Copy)]
struct offset_ctx {
    mt: maple_tree,
    next_offset: u64,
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
    __slate_bits_0: __slate_bits::__SlateBits672U0,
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
    __slate_bits_0: __slate_bits::__SlateBits623U0,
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

fn fscrypt_handle_d_move(dentry: *mut dentry) {}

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
struct ns_tree_root {
    ns_rb: rb_root,
    ns_list_head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ns_tree_node {
    ns_node: rb_node,
    ns_list_entry: list_head,
}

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
struct uid_gid_extent {
    first: u32,
    lower_first: u32,
    count: u32,
}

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

// File was accessed
// File was modified
// Metadata changed
// Writable file was closed
// Unwritable file closed
// File was opened
// File was moved from X
// File was moved to Y
// Subfile was created
// Subfile was deleted
// Self was moved
// File was opened for exec
// Event queued overflowed
// Mount was attached
// Mount was detached
// File was renamed
// This is a list of all events that may get sent with the parent inode as the
// @to_tell argument of fsnotify().
// It may include events that can be sent to an inode/sb/mount mark, but cannot
// be sent to a parent watching children.
// Events that can be reported to backends
#[repr(C)]
#[derive(Clone, Copy)]
struct fsnotify_mark_connector {
    lock: spinlock,
    r#type: u8,
    prio: u8,
    flags: u16,
    __slate_anon_4: __SlateRecord_fsnotify_backend_h_570,
    list: hlist_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fsnotify_sb_info {
    sb_marks: *mut fsnotify_mark_connector,
    inode_conn_list: list_head,
    list_lock: spinlock,
    watched_objects: [__SlateRecord_types_h_195; 3],
}

fn fsnotify_sb_info(sb: *mut super_block) -> *mut fsnotify_sb_info {
    let mut __v0: *mut fsnotify_sb_info;
    if !(__native_word__15!()
        || ((const { core::mem::size_of::<*mut fsnotify_sb_info>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_519() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*sb).s_fsnotify_info)
                as *const *mut fsnotify_sb_info,
        )
    };
    __v0
}

fn fsnotify_inode_watches_children(inode: *mut inode) -> i32 {
    let mut __v0: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_520() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*inode).i_fsnotify_mask) as *const u32,
        )
    };
    let parent_mask: u32 = __v0;
    // FS_EVENT_ON_CHILD is set if the inode may care
    if parent_mask & (FS_EVENT_ON_CHILD as u32) == 0 {
        return 0;
    }
    // this inode might care about child events, does it care about the
    // specific set of events that can happen on a child?
    (parent_mask & (FS_EVENTS_POSS_ON_CHILD as u32)) as i32
}

fn fsnotify_update_flags(dentry: *mut dentry) {
    if unlikely!(
        !((unsafe {
            raw_spin_is_locked!(
                core::ptr::addr_of_mut!((*core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)).__slate_anon_0.rlock)
            )
        }) != 0)
    ) != 0 {
        unsafe {
            core::arch::asm!(
                "521: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 521b - ., 3; .popsection\n# {0}",
                const 521i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_fsnotify_update_flags_0,
                sym __slate_asm_string_fsnotify_update_flags_1,
                const 712i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    // Serialisation of setting PARENT_WATCHED on the dentries is provided
    // by d_lock. If inotify_inode_watched changes after we have taken
    // d_lock, the following fsnotify_set_children_dentry_flags call will
    // find our entry, so it will spin until we complete here, and update
    // us with the new state.
    if fsnotify_inode_watches_children(unsafe { (*(*dentry).d_parent).d_inode }) != 0 {
        unsafe {
            (*dentry).d_flags |= DCACHE_FSNOTIFY_PARENT_WATCHED;
        }
    } else {
        unsafe {
            (*dentry).d_flags &= !(DCACHE_FSNOTIFY_PARENT_WATCHED as i32) as u32;
        }
    }
}

// MFD_EXEC implied if unset
#[repr(C)]
#[derive(Clone, Copy)]
struct pid_namespace {
    idr: idr,
    rcu: callback_head,
    pid_allocated: u32,
    memfd_noexec_scope: i32,
    set: ctl_table_set,
    sysctls: *mut ctl_table_header,
    child_reaper: *mut task_struct,
    pid_cachep: *mut kmem_cache,
    level: u32,
    pid_max: i32,
    parent: *mut pid_namespace,
    bacct: *mut fs_pin,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    reboot: i32,
    ns: ns_common,
    work: work_struct,
}

// maximized args number that audit_socketcall can process
// dentry represents the parent
// audit record should be hidden
fn audit_context() -> *mut audit_context {
    unsafe { (*get_current()).audit_context }
}

fn fsnotify_sb_has_priority_watchers(sb: *mut super_block, prio: i32) -> bool {
    let sbinfo: *mut fsnotify_sb_info = fsnotify_sb_info(sb);
    // Were any marks ever added to any object on this sb?
    if ::slate_support::opaque_is_null(sbinfo) {
        return false;
    }
    atomic_long_read(
        unsafe {
            (*sbinfo).watched_objects.as_mut_ptr().wrapping_offset(prio as isize)
                as *const __SlateRecord_types_h_195
        },
    ) != 0
}

fn fsnotify_sb_has_watchers(sb: *mut super_block) -> bool {
    fsnotify_sb_has_priority_watchers(sb, 0i32)
}

fn fsnotify_inode(inode: *mut inode, mut mask: u32) {
    if !fsnotify_sb_has_watchers(unsafe { (*inode).i_sb }) {
        return;
    }
    if unsafe { S_ISDIR!((*inode).i_mode) } {
        mask |= FS_ISDIR as u32;
    }
    unsafe {
        fsnotify(
            mask,
            inode as *const (),
            FSNOTIFY_EVENT_INODE as i32,
            core::ptr::null_mut::<inode>(),
            core::ptr::null::<qstr>(),
            inode,
            0u32,
        )
    };
}

fn fsnotify_inoderemove(inode: *mut inode) {
    fsnotify_inode(inode, FS_DELETE_SELF as u32);
    unsafe { __fsnotify_inode_delete(inode) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct latch_tree_node {
    node: [rb_node; 2],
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
    __slate_bits_0: __slate_bits::__SlateBits759U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits759U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits759U2,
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
    __slate_bits_3: __slate_bits::__SlateBits759U3,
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
    __slate_bits_0: __slate_bits::__SlateBits756U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_call_mod {
    next: *mut static_call_mod,
    r#mod: *mut module,
    sites: *mut static_call_site,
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
struct kernel_stat {
    irqs_sum: u64,
    softirqs: [u32; 10],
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
    __slate_bits_0: __slate_bits::__SlateBits801U0,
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
    __slate_bits_0: __slate_bits::__SlateBits580U0,
    fbatch: folio_batch,
    index: u64,
    saved_err: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct xattr_handler {
    name: *const u8,
    prefix: *const u8,
    flags: i32,
    list: Option<unsafe extern "C" fn(*mut dentry) -> bool>,
    get: Option<unsafe extern "C" fn(*const xattr_handler, *mut dentry, *mut inode, *const u8, *mut (), u64) -> i32>,
    set: Option<unsafe extern "C" fn(*const xattr_handler, *mut mnt_idmap, *mut dentry, *mut inode, *const u8, *const (), u64, i32) -> i32>,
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

#[unsafe(no_mangle)]
extern "C" fn __d_lookup(parent: *const dentry, name: *const qstr) -> *mut dentry {
    let hash: u32 = unsafe { (*name).__slate_anon_0.__slate_anon_0.hash };
    let b: *mut hlist_bl_head = d_hash(hash as u64);
    let mut node: *mut hlist_bl_node = core::ptr::null_mut();
    let mut found: *mut dentry = core::ptr::null_mut::<dentry>();
    let mut dentry: *mut dentry = core::ptr::null_mut();
    // Note: There is significant duplication with __d_lookup_rcu which is
    // required to prevent single threaded performance regressions
    // especially on architectures where smp_rmb (in seqcounts) are costly.
    // Keep the two functions in sync.
    // The hash list is protected using RCU.
    //
    // Take d_lock when comparing a candidate dentry, to avoid races
    // with d_move().
    //
    // It is possible that concurrent renames can mess up our list
    // walk here and result in missing our dentry, resulting in the
    // false-negative result. d_lookup() protects against concurrent
    // renames using rename_lock seqlock.
    //
    // See Documentation/filesystems/path-lookup.txt for more details.
    rcu_read_lock();
    let mut __v0: *mut hlist_bl_node;
    let __head: *mut hlist_bl_head = b;
    let mut __v1: *mut hlist_bl_node;
    let mut __v2: *mut hlist_bl_node;
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_748() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*__head).first) as *const *mut hlist_bl_node,
        )
    };
    let __UNIQUE_ID_rcu_747: *mut hlist_bl_node = __v2;
    RCU_LOCKDEP_WARN!(!(hlist_bl_is_locked(__head) || rcu_read_lock_held() != 0));
    __v1 = __UNIQUE_ID_rcu_747;
    __v0 = ((__v1 as u64) & !1) as *mut hlist_bl_node;
    node = __v0;
    loop {
        let __v6: bool = if !::slate_support::opaque_is_null(node) {
            let mut __v7: i32;
            dentry = hlist_bl_entry!(node);
            __v7 = 1;
            __v7 != 0
        } else {
            false
        };
        if !__v6 {
            break;
        }
        if (unsafe {
            (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash
        }) == hash {
            spin_lock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            if (unsafe { (*dentry).d_parent }) == (parent as *mut dentry) {
                if d_unhashed(dentry as *const dentry) == 0 {
                    if d_same_name(dentry as *const dentry, parent, name) {
                        unsafe {
                            (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count = (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count
                                .wrapping_add(1);
                        }
                        found = dentry;
                        spin_unlock(
                            unsafe {
                                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                            },
                        );
                        break;
                    }
                }
            }
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
        }
        let mut __v9: *mut hlist_bl_node;
        let mut __v11: *mut hlist_bl_node;
        if !(__native_word__21!()
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_750() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v11 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*node).next) as *const *mut hlist_bl_node,
            )
        };
        let __v10: *mut hlist_bl_node = __v11;
        __v9 = __v10;
        node = __v9;
    }
    rcu_read_unlock();
    found
}

#[unsafe(no_mangle)]
extern "C" fn __d_lookup_rcu(
    parent: *const dentry,
    name: *const qstr,
    seqp: *mut u32,
) -> *mut dentry {
    let hashlen: u64 = unsafe { (*name).__slate_anon_0.hash_len };
    let str: *const u8 = unsafe { (*name).name };
    let b: *mut hlist_bl_head = d_hash(hashlen);
    let mut node: *mut hlist_bl_node = core::ptr::null_mut();
    let mut dentry: *mut dentry = core::ptr::null_mut();
    // Note: There is significant duplication with __d_lookup_rcu which is
    // required to prevent single threaded performance regressions
    // especially on architectures where smp_rmb (in seqcounts) are costly.
    // Keep the two functions in sync.
    if unlikely__2!((unsafe { (*parent).d_flags }) & DCACHE_OP_COMPARE) != 0 {
        return __d_lookup_rcu_op_compare(parent, name, seqp);
    }
    // The hash list is protected using RCU.
    //
    // Carefully use d_seq when comparing a candidate dentry, to avoid
    // races with d_move().
    //
    // It is possible that concurrent renames can mess up our list
    // walk here and result in missing our dentry, resulting in the
    // false-negative result. d_lookup() protects against concurrent
    // renames using rename_lock seqlock.
    //
    // See Documentation/filesystems/path-lookup.txt for more details.
    let mut __v0: *mut hlist_bl_node;
    let __head: *mut hlist_bl_head = b;
    let mut __v1: *mut hlist_bl_node;
    let mut __v2: *mut hlist_bl_node;
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_743() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*__head).first) as *const *mut hlist_bl_node,
        )
    };
    let __UNIQUE_ID_rcu_742: *mut hlist_bl_node = __v2;
    RCU_LOCKDEP_WARN!(!(hlist_bl_is_locked(__head) || rcu_read_lock_held() != 0));
    __v1 = __UNIQUE_ID_rcu_742;
    __v0 = ((__v1 as u64) & !1) as *mut hlist_bl_node;
    node = __v0;
    loop {
        let __v8: bool = if !::slate_support::opaque_is_null(node) {
            let mut __v9: i32;
            dentry = hlist_bl_entry!(node);
            __v9 = 1;
            __v9 != 0
        } else {
            false
        };
        if !__v8 {
            break;
        }
        let mut seq: u32 = 0;
        // The dentry sequence count protects us from concurrent
        // renames, and thus protects parent and name fields.
        //
        // The caller must perform a seqcount check in order
        // to do anything useful with the returned dentry.
        //
        // NOTE! We do a "raw" seqcount_begin here. That means that
        // we don't wait for the sequence count to stabilize if it
        // is in the middle of a sequence change. If we do the slow
        // dentry compare, we will do seqretries until it is stable,
        // and if we end up with a successful lookup, we actually
        // want to exit RCU lookup anyway.
        //
        // Note that raw_seqcount_begin still *does* smp_rmb(), so
        // we are still guaranteed NUL-termination of ->d_name.name.
        seq = unsafe { raw_seqcount_begin!(core::ptr::addr_of_mut!((*dentry).d_seq)) };
        if (unsafe { (*dentry).d_parent }) == (parent as *mut dentry) {
            if (unsafe { (*dentry).__slate_anon_4.d_name.__slate_anon_0.hash_len })
                == hashlen {
                if unlikely!(
                    dentry_cmp(dentry as *const dentry, str, hashlen_len!(hashlen)) != 0
                ) == 0 {
                    // Check for the dentry being unhashed.
                    //
                    // As tempting as it is, we *can't* skip it because of a race window
                    // between us finding the dentry before it gets unhashed and loading
                    // the sequence counter after unhashing is finished.
                    //
                    // We can at least predict on it.
                    if unlikely__2!(d_unhashed(dentry as *const dentry)) == 0 {
                        unsafe {
                            *seqp = seq;
                        }
                        return dentry;
                    }
                }
            }
        }
        let mut __v11: *mut hlist_bl_node;
        let mut __v13: *mut hlist_bl_node;
        if !(__native_word__21!()
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_745() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v13 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*node).next) as *const *mut hlist_bl_node,
            )
        };
        let __v12: *mut hlist_bl_node = __v13;
        __v11 = __v12;
        node = __v11;
    }
    core::ptr::null_mut::<dentry>()
}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_pin {
    wait: wait_queue_head,
    done: i32,
    s_list: hlist_node,
    m_list: hlist_node,
    kill: Option<unsafe extern "C" fn(*mut fs_pin)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_namespace {
    ns: ns_common,
    root: *mut mount,
    __slate_anon_2: __SlateRecord_mount_h_14,
    user_ns: *mut user_namespace,
    ucounts: *mut ucounts,
    poll: wait_queue_head,
    seq_origin: u64,
    event: u64,
    n_fsnotify_mask: u32,
    n_fsnotify_marks: *mut fsnotify_mark_connector,
    mnt_visible_mounts: hlist_head,
    nr_mounts: u32,
    pending_mounts: u32,
    passive: refcount_struct,
    is_anon: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mnt_pcp {
    mnt_count: i32,
    mnt_writers: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mountpoint {
    m_hash: hlist_node,
    m_dentry: *mut dentry,
    m_list: hlist_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mount {
    mnt_hash: hlist_node,
    mnt_parent: *mut mount,
    mnt_mountpoint: *mut dentry,
    mnt: vfsmount,
    __slate_anon_4: __SlateRecord_mount_h_51,
    mnt_pcp: *mut mnt_pcp,
    mnt_mounts: list_head,
    mnt_child: list_head,
    mnt_next_for_sb: *mut mount,
    mnt_pprev_for_sb: *mut *mut mount,
    mnt_devname: *const u8,
    mnt_list: list_head,
    mnt_expire: list_head,
    mnt_share: list_head,
    mnt_slave_list: hlist_head,
    mnt_slave: hlist_node,
    mnt_master: *mut mount,
    mnt_ns: *mut mnt_namespace,
    mnt_mp: *mut mountpoint,
    __slate_anon_19: __SlateRecord_mount_h_85,
    mnt_fsnotify_marks: *mut fsnotify_mark_connector,
    mnt_fsnotify_mask: u32,
    to_notify: list_head,
    prev_ns: *mut mnt_namespace,
    mnt_t_flags: i32,
    mnt_id: i32,
    mnt_id_unique: u64,
    mnt_group_id: i32,
    mnt_expiry_mark: i32,
    mnt_pins: hlist_head,
    mnt_stuck_children: hlist_head,
    mnt_ns_visible: hlist_node,
    overmount: *mut mount,
}

fn __path_is_mountpoint(path: &path) -> bool {
    let m: *mut mount = unsafe { __lookup_mnt((*path).mnt, (*path).dentry) };
    !::slate_support::opaque_is_null(m)
        && likely!(!((unsafe { (*m).mnt.mnt_flags }) & (MNT_SYNC_UMOUNT as i32) != 0))
            != 0
}

fn detach_mounts(dentry: *mut dentry) {
    if !d_mountpoint(dentry as *const dentry) {
        return;
    }
    unsafe { __detach_mounts(dentry) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_mount_h_168 {
    lock: *mut (),
}

#[inline(always)]
fn class_mount_locked_reader_destructor(_T: *mut __SlateRecord_mount_h_168) {
    read_sequnlock_excl(core::ptr::addr_of_mut!(mount_lock));
}

#[inline(always)]
fn class_mount_locked_reader_constructor() -> __SlateRecord_mount_h_168 {
    let mut _t: __SlateRecord_mount_h_168 = __SlateRecord_mount_h_168 {
        lock: 1i32 as *mut (),
    };
    let _T: *mut __SlateRecord_mount_h_168 = core::ptr::addr_of_mut!(_t);
    read_seqlock_excl(core::ptr::addr_of_mut!(mount_lock));
    return _t;
}

// Notes on the allocation strategy:
//
// The dcache is a master of the icache - whenever a dcache entry
// exists, the inode will always exist. "iput()" is done either when
// the dcache entry is deleted or garbage collected.
/// Usage:
/// dcache->d_inode->i_lock protects:
///   - i_dentry, d_alias, d_inode of aliases
/// dcache_hash_bucket lock protects:
///   - the dcache hash table
/// s_roots_lock protects:
///   - the s_roots list (see __d_move()/dentry_unlist()/d_obtain_root())
/// dentry->d_sb->s_dentry_lru_lock protects:
///   - the dcache lru lists and counters
/// d_lock protects:
///   - d_flags
///   - d_name
///   - d_lru
///   - d_count
///   - d_unhashed()
///   - d_parent and d_chilren
///   - childrens' d_sib and d_parent
///   - d_alias, d_inode
///
/// Ordering:
/// dentry->d_inode->i_lock
///   dentry->d_lock
///     dentry->d_sb->s_dentry_lru_lock
///     dcache_hash_bucket lock
///     s_roots lock
///
/// If there is an ancestor relationship:
/// dentry->d_parent->...->d_parent->d_lock
///   ...
///     dentry->d_parent->d_lock
///       dentry->d_lock
///
/// If no ancestor relationship:
/// arbitrary, since it's serialized on rename_lock
#[unsafe(link_section = ".data..read_mostly")]
static mut sysctl_vfs_cache_pressure: i32 = 100;

#[unsafe(link_section = ".data..read_mostly")]
static mut sysctl_vfs_cache_pressure_denom: i32 = 100;

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.vfs_pressure_ratio")]
extern "C" fn vfs_pressure_ratio(val: u64) -> u64 {
    unsafe {
        mult_frac__2!(val, sysctl_vfs_cache_pressure, sysctl_vfs_cache_pressure_denom)
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_vfs_pressure_ratio_657: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u64) -> u64>, *mut ()>(
        Some(vfs_pressure_ratio),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".data..cacheline_aligned")]
static mut rename_lock: __SlateAlign64<seqlock> = __SlateAlign64(
    seqlock {
        seqcount: seqcount_spinlock {
            seqcount: seqcount { sequence: 0u32 },
        },
        lock: spinlock {
            __slate_anon_0: {
                let mut __t0: __SlateRecord_spinlock_types_h_18 = unsafe {
                    core::mem::zeroed()
                };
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
        },
    },
);

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_rename_lock_658: *mut () = unsafe {
    core::ptr::addr_of_mut!(rename_lock.0) as *mut ()
};

#[unsafe(link_section = ".data..ro_after_init")]
static mut __dentry_cache: *mut kmem_cache = unsafe { core::mem::zeroed() };

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_empty_name_659: *mut () = core::ptr::addr_of!(empty_name.0)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_slash_name_660: *mut () = core::ptr::addr_of!(slash_name.0)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_dotdot_name_661: *mut () = core::ptr::addr_of!(dotdot_name.0)
    as *mut ();

// This is the single most critical data structure when it comes
// to the dcache: the hashtable for lookups. Somebody should try
// to make this good - I've just made it work.
//
// This hash-function tries to avoid losing too many bits of hash
// information, yet avoid using a prime hash-size or similar.
//
// Marking the variables "used" ensures that the compiler doesn't
// optimize them away completely on architectures with runtime
// constant infrastructure, this allows debuggers to see their
// values. But updating these values has no effect on those arches.
#[used(compiler)]
#[unsafe(link_section = ".data..ro_after_init")]
static mut d_hash_shift: u32 = unsafe { core::mem::zeroed() };

#[used(compiler)]
#[unsafe(link_section = ".data..ro_after_init")]
static mut dentry_hashtable: *mut hlist_bl_head = unsafe { core::mem::zeroed() };

fn d_hash(hashlen: u64) -> *mut hlist_bl_head {
    let mut __v0: *mut hlist_bl_head;
    let mut __ret: *mut hlist_bl_head = core::ptr::null_mut();
    unsafe {
        core::arch::asm!(
            "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr_dentry_hashtable,\"a\"\n\t.long 1b - {2} - .\n.popsection",
            lateout(reg) __ret,
            const 81985529216486895u64,
            const 8u64,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v0 = __ret;
    let mut __v1: u64;
    let mut __ret: u64 = hashlen;
    unsafe {
        core::arch::asm!(
            "shrl $12,{0:e}\n1:\n.pushsection runtime_shift_d_hash_shift,\"a\"\n\t.long 1b - 1 - .\n.popsection",
            inlateout(reg) __ret => __ret,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v1 = __ret;
    __v0.wrapping_offset(__v1 as isize)
}

static mut in_lookup_hashtable: __SlateAlign16<[hlist_bl_head; 1024]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

fn in_lookup_hash(parent: *const dentry, mut hash: u32) -> *mut hlist_bl_head {
    hash = (hash as u64).wrapping_add((parent as u64) / (L1_CACHE_BYTES as u64)) as u32;
    unsafe {
        (core::ptr::addr_of_mut!(in_lookup_hashtable.0) as *mut hlist_bl_head)
            .wrapping_offset(hash_32(hash, IN_LOOKUP_SHIFT as u32) as isize)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dentry_stat_t {
    nr_dentry: i64,
    nr_unused: i64,
    /// age in seconds
    age_limit: i64,
    /// pages requested by system
    want_pages: i64,
    /// # of unused negative dentries
    nr_negative: i64,
    /// Reserved for future use
    dummy: i64,
}

impl dentry_stat_t {
    const ZERO: Self = Self {
        nr_dentry: 0i64,
        nr_unused: 0i64,
        age_limit: 0i64,
        want_pages: 0i64,
        nr_negative: 0i64,
        dummy: 0i64,
    };
}

#[unsafe(link_section = ".data..percpu")]
static mut nr_dentry: i64 = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".data..percpu")]
static mut nr_dentry_unused: i64 = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".data..percpu")]
static mut nr_dentry_negative: i64 = unsafe { core::mem::zeroed() };

static mut dentry_negative_policy: i32 = unsafe { core::mem::zeroed() };

/// Statistics gathering.
static mut dentry_stat: dentry_stat_t = dentry_stat_t {
    age_limit: 45i64,
    ..dentry_stat_t::ZERO
};

/// Here we resort to our own counters instead of using generic per-cpu counters
/// for consistency with what the vfs inode code does. We are expected to harvest
/// better code and performance by having our own specialized counters.
///
/// Please note that the loop is done over all possible CPUs, not over all online
/// CPUs. The reason for this is that we don't want to play games with CPUs going
/// on and off. If one of them goes off, we will just keep their counters.
///
/// glommer: See cffbc8a for details, and if you ever intend to change this,
/// please update all vfs counters to match.
fn get_nr_dentry() -> i64 {
    let mut i: i32 = 0;
    let mut sum: i64 = 0;
    i = 0;
    loop {
        i = find_next_bit(
            cpumask_bits!(
                core::ptr::addr_of_mut!(__cpu_possible_mask) as *const cpumask
            ),
            (64i32 as u32) as u64,
            i as u64,
        ) as i32;
        if (i as u32) >= (64i32 as u32) {
            break;
        }
        let mut __v0: *mut i64;
        __verify_pcpu_ptr__2!();
        __v0 = (((core::ptr::addr_of_mut!(nr_dentry) as u64) as *mut i64) as u64)
            .wrapping_add(per_cpu_offset!(i)) as *mut i64;
        sum = sum.wrapping_add(unsafe { *__v0 });
        i = i.wrapping_add(1);
    }
    if sum < 0 { 0 } else { sum }
}

fn get_nr_dentry_unused() -> i64 {
    let mut i: i32 = 0;
    let mut sum: i64 = 0;
    i = 0;
    loop {
        i = find_next_bit(
            cpumask_bits!(
                core::ptr::addr_of_mut!(__cpu_possible_mask) as *const cpumask
            ),
            (64i32 as u32) as u64,
            i as u64,
        ) as i32;
        if (i as u32) >= (64i32 as u32) {
            break;
        }
        let mut __v0: *mut i64;
        __verify_pcpu_ptr__2!();
        __v0 = (((core::ptr::addr_of_mut!(nr_dentry_unused) as u64) as *mut i64) as u64)
            .wrapping_add(per_cpu_offset!(i)) as *mut i64;
        sum = sum.wrapping_add(unsafe { *__v0 });
        i = i.wrapping_add(1);
    }
    if sum < 0 { 0 } else { sum }
}

fn get_nr_dentry_negative() -> i64 {
    let mut i: i32 = 0;
    let mut sum: i64 = 0;
    i = 0;
    loop {
        i = find_next_bit(
            cpumask_bits!(
                core::ptr::addr_of_mut!(__cpu_possible_mask) as *const cpumask
            ),
            (64i32 as u32) as u64,
            i as u64,
        ) as i32;
        if (i as u32) >= (64i32 as u32) {
            break;
        }
        let mut __v0: *mut i64;
        __verify_pcpu_ptr__2!();
        __v0 = (((core::ptr::addr_of_mut!(nr_dentry_negative) as u64) as *mut i64)
                as u64)
            .wrapping_add(per_cpu_offset!(i)) as *mut i64;
        sum = sum.wrapping_add(unsafe { *__v0 });
        i = i.wrapping_add(1);
    }
    if sum < 0 { 0 } else { sum }
}

#[unsafe(link_section = ".text.slate_distinct.dcache.proc_nr_dentry")]
extern "C" fn proc_nr_dentry(
    table: *const ctl_table,
    write: i32,
    buffer: *mut (),
    lenp: *mut u64,
    ppos: *mut i64,
) -> i32 {
    unsafe {
        dentry_stat.nr_dentry = get_nr_dentry();
        dentry_stat.nr_unused = get_nr_dentry_unused();
        dentry_stat.nr_negative = get_nr_dentry_negative();
    }
    unsafe { proc_doulongvec_minmax(table, write, buffer, lenp, ppos) }
}

static fs_dcache_sysctls: __SlateAlign16<[ctl_table; 2]> = __SlateAlign16(
    [
        {
            let mut __t0: ctl_table = unsafe { core::mem::zeroed() };
            __t0.procname = c"dentry-state".as_ptr() as *const u8;
            __t0.data = core::ptr::addr_of_mut!(dentry_stat) as *mut ();
            __t0.maxlen = 6u64.wrapping_mul(core::mem::size_of::<i64>() as u64) as i32;
            __t0.mode = 0o444u16;
            __t0.proc_handler = Some(proc_nr_dentry);
            __t0
        },
        {
            let mut __t1: ctl_table = unsafe { core::mem::zeroed() };
            __t1.procname = c"dentry-negative".as_ptr() as *const u8;
            __t1.data = core::ptr::addr_of_mut!(dentry_negative_policy) as *mut ();
            __t1.maxlen = core::mem::size_of::<i32>() as i32;
            __t1.mode = 0o644u16;
            __t1.proc_handler = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>>(
                    proc_dointvec_minmax as *const (),
                )
            };
            __t1.extra1 = (core::ptr::addr_of!(sysctl_vals) as *const i32)
                .wrapping_offset(0 as isize) as *mut ();
            __t1.extra2 = (core::ptr::addr_of!(sysctl_vals) as *const i32)
                .wrapping_offset(1 as isize) as *mut ();
            __t1
        },
    ],
);

static vm_dcache_sysctls: __SlateAlign16<[ctl_table; 2]> = __SlateAlign16(
    [
        {
            let mut __t0: ctl_table = unsafe { core::mem::zeroed() };
            __t0.procname = c"vfs_cache_pressure".as_ptr() as *const u8;
            __t0.data = core::ptr::addr_of_mut!(sysctl_vfs_cache_pressure) as *mut ();
            __t0.maxlen = core::mem::size_of::<i32>() as i32;
            __t0.mode = 0o644u16;
            __t0.proc_handler = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>>(
                    proc_dointvec_minmax as *const (),
                )
            };
            __t0.extra1 = (core::ptr::addr_of!(sysctl_vals) as *const i32)
                .wrapping_offset(0 as isize) as *mut ();
            __t0
        },
        {
            let mut __t1: ctl_table = unsafe { core::mem::zeroed() };
            __t1.procname = c"vfs_cache_pressure_denom".as_ptr() as *const u8;
            __t1.data = core::ptr::addr_of_mut!(sysctl_vfs_cache_pressure_denom)
                as *mut ();
            __t1.maxlen = core::mem::size_of::<i32>() as i32;
            __t1.mode = 0o644u16;
            __t1.proc_handler = unsafe {
                core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*const ctl_table, i32, *mut (), *mut u64, *mut i64) -> i32>>(
                    proc_dointvec_minmax as *const (),
                )
            };
            __t1.extra1 = (core::ptr::addr_of!(sysctl_vals) as *const i32)
                .wrapping_offset(5 as isize) as *mut ();
            __t1
        },
    ],
);

#[unsafe(link_section = ".init.text")]
extern "C" fn init_fs_dcache_sysctls() -> i32 {
    register_sysctl_init!(
        c"vm".as_ptr() as *mut u8,
        core::ptr::addr_of!(vm_dcache_sysctls.0) as *const ctl_table
    );
    register_sysctl_init__6!(
        c"fs".as_ptr() as *mut u8,
        core::ptr::addr_of!(fs_dcache_sysctls.0) as *const ctl_table
    );
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_init_fs_dcache_sysctls_663: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(init_fs_dcache_sysctls),
    )
};

fn load_unaligned_zeropad(addr: *const ()) -> u64 {
    let mut ret: u64 = 0;
    unsafe {
        core::arch::asm!(
            "1:\tmov ({1:r}), {0:r}\n2:\n .pushsection __ex_table, \"aM\", @progbits, 12\n .balign 4\n .long (1b) - .\n .long (2b) - .\n .long 20 \n .popsection\n",
            lateout(reg) ret,
            in(reg) addr as *mut u64,
            options(nostack, att_syntax),
        );
    }
    ret
}

// Compare 2 name strings, return 0 if they match, otherwise non-zero.
// The strings are both count bytes long, and count is non-zero.
/// NOTE! 'cs' and 'scount' come from a dentry, so it has a
/// aligned allocation for this particular component. We don't
/// strictly need the load_unaligned_zeropad() safety, but it
/// doesn't hurt either.
///
/// In contrast, 'ct' and 'tcount' can be from a pathname, and do
/// need the careful unaligned handling.
fn dentry_string_cmp(mut cs: *const u8, mut ct: *const u8, mut tcount: u32) -> i32 {
    let mut a: u64 = 0;
    let mut b: u64 = 0;
    let mut mask: u64 = 0;
    loop {
        a = read_word_at_a_time(cs as *const ());
        b = load_unaligned_zeropad(ct as *const ());
        if (tcount as u64) < (core::mem::size_of::<u64>() as u64) {
            break;
        }
        if unlikely!(a != b) != 0 {
            return 1;
        }
        cs = cs.wrapping_offset((core::mem::size_of::<u64>() as u64) as isize);
        ct = ct.wrapping_offset((core::mem::size_of::<u64>() as u64) as isize);
        tcount = (tcount as u64).wrapping_sub(core::mem::size_of::<u64>() as u64) as u32;
        if tcount == 0 {
            return 0;
        }
    }
    mask = bytemask_from_count!(tcount);
    unlikely!(!(!((a ^ b) & mask != 0))) as i32
}

fn dentry_cmp(dentry: *const dentry, ct: *const u8, tcount: u32) -> i32 {
    // Be careful about RCU walk racing with rename:
    // use 'READ_ONCE' to fetch the name pointer.
    //
    // NOTE! Even if a rename will mean that the length
    // was not loaded atomically, we don't care. The
    // RCU walk will check the sequence count eventually,
    // and catch it. And we won't overrun the buffer,
    // because we're reading the name pointer atomically,
    // and a dentry name is guaranteed to be properly
    // terminated with a NUL byte.
    //
    // End result: even if 'len' is wrong, we'll exit
    // early because the data cannot match (there can
    // be no NUL in the ct/tcount data)
    let mut __v0: *const u8;
    if !(__native_word__34!()
        || ((const { core::mem::size_of::<*const u8>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_664() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*dentry).__slate_anon_4.d_name.name) as *const *const u8,
        )
    };
    let cs: *const u8 = __v0;
    dentry_string_cmp(cs, ct, tcount)
}

/// long names are allocated separately from dentry and never modified.
/// Refcounted, freeing is RCU-delayed.  See take_dentry_name_snapshot()
/// for the reason why ->count and ->head can't be combined into a union.
/// dentry_string_cmp() relies upon ->name[] being word-aligned.
#[repr(C)]
#[derive(Clone, Copy)]
struct external_name {
    count: __SlateRecord_types_h_188,
    head: callback_head,
    name: [u8; 0],
}

fn external_name(dentry: *mut dentry) -> *mut external_name {
    let mut __v0: *mut external_name;
    __v0 = unsafe {
        ((((*dentry).__slate_anon_4.d_name.name as *mut ()) as *const u8)
            .wrapping_offset(-(offsetof__18!() as isize)) as *mut ())
            as *mut external_name
    };
    __v0
}

#[unsafe(link_section = ".text.slate_distinct.dcache.__d_free")]
extern "C" fn __d_free(head: *mut callback_head) {
    let dentry: *mut dentry = container_of__8!(head, dentry);
    let mut __v1: *mut kmem_cache;
    let mut __ret: *mut kmem_cache = core::ptr::null_mut();
    unsafe {
        core::arch::asm!(
            "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___dentry_cache,\"a\"\n\t.long 1b - {2} - .\n.popsection",
            lateout(reg) __ret,
            const 81985529216486895u64,
            const 8u64,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v1 = __ret;
    unsafe { kmem_cache_free(__v1, dentry as *mut ()) };
}

#[unsafe(link_section = ".text.slate_distinct.dcache.__d_free_external")]
extern "C" fn __d_free_external(head: *mut callback_head) {
    let dentry: *mut dentry = container_of__8!(head, dentry);
    unsafe { kfree(external_name(dentry) as *const ()) };
    let mut __v1: *mut kmem_cache;
    let mut __ret: *mut kmem_cache = core::ptr::null_mut();
    unsafe {
        core::arch::asm!(
            "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___dentry_cache,\"a\"\n\t.long 1b - {2} - .\n.popsection",
            lateout(reg) __ret,
            const 81985529216486895u64,
            const 8u64,
            options(pure, nomem, nostack, att_syntax),
        );
    }
    __v1 = __ret;
    unsafe { kmem_cache_free(__v1, dentry as *mut ()) };
}

fn dname_external(dentry: *const dentry) -> i32 {
    unsafe {
        ((*dentry).__slate_anon_4.d_name.name != (*dentry).d_shortname.string.as_ptr())
            as i32
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_take_dentry_name_snapshot_666: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut name_snapshot, *mut dentry)>, *mut ()>(
        Some(take_dentry_name_snapshot),
    )
};

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_release_dentry_name_snapshot_668: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut name_snapshot)>, *mut ()>(
        Some(release_dentry_name_snapshot),
    )
};

fn __d_set_inode_and_type(dentry: *mut dentry, inode: *mut inode, type_flags: u32) {
    let mut flags: u32 = 0;
    unsafe {
        (*dentry).d_inode = inode;
    }
    let mut __v0: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_669() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*dentry).d_flags) as *const u32,
        )
    };
    flags = __v0;
    flags &= !(DCACHE_ENTRY_TYPE as i32) as u32;
    flags |= type_flags;
    kcsan_release!();
    if !__native_word!() {
        unsafe { __compiletime_assert_670() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_671() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__9!(*core::ptr::addr_of_mut!((*dentry).d_flags), flags);
    }
}

fn __d_clear_type_and_inode(dentry: *mut dentry) {
    let mut __v0: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_672() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*dentry).d_flags) as *const u32,
        )
    };
    let mut flags: u32 = __v0;
    flags &= !(DCACHE_ENTRY_TYPE as i32) as u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_673() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__9!((*dentry).d_flags, flags);
        (*dentry).d_inode = core::ptr::null_mut::<inode>();
    }
    // The negative counter only tracks dentries on the LRU. Don't inc if
    // d_lru is on another list.
    if flags & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32)
        == DCACHE_LRU_LIST {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    }
}

fn dentry_free(dentry: *mut dentry) {
    let __ret_warn_on: i32 = d_really_is_positive(dentry as *const dentry) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_dentry_free_2,
                sym __slate_asm_string_dentry_free_3,
                const 436i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    let __ret_warn_on: i32 = !lockref_is_dead(
        unsafe { core::ptr::addr_of_mut!((*dentry).d_lockref) as *const lockref },
    ) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v4: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v4 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v5: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_dentry_free_6,
                sym __slate_asm_string_dentry_free_7,
                const 437i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v5 = bug;
        unsafe { __v4.unwrap()(__v5, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v8: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v8 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v9: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_dentry_free_10,
                sym __slate_asm_string_dentry_free_11,
                const 438i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v9 = bug;
        unsafe { __v8.unwrap()(__v9, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    if unlikely__2!(dname_external(dentry as *const dentry)) != 0 {
        let p: *mut external_name = external_name(dentry);
        if likely!(atomic_dec_and_test(unsafe { core::ptr::addr_of_mut!((*p).count) }))
            != 0 {
            unsafe {
                call_rcu(
                    core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_rcu),
                    Some(__d_free_external),
                )
            };
            return;
        }
    }
    // if dentry was never visible to RCU, immediate free is OK
    if (unsafe { (*dentry).d_flags }) & DCACHE_NORCU != 0 {
        __d_free(unsafe { core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_rcu) });
    } else {
        unsafe {
            call_rcu(
                core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_rcu),
                Some(__d_free),
            )
        };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_674: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_675: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_676: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// Release the dentry's inode, using the filesystem
/// d_iput() operation if defined.
fn dentry_unlink_inode(dentry: *mut dentry) {
    let inode: *mut inode = unsafe { (*dentry).d_inode };
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
    do_raw_write_seqcount_begin(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
    );
    __d_clear_type_and_inode(dentry);
    __hlist_del(unsafe { core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_alias) });
    // dentry becomes negative, so the space occupied by ->d_alias
    // belongs to ->waiters now.
    unsafe {
        (*dentry).__slate_anon_15.waiters = core::ptr::null_mut::<completion_list>();
    }
    do_raw_write_seqcount_end(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
    );
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    if (unsafe { (*inode).__slate_anon_12.i_nlink }) == 0 {
        fsnotify_inoderemove(inode);
    }
    if !::slate_support::opaque_is_null(unsafe { (*dentry).d_op })
        && (unsafe { (*(*dentry).d_op).d_iput }) != None {
        unsafe { (*(*dentry).d_op).d_iput.unwrap()(dentry, inode) };
    } else {
        unsafe { iput(inode) };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_677: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

/// The DCACHE_LRU_LIST bit is set whenever the 'd_lru' entry
/// is in use - which includes both the "real" per-superblock
/// LRU list _and_ the DCACHE_SHRINK_LIST use.
///
/// The DCACHE_SHRINK_LIST bit is set whenever the dentry is
/// on the shrink list (ie not on the superblock LRU list).
///
/// The per-cpu "nr_dentry_unused" counters are updated with
/// the DCACHE_LRU_LIST bit.
///
/// The per-cpu "nr_dentry_negative" counters are only updated
/// when deleted from or added to the per-superblock LRU list, not
/// from/to the shrink list. That is to avoid an unneeded dec/inc
/// pair when moving from LRU to shrink list in select_collect().
///
/// These helper functions make sure we always follow the
/// rules. d_lock must be held by the caller.
fn d_lru_add(dentry: *mut dentry) {
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_d_lru_add_2,
                sym __slate_asm_string_d_lru_add_3,
                const 503i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    unsafe {
        (*dentry).d_flags |= DCACHE_LRU_LIST;
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = 1i32 as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    if d_is_negative(dentry as *const dentry) {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = 1;
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = 1i32 as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = 1;
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    }
    let __ret_warn_on: i32 = !unsafe {
        list_lru_add_obj(
            core::ptr::addr_of_mut!((*(*dentry).d_sb).s_dentry_lru),
            core::ptr::addr_of_mut!((*dentry).d_lru),
        )
    } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "679: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 679b - ., 3; .popsection\n# {0}",
                const 679i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_lru_add_6,
                sym __slate_asm_string_d_lru_add_7,
                const 509i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "680: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 680b - ., 4; .popsection\n# {0}",
                const 680i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_678: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn d_lru_del(dentry: *mut dentry) {
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32)
        != DCACHE_LRU_LIST) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_d_lru_del_2,
                sym __slate_asm_string_d_lru_del_3,
                const 514i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    unsafe {
        (*dentry).d_flags &= !(DCACHE_LRU_LIST as i32) as u32;
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64) & 0xff)
                        as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64) & 0xffff)
                        as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                        & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    if d_is_negative(dentry as *const dentry) {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    }
    let __ret_warn_on: i32 = !unsafe {
        list_lru_del_obj(
            core::ptr::addr_of_mut!((*(*dentry).d_sb).s_dentry_lru),
            core::ptr::addr_of_mut!((*dentry).d_lru),
        )
    } as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "682: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 682b - ., 3; .popsection\n# {0}",
                const 682i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_lru_del_6,
                sym __slate_asm_string_d_lru_del_7,
                const 520i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "683: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 683b - ., 4; .popsection\n# {0}",
                const 683i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_681: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn d_shrink_del(dentry: *mut dentry) {
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32)
        != (((DCACHE_SHRINK_LIST as i32) | (DCACHE_LRU_LIST as i32)) as u32)) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_d_shrink_del_2,
                sym __slate_asm_string_d_shrink_del_3,
                const 525i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    list_del_init(unsafe { core::ptr::addr_of_mut!((*dentry).d_lru) });
    unsafe {
        (*dentry).d_flags &= !((DCACHE_SHRINK_LIST as i32) | (DCACHE_LRU_LIST as i32))
            as u32;
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64) & 0xff)
                        as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64) & 0xffff)
                        as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                        & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_684: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn d_shrink_add(dentry: *mut dentry, list: *mut list_head) {
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_d_shrink_add_2,
                sym __slate_asm_string_d_shrink_add_3,
                const 533i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    list_add(unsafe { core::ptr::addr_of_mut!((*dentry).d_lru) }, list);
    unsafe {
        (*dentry).d_flags |= ((DCACHE_SHRINK_LIST as i32) | (DCACHE_LRU_LIST as i32))
            as u32;
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = 1i32 as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_685: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

/// These can only be called under the global LRU lock, ie during the
/// callback for freeing the LRU list. "isolate" removes it from the
/// LRU lists entirely, while shrink_move moves it to the indicated
/// private list.
fn d_lru_isolate(lru: *mut list_lru_one, dentry: *mut dentry) {
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32)
        != DCACHE_LRU_LIST) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_d_lru_isolate_2,
                sym __slate_asm_string_d_lru_isolate_3,
                const 547i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    unsafe {
        (*dentry).d_flags &= !(DCACHE_LRU_LIST as i32) as u32;
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64) & 0xff)
                        as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64) & 0xffff)
                        as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                        & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry_unused,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry_unused,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    if d_is_negative(dentry as *const dentry) {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    }
    unsafe { list_lru_isolate(lru, core::ptr::addr_of_mut!((*dentry).d_lru)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_686: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn d_lru_shrink_move(lru: *mut list_lru_one, dentry: *mut dentry, list: *mut list_head) {
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32)
        != DCACHE_LRU_LIST) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 1i32 | BUGFLAG_TAINT!(9i32) | 1i32 << 0i32
            | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"dentry=%p d_flags=0x%x\n".as_ptr() as *const u8,
                dentry,
                (*dentry).d_flags,
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_d_lru_shrink_move_2,
                sym __slate_asm_string_d_lru_shrink_move_3,
                const 558i32,
                const 2323i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe { __v0.unwrap()(__v1, dentry, (*dentry).d_flags) };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __ret_warn_on;
    unsafe {
        (*dentry).d_flags |= DCACHE_SHRINK_LIST;
    }
    if d_is_negative(dentry as *const dentry) {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    }
    unsafe {
        list_lru_isolate_move(lru, core::ptr::addr_of_mut!((*dentry).d_lru), list)
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_687: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn ___d_drop(dentry: *mut dentry) {
    let b: *mut hlist_bl_head = d_hash(
        unsafe {
            (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash as u64
        },
    );
    hlist_bl_lock(b);
    __hlist_bl_del(unsafe { core::ptr::addr_of_mut!((*dentry).d_hash) });
    hlist_bl_unlock(b);
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.__d_drop")]
extern "C" fn __d_drop(dentry: *mut dentry) {
    if d_unhashed(dentry as *const dentry) == 0 {
        ___d_drop(dentry);
        unsafe {
            (*dentry).d_hash.pprev = core::ptr::null_mut::<*mut hlist_bl_node>();
            write_seqcount_invalidate!(core::ptr::addr_of_mut!((*dentry).d_seq));
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___d_drop_688: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(__d_drop),
    )
};

/// d_drop - drop a dentry
/// @dentry: dentry to drop
///
/// d_drop() unhashes the entry from the parent dentry hashes, so that it won't
/// be found through a VFS lookup any more. Note that this is different from
/// deleting the dentry - d_delete will try to mark the dentry negative if
/// possible, giving a successful _negative_ lookup, while d_drop will
/// just make the cache lookup fail.
///
/// d_drop() is used mainly for stuff that wants to invalidate a dentry for some
/// reason (NFS timeouts or autofs deletes).
///
/// __d_drop requires dentry->d_lock
///
/// ___d_drop doesn't mark dentry as "unhashed"
/// (dentry->d_hash.pprev will be LIST_POISON2, not NULL).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_drop")]
extern "C" fn d_drop(dentry: *mut dentry) {
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    __d_drop(dentry);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_drop_689: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(d_drop),
    )
};

#[repr(C)]
#[derive(Clone, Copy)]
struct completion_list {
    next: *mut completion_list,
    completion: completion,
}

impl completion_list {
    const ZERO: Self = Self {
        next: core::ptr::null_mut(),
        completion: completion::ZERO,
    };
}

/// shrink_dcache_tree() needs to be notified when dentry in process of
/// being evicted finally gets unlisted.  Such dentries are
/// already with negative ->d_count
/// already negative
/// already not in in-lookup hash
/// reachable only via ->d_sib.
///
/// Use ->waiters for a single-linked list of struct completion_list of
/// waiters.
fn d_add_waiter(dentry: *mut dentry, p: *mut completion_list) -> bool {
    if unlikely__2!((unsafe { (*dentry).d_flags }) & DCACHE_DENTRY_KILLED) != 0 {
        return false;
    }
    init_completion(unsafe { core::ptr::addr_of_mut!((*p).completion) });
    unsafe {
        (*p).next = (*dentry).__slate_anon_15.waiters;
        (*dentry).__slate_anon_15.waiters = p;
    }
    true
}

fn d_complete_waiters(dentry: *mut dentry) {
    let mut v: *mut completion_list = unsafe { (*dentry).__slate_anon_15.waiters };
    if unlikely__3!(v) != 0 {
        // some shrink_dcache_tree() instances are waiting
        unsafe {
            (*dentry).__slate_anon_15.waiters = core::ptr::null_mut::<completion_list>();
        }
        while !::slate_support::opaque_is_null(v) {
            let r: *mut completion = unsafe { core::ptr::addr_of_mut!((*v).completion) };
            v = unsafe { (*v).next };
            unsafe { complete(r) };
        }
    }
}

fn unlink_secondary_root(dentry: *mut dentry) {
    spin_lock(unsafe { core::ptr::addr_of_mut!((*(*dentry).d_sb).s_roots_lock) });
    hlist_del_init(unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) });
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*(*dentry).d_sb).s_roots_lock) });
}

fn dentry_unlist(dentry: *mut dentry) {
    let mut next: *mut dentry = core::ptr::null_mut();
    // Inform d_walk() and shrink_dentry_list() that we are no longer
    // attached to the dentry tree
    unsafe {
        (*dentry).d_flags |= DCACHE_DENTRY_KILLED;
    }
    d_complete_waiters(dentry);
    if unlikely__2!(
        hlist_unhashed(
            unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) as *const hlist_node },
        )
    ) != 0 {
        return;
    }
    if unlikely!(IS_ROOT!(dentry)) != 0 {
        unlink_secondary_root(dentry); // secondary root goes away
        return;
    }
    __hlist_del(unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) });
    // Cursors can move around the list of children.  While we'd been
    // a normal list member, it didn't matter - ->d_sib.next would've
    // been updated.  However, from now on it won't be and for the
    // things like d_walk() it might end up with a nasty surprise.
    // Normally d_walk() doesn't care about cursors moving around -
    // ->d_lock on parent prevents that and since a cursor has no children
    // of its own, we get through it without ever unlocking the parent.
    // There is one exception, though - if we ascend from a child that
    // gets killed as soon as we unlock it, the next sibling is found
    // using the value left in its ->d_sib.next.  And if _that_
    // pointed to a cursor, and cursor got moved (e.g. by lseek())
    // before d_walk() regains parent->d_lock, we'll end up skipping
    // everything the cursor had been moved past.
    //
    // Solution: make sure that the pointer left behind in ->d_sib.next
    // points to something that won't be moving around.  I.e. skip the
    // cursors.
    while !::slate_support::opaque_is_null(unsafe { (*dentry).d_sib.next }) {
        next = unsafe { hlist_entry__3!((*dentry).d_sib.next, dentry) };
        if likely!(!((unsafe { (*next).d_flags }) & DCACHE_DENTRY_CURSOR != 0)) != 0 {
            break;
        }
        unsafe {
            (*dentry).d_sib.next = (*next).d_sib.next;
        }
    }
}

/// Prepare locking environment for killing a dentry.
/// Called under dentry->d_lock.  To proceed with eviction of a positive dentry
/// we need to get ->i_lock of the inode of that dentry as well.
/// However, ->i_lock nests outside of ->d_lock, so if trylock fails we might
/// have to drop and regain the latter.  Dentry state can change while its
/// ->d_lock is not held - it might end up getting killed, becoming busy,
/// negative, etc., so we need to be careful.
///
/// For NORCU dentries memory safety relies upon having only one call of
/// lock_for_kill() in the entire lifetime of dentry and dentry_free() being
/// called only by the caller of lock_for_kill().  That this is NORCU-specific;
/// the crucial part is that refcounts of NORCU dentries never grow once having
/// dropped to zero.
///
/// For normal dentries we can not assume that there won't be concurrent calls
/// of dentry_free() - dentry might end up being evicted by another thread
/// while we are dropping/retaking locks on the slow path.  Memory safety is
/// provided by keeping the RCU read-side critical area contiguous with
/// an explicit rcu_read_lock() scope bridging over the break in spinlock scopes.
///
/// If dentry is busy (or busy dying, or already dead), unlock dentry
/// and return false.  Otherwise, return true and have that dentry's
/// inode (if any) locked in addition to dentry itself.
fn lock_for_kill(dentry: *mut dentry) -> bool {
    let mut inode: *mut inode = unsafe { (*dentry).d_inode };
    if (unsafe { unlikely__2!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count) })
        != 0 {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        return false;
    }
    if ::slate_support::opaque_is_null(inode)
        || likely__2!(spin_trylock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) }))
            != 0 {
        return true;
    }
    // Too bad - we need to drop ->d_lock and take locks in correct order.
    //
    // To avoid breaking RCU read-side critical area when we drop ->d_lock,
    //
    // take an explicit rcu_read_lock() while we are switching locks.
    rcu_read_lock();
    loop {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        // make sure we'd locked the right inode - ->d_inode might've
        //
        // changed while we were not holding ->d_lock
        if likely!(inode == unsafe { (*dentry).d_inode }) != 0 {
            break;
        }
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
        inode = unsafe { (*dentry).d_inode };
        if ::slate_support::opaque_is_null(inode) {
            break;
        }
    }
    rcu_read_unlock();
    if likely!(
        !((unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) != 0)
    ) != 0 {
        return true;
    }
    if !::slate_support::opaque_is_null(inode) {
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    false
}

/// dentry_kill - evict a dentry
/// @dentry:	dentry to be evicted
///
/// All dentry evictions are done by this function.  The reference we are
/// passed does not contribute to the refcount; the caller had either
/// already decremented the refcount or it had never held one in the
/// first place.  @dentry->d_lock is held by the caller and dropped
/// by dentry_kill(@dentry).
///
/// We are guaranteed that nobody had called dentry_free(@dentry)
/// prior to the beginning of RCU read-side critical area we are in.
///
/// Caller must not access @dentry after the call.
///
/// If eviction of @dentry drops the last reference to its parent,
/// the reference to parent is returned to caller.  In that case
/// it is guaranteed to satisfy the requirements for dentry_kill()
/// argument - its ->d_lock is held and we are guaranteed that nobody
/// had passed it to dentry_free() prior to acquisition of its ->d_lock.
/// Otherwise %NULL is returned.
///
/// If @dentry is idle and remains such after we assemble the full
/// locking environment for eviction (see lock_for_kill() for details)
/// we mark it doomed (see lockref_mark_dead()) and proceed to detaching
/// it from any filesystem objects.  Otherwise we drop ->d_lock and
/// return %NULL.
///
/// Once @dentry is detached from the filesystem objects, we complete
/// detaching it from dentry tree. The parent, if any, gets locked
/// and its refcount is decremented; dentry is carefully removed from
/// the tree (see dentry_unlist() for details) and marked killed
/// (%DCACHE_DENTRY_KILLED set in ->d_flags).  At that point it's just
/// an inert chunk of memory, accessible only via RCU references
/// and possibly via a shrink list.  If it is not on any shrink lists,
/// we call dentry_free(), which schedules actual freeing of memory.
/// Othewise freeing is left to the owner of the shrink list in question.
fn dentry_kill(dentry: *mut dentry) -> *mut dentry {
    let mut parent: *mut dentry = core::ptr::null_mut::<dentry>();
    let mut can_free: bool = true;
    if unlikely!(!lock_for_kill(dentry)) != 0 {
        return core::ptr::null_mut::<dentry>();
    }
    // The dentry is now unrecoverably dead to the world.
    unsafe { lockref_mark_dead(core::ptr::addr_of_mut!((*dentry).d_lockref)) };
    // inform the fs via d_prune that this dentry is about to be
    // unhashed and destroyed.
    if (unsafe { (*dentry).d_flags }) & DCACHE_OP_PRUNE != 0 {
        unsafe { (*(*dentry).d_op).d_prune.unwrap()(dentry) };
    }
    if (unsafe { (*dentry).d_flags }) & DCACHE_LRU_LIST != 0 {
        if (unsafe { (*dentry).d_flags }) & DCACHE_SHRINK_LIST == 0 {
            d_lru_del(dentry);
        }
    }
    // if it was on the hash then remove it
    __d_drop(dentry);
    if !::slate_support::opaque_is_null(unsafe { (*dentry).d_inode }) {
        dentry_unlink_inode(dentry);
    } else {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64) & 0xff)
                        as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64) & 0xffff)
                        as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                        & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = if true
                && ((1i32 as i64).wrapping_neg() == 1
                    || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                (1i32 as i64).wrapping_neg() as i32
            } else {
                0
            };
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = (1i32 as i64).wrapping_neg();
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = (1i32 as i64).wrapping_neg();
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*dentry).d_op })
        && (unsafe { (*(*dentry).d_op).d_release }) != None {
        unsafe { (*(*dentry).d_op).d_release.unwrap()(dentry) };
    }
    cond_resched__19!();
    // now that it's negative, ->d_parent is stable
    if !IS_ROOT!(dentry) {
        parent = unsafe { (*dentry).d_parent };
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
    }
    unsafe {
        spin_lock_nested!(
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock),
            DENTRY_D_LOCK_NESTED as i32
        );
    }
    dentry_unlist(dentry);
    if (unsafe { (*dentry).d_flags }) & DCACHE_SHRINK_LIST != 0 {
        can_free = false;
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    if likely!(can_free) != 0 {
        dentry_free(dentry);
    }
    if !::slate_support::opaque_is_null(parent)
        && {
            let __v2: i32 = unsafe {
                (*parent).d_lockref.__slate_anon_0.__slate_anon_1.count.wrapping_sub(1)
            };
            unsafe {
                (*parent).d_lockref.__slate_anon_0.__slate_anon_1.count = __v2;
            }
            __v2 != 0
        } {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        return core::ptr::null_mut::<dentry>();
    }
    parent
}

// Decide if dentry is worth retaining.  Usually this is called with dentry
// locked; if not locked, we are more limited and might not be able to tell
// without a lock.  False in this case means "punt to locked path and recheck".
//
// In case we aren't locked, these predicates are not "stable". However, it is
// sufficient that at some point after we dropped the reference the dentry was
// hashed and the flags had the proper value. Other dentry users may have
// re-gotten a reference to the dentry and change that, but our work is done -
// we can leave the dentry around with a zero refcount.
fn retain_dentry(dentry: *mut dentry, locked: bool) -> bool {
    let mut d_flags: u32 = 0;
    kcsan_rmb!();
    kcsan_rmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    let mut __v0: u32;
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_690() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*dentry).d_flags) as *const u32,
        )
    };
    d_flags = __v0;
    // Unreachable? Nobody would be able to look it up, no point retaining
    if unlikely__2!(d_unhashed(dentry as *const dentry)) != 0 {
        return false;
    }
    // Same if it's disconnected
    if unlikely__2!(d_flags & DCACHE_DISCONNECTED) != 0 {
        return false;
    }
    // ->d_delete() might tell us not to bother, but that requires
    //
    // ->d_lock; can't decide without it
    if unlikely__2!(d_flags & DCACHE_OP_DELETE) != 0 {
        if !locked
            || (unsafe { (*(*dentry).d_op).d_delete.unwrap()(dentry as *const dentry) })
                != 0 {
            return false;
        }
    }
    // Explicitly told not to bother
    if unlikely__2!(d_flags & DCACHE_DONTCACHE) != 0 {
        return false;
    }
    // At this point it looks like we ought to keep it.  We also might
    //
    // need to do something - put it on LRU if it wasn't there already
    //
    // and mark it referenced if it was on LRU, but not marked yet.
    //
    // Unfortunately, both actions require ->d_lock, so in lockless
    //
    // case we'd have to punt rather than doing those.
    if unlikely!(!(d_flags & DCACHE_LRU_LIST != 0)) != 0 {
        if !locked {
            return false;
        }
        d_lru_add(dentry);
    } else {
        if unlikely!(!(d_flags & DCACHE_REFERENCED != 0)) != 0 {
            if !locked {
                return false;
            }
            unsafe {
                (*dentry).d_flags |= DCACHE_REFERENCED;
            }
        }
    }
    true
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_mark_dontcache")]
extern "C" fn d_mark_dontcache(inode: *mut inode) {
    let mut de: *mut dentry = core::ptr::null_mut();
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    de = unsafe {
        hlist_entry_safe!(
            (*core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)).first
        )
    };
    while !::slate_support::opaque_is_null(de) {
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*de).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        unsafe {
            (*de).d_flags |= DCACHE_DONTCACHE;
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*de).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        de = unsafe { hlist_entry_safe!((*de).__slate_anon_15.d_alias.next) };
    }
    inode_state_set(inode, I_DONTCACHE);
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_mark_dontcache_691: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode)>, *mut ()>(
        Some(d_mark_dontcache),
    )
};

/// Try to do a lockless dput(), and return whether that was successful.
///
/// If unsuccessful, we return false, having already taken the dentry lock.
/// In that case refcount is guaranteed to be zero and we have already
/// decided that it's not worth keeping around.
fn fast_dput(dentry: *mut dentry) -> bool {
    let mut ret: i32 = 0;
    // Try to decrement the lockref optimistically.
    // RCU read lock held so that dentry is guaranteed to stay around
    // even if the refcount goes down to zero.
    rcu_read_lock();
    ret = unsafe { lockref_put_return(core::ptr::addr_of_mut!((*dentry).d_lockref)) };
    // If the lockref_put_return() failed due to the lock being held
    // by somebody else, the fast path has failed. We will need to
    // get the lock, and then check the count again.
    if unlikely!(ret < 0) != 0 {
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        rcu_read_unlock();
        let mut __v0: i64;
        let __ret_warn_on: i32 = lockref_is_dead_or_zero(
            unsafe { core::ptr::addr_of_mut!((*dentry).d_lockref) as *const lockref },
        ) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "692: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 692b - ., 3; .popsection\n# {0}",
                    const 692i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_fast_dput_1,
                    sym __slate_asm_string_fast_dput_2,
                    const 949i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "693: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 693b - ., 4; .popsection\n# {0}",
                    const 693i32,
                    options(nostack, att_syntax),
                );
            }
        }
        __v0 = (__ret_warn_on != 0) as i64;
        if __v0 != 0 {
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            return true;
        }
        unsafe {
            (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count = (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count
                .wrapping_sub(1);
        }
    } else {
        // If we weren't the last ref, we're done.
        if ret != 0 {
            rcu_read_unlock();
            return true;
        }
        // Can we decide that decrement of refcount is all we needed without
        // taking the lock?  There's a very common case when it's all we need -
        // dentry looks like it ought to be retained and there's nothing else
        // to do.
        if retain_dentry(dentry, false) {
            rcu_read_unlock();
            return true;
        }
        // Either not worth retaining or we can't tell without the lock.
        // Get the lock, then.  We've already decremented the refcount to 0,
        // but we'll need to re-check the situation after getting the lock.
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        rcu_read_unlock();
        // Did somebody else grab a reference to it in the meantime, and
        // we're no longer the last user after all? Alternatively, somebody
        // else could have killed it and marked it dead. Either way, we
        // don't need to do anything else.
    }
    if (unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) != 0
        || retain_dentry(dentry, true) {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        return true;
    }
    false
}

fn finish_dput(mut dentry: *mut dentry) {
    loop {
        let __v0: *mut dentry = dentry_kill(dentry);
        dentry = __v0;
        if ::slate_support::opaque_is_null(__v0) {
            break;
        }
        if retain_dentry(dentry, true) {
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            return;
        }
    }
}

// This is dput
//
// This is complicated by the fact that we do not want to put
// dentries that are no longer on any hash chain on the unused
// list: we'd much rather just get rid of them immediately.
//
// However, that implies that we have to traverse the dentry
// tree upwards to the parents which might _also_ now be
// scheduled for deletion (it may have been only waiting for
// its last child to go away).
//
// This tail recursion is done by hand as we don't want to depend
// on the compiler to always get this right (gcc generally doesn't).
// Real recursion would eat up our stack space.
/// dput - release a dentry
/// @dentry: dentry to release
///
/// Release a dentry. This will drop the usage count and if appropriate
/// call the dentry unlink method as well as removing it from the queues and
/// releasing its resources. If the parent dentries were scheduled for release
/// they too may now get deleted.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.dput")]
extern "C" fn dput(dentry: *mut dentry) {
    if ::slate_support::opaque_is_null(dentry) {
        return;
    }
    might_sleep!();
    if likely!(fast_dput(dentry)) != 0 {
        return;
    }
    finish_dput(dentry);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_dput_694: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(dput),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_make_discardable")]
extern "C" fn d_make_discardable(dentry: *mut dentry) {
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags }) & DCACHE_PERSISTENT == 0)
        as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "695: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 695b - ., 3; .popsection\n# {0}",
                const 695i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_make_discardable_0,
                sym __slate_asm_string_d_make_discardable_1,
                const 1049i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "696: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 696b - ., 4; .popsection\n# {0}",
                const 696i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        (*dentry).d_flags &= !(DCACHE_PERSISTENT as i32) as u32;
        (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count = (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count
            .wrapping_sub(1);
    }
    finish_dput(dentry);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_make_discardable_697: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(d_make_discardable),
    )
};

// __move_to_shrink_list - try to place a dentry into a shrink list
// @dentry:	dentry to try putting into shrink list
// @list:	the list to put @dentry into.
// Returns:	true @dentry had been placed into @list, false otherwise
//
// If @dentry is idle and not already include into a shrink list, move
// it into @list and return %true; otherwise do nothing and return %false.
//
// Caller must be holding @dentry->d_lock.  There must have been no calls of
// dentry_free(@dentry) prior to the beginning of the RCU read-side critical
// area in which __move_to_shrink_list(@dentry, @list) is called.
//
// @list should be thread-private and eventually emptied by passing it to
// shrink_dentry_list().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.__move_to_shrink_list")]
extern "C" fn __move_to_shrink_list(dentry: *mut dentry, list: *mut list_head) -> bool {
    if likely!(
        !((unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) != 0)
            && !((unsafe { (*dentry).d_flags }) & DCACHE_SHRINK_LIST != 0)
    ) != 0 {
        if (unsafe { (*dentry).d_flags }) & DCACHE_LRU_LIST != 0 {
            d_lru_del(dentry);
        }
        d_shrink_add(dentry, list);
        return true;
    }
    false
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___move_to_shrink_list_698: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut list_head) -> bool>, *mut ()>(
        Some(__move_to_shrink_list),
    )
};

#[unsafe(no_mangle)]
extern "C" fn dput_to_list(dentry: *mut dentry, list: *mut list_head) {
    if likely!(fast_dput(dentry)) != 0 {
        return;
    }
    __move_to_shrink_list(dentry, list);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_dget_parent_701: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry) -> *mut dentry>, *mut ()>(
        Some(dget_parent),
    )
};

/// inode is a directory, inode->i_lock is held by the caller
fn __d_find_dir_alias(inode: *mut inode) -> *mut dentry {
    let mut alias: *mut dentry = core::ptr::null_mut();
    if hlist_empty(
        unsafe {
            core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)
                as *const hlist_head
        },
    ) != 0 {
        return core::ptr::null_mut::<dentry>();
    }
    alias = unsafe { hlist_entry__7!((*inode).__slate_anon_36.i_dentry.first, dentry) };
    unsafe { lockref_get(core::ptr::addr_of_mut!((*alias).d_lockref)) };
    alias
}

fn __d_find_any_alias(inode: *mut inode) -> *mut dentry {
    let mut alias: *mut dentry = core::ptr::null_mut();
    if hlist_empty(
        unsafe {
            core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)
                as *const hlist_head
        },
    ) != 0 {
        return core::ptr::null_mut::<dentry>();
    }
    alias = unsafe {
        hlist_entry_safe!(
            (*core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)).first
        )
    };
    while !::slate_support::opaque_is_null(alias) {
        if dget_alias_ilocked(alias) {
            return alias;
        }
        alias = unsafe { hlist_entry_safe!((*alias).__slate_anon_15.d_alias.next) };
    }
    core::ptr::null_mut::<dentry>()
}

/// d_find_any_alias - find any alias for a given inode
/// @inode: inode to find an alias for
///
/// If any aliases exist for the given inode, take and return a
/// reference for one of them.  If no aliases exist, return %NULL.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_find_any_alias")]
extern "C" fn d_find_any_alias(inode: *mut inode) -> *mut dentry {
    let mut de: *mut dentry = core::ptr::null_mut();
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    de = __d_find_any_alias(inode);
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    de
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_find_any_alias_702: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode) -> *mut dentry>, *mut ()>(
        Some(d_find_any_alias),
    )
};

fn __d_find_alias(inode: *mut inode) -> *mut dentry {
    let mut alias: *mut dentry = core::ptr::null_mut();
    if unsafe { S_ISDIR!((*inode).i_mode) } {
        return __d_find_dir_alias(inode);
    }
    alias = unsafe {
        hlist_entry_safe!(
            (*core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)).first
        )
    };
    while !::slate_support::opaque_is_null(alias) {
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*alias).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        if d_unhashed(alias as *const dentry) == 0 {
            dget_dlock(alias);
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*alias).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            return alias;
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*alias).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        alias = unsafe { hlist_entry_safe!((*alias).__slate_anon_15.d_alias.next) };
    }
    core::ptr::null_mut::<dentry>()
}

/// d_find_alias - grab a hashed alias of inode
/// @inode: inode in question
///
/// If inode has a hashed alias, or is a directory and has any alias,
/// acquire the reference to alias and return it. Otherwise return NULL.
/// Notice that if inode is a directory there can be only one alias and
/// it can be unhashed only if it has no children, or if it is the root
/// of a filesystem, or if the directory was renamed and d_revalidate
/// was the first vfs operation to notice.
///
/// If the inode has an IS_ROOT, DCACHE_DISCONNECTED alias, then prefer
/// any other hashed alias over that one.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_find_alias")]
extern "C" fn d_find_alias(inode: *mut inode) -> *mut dentry {
    let mut de: *mut dentry = core::ptr::null_mut::<dentry>();
    if hlist_empty(
        unsafe {
            core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)
                as *const hlist_head
        },
    ) == 0 {
        spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
        de = __d_find_alias(inode);
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    }
    de
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_find_alias_703: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode) -> *mut dentry>, *mut ()>(
        Some(d_find_alias),
    )
};

/// Caller MUST be holding rcu_read_lock() and be guaranteed
/// that inode won't get freed until rcu_read_unlock().
#[unsafe(no_mangle)]
extern "C" fn d_find_alias_rcu(inode: *mut inode) -> *mut dentry {
    let l: *mut hlist_head = unsafe {
        core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)
    };
    let mut de: *mut dentry = core::ptr::null_mut::<dentry>();
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    // ->i_dentry and ->i_rcu are colocated, but the latter won't be
    //
    // used without having I_FREEING set, which means no aliases left
    if ((inode_state_read(inode) & I_FREEING == 0
        && hlist_empty(l as *const hlist_head) == 0) as i64) != 0 {
        if unsafe { S_ISDIR!((*inode).i_mode) } {
            de = unsafe { hlist_entry__7!((*l).first, dentry) };
        } else {
            de = unsafe { hlist_entry_safe!((*l).first) };
            while !::slate_support::opaque_is_null(de) {
                if d_unhashed(de as *const dentry) == 0 {
                    break;
                }
                de = unsafe { hlist_entry_safe!((*de).__slate_anon_15.d_alias.next) };
            }
        }
    }
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    de
}

/// 	Try to kill dentries associated with this inode.
/// WARNING: you must own a reference to inode.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_prune_aliases")]
extern "C" fn d_prune_aliases(inode: *mut inode) {
    let mut dispose: list_head = list_head::ZERO;
    dispose = list_head {
        next: core::ptr::addr_of_mut!(dispose),
        prev: core::ptr::addr_of_mut!(dispose),
    };
    let mut dentry: *mut dentry = core::ptr::null_mut();
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    dentry = unsafe {
        hlist_entry_safe!(
            (*core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry)).first
        )
    };
    while !::slate_support::opaque_is_null(dentry) {
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        if likely!(!((unsafe { (*dentry).d_flags }) & DCACHE_NORCU != 0)) != 0 {
            __move_to_shrink_list(dentry, core::ptr::addr_of_mut!(dispose));
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        dentry = unsafe { hlist_entry_safe!((*dentry).__slate_anon_15.d_alias.next) };
    }
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    shrink_dentry_list(core::ptr::addr_of_mut!(dispose));
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_prune_aliases_704: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode)>, *mut ()>(
        Some(d_prune_aliases),
    )
};

fn shrink_kill(mut victim: *mut dentry) {
    loop {
        let __v0: *mut dentry = dentry_kill(victim);
        victim = __v0;
        if ::slate_support::opaque_is_null(__v0) {
            break;
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.shrink_dentry_list")]
extern "C" fn shrink_dentry_list(list: *mut list_head) {
    while list_empty(list as *const list_head) == 0 {
        let mut dentry: *mut dentry = core::ptr::null_mut();
        dentry = unsafe { list_entry__27!((*list).prev, dentry) };
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        d_shrink_del(dentry);
        if unlikely__2!((unsafe { (*dentry).d_flags }) & DCACHE_DENTRY_KILLED) != 0 {
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            dentry_free(dentry);
            continue;
        }
        shrink_kill(dentry);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_shrink_dentry_list_705: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut list_head)>, *mut ()>(
        Some(shrink_dentry_list),
    )
};

#[unsafe(link_section = ".text.slate_distinct.dcache.dentry_lru_isolate")]
extern "C" fn dentry_lru_isolate(
    item: *mut list_head,
    lru: *mut list_lru_one,
    arg: *mut (),
) -> u32 {
    let freeable: *mut list_head = arg as *mut list_head;
    let dentry: *mut dentry = container_of__13!(item, dentry);
    // we are inverting the lru lock/dentry->d_lock here,
    // so use a trylock. If we fail to get the lock, just skip
    // it
    if spin_trylock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    ) == 0 {
        return LRU_SKIP;
    }
    // Referenced dentries are still in use. If they have active
    // counts, just remove them from the LRU. Otherwise give them
    // another pass through the LRU.
    if (unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) != 0 {
        d_lru_isolate(lru, dentry);
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        return LRU_REMOVED;
    }
    if (unsafe { (*dentry).d_flags }) & DCACHE_REFERENCED != 0 {
        unsafe {
            (*dentry).d_flags &= !(DCACHE_REFERENCED as i32) as u32;
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        // The list move itself will be made by the common LRU code. At
        // this point, we've dropped the dentry->d_lock but keep the
        // lru lock. This is safe to do, since every list movement is
        // protected by the lru lock even if both locks are held.
        //
        // This is guaranteed by the fact that all LRU management
        // functions are intermediated by the LRU API calls like
        // list_lru_add_obj and list_lru_del_obj. List movement in this file
        // only ever occur through this functions or through callbacks
        // like this one, that are called from the LRU API.
        //
        // The only exceptions to this are functions like
        // shrink_dentry_list, and code that first checks for the
        // DCACHE_SHRINK_LIST flag.  Those are guaranteed to be
        // operating only with stack provided lists after they are
        // properly isolated from the main list.  It is thus, always a
        // local access.
        return LRU_ROTATE;
    }
    d_lru_shrink_move(lru, dentry, freeable);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    LRU_REMOVED
}

/// prune_dcache_sb - shrink the dcache
/// @sb: superblock
/// @sc: shrink control, passed to list_lru_shrink_walk()
///
/// Attempt to shrink the superblock dcache LRU by @sc->nr_to_scan entries. This
/// is done when we need more memory and called from the superblock shrinker
/// function.
///
/// This function may fail to free any resources if all the dentries are in
/// use.
#[unsafe(no_mangle)]
extern "C" fn prune_dcache_sb(sb: *mut super_block, sc: *mut shrink_control) -> i64 {
    let mut dispose: list_head = list_head::ZERO;
    dispose = list_head {
        next: core::ptr::addr_of_mut!(dispose),
        prev: core::ptr::addr_of_mut!(dispose),
    };
    let mut freed: i64 = 0;
    freed = list_lru_shrink_walk(
        unsafe { core::ptr::addr_of_mut!((*sb).s_dentry_lru) },
        sc,
        Some(dentry_lru_isolate),
        core::ptr::addr_of_mut!(dispose) as *mut (),
    ) as i64;
    shrink_dentry_list(core::ptr::addr_of_mut!(dispose));
    freed
}

#[unsafe(link_section = ".text.slate_distinct.dcache.dentry_lru_isolate_shrink")]
extern "C" fn dentry_lru_isolate_shrink(
    item: *mut list_head,
    lru: *mut list_lru_one,
    arg: *mut (),
) -> u32 {
    let freeable: *mut list_head = arg as *mut list_head;
    let dentry: *mut dentry = container_of__13!(item, dentry);
    // we are inverting the lru lock/dentry->d_lock here,
    // so use a trylock. If we fail to get the lock, just skip
    // it
    if spin_trylock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    ) == 0 {
        return LRU_SKIP;
    }
    d_lru_shrink_move(lru, dentry, freeable);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    LRU_REMOVED
}

/// shrink_dcache_sb - shrink dcache for a superblock
/// @sb: superblock
///
/// Shrink the dcache for the specified super block. This is used to free
/// the dcache before unmounting a file system.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.shrink_dcache_sb")]
extern "C" fn shrink_dcache_sb(sb: *mut super_block) {
    loop {
        let mut dispose: list_head = list_head::ZERO;
        dispose = list_head {
            next: core::ptr::addr_of_mut!(dispose),
            prev: core::ptr::addr_of_mut!(dispose),
        };
        list_lru_walk(
            unsafe { core::ptr::addr_of_mut!((*sb).s_dentry_lru) },
            Some(dentry_lru_isolate_shrink),
            core::ptr::addr_of_mut!(dispose) as *mut (),
            1024u64,
        );
        shrink_dentry_list(core::ptr::addr_of_mut!(dispose));
        if list_lru_count(unsafe { core::ptr::addr_of_mut!((*sb).s_dentry_lru) }) <= 0 {
            break;
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_shrink_dcache_sb_706: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut super_block)>, *mut ()>(
        Some(shrink_dcache_sb),
    )
};

// enum d_walk_ret - action to take during tree walk
// @D_WALK_CONTINUE:	continue walk
// @D_WALK_QUIT:	quit walk
// @D_WALK_NORETRY:	quit when retry is needed
// @D_WALK_SKIP:	skip this dentry and its children
/// d_walk - walk the dentry tree
/// @parent:	start of walk
/// @data:	data passed to @enter() and @finish()
/// @enter:	callback when first entering the dentry
///
/// The @enter() callbacks are called with d_lock held.
fn d_walk(
    parent: *mut dentry,
    data: *mut (),
    enter: Option<unsafe extern "C" fn(*mut (), *mut dentry) -> u32>,
) {
    let mut this_parent: *mut dentry = core::ptr::null_mut();
    let mut dentry: *mut dentry = core::ptr::null_mut();
    let mut seq: u32 = 0;
    let mut ret: u32 = 0;
    let mut retry: bool = true;
    loop {
        read_seqbegin_or_lock(
            unsafe { core::ptr::addr_of_mut!(rename_lock.0) },
            core::ptr::addr_of_mut!(seq) as *mut i32,
        );
        this_parent = parent;
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*this_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        '__slate_break_0: {
            '__slate_break_1: {
                if unlikely__2!(
                    (unsafe { (*this_parent).d_flags }) & DCACHE_DENTRY_CURSOR
                ) == 0 {
                    ret = unsafe { enter.unwrap()(data, this_parent) };
                    match ret {
                        D_WALK_CONTINUE => {}
                        D_WALK_QUIT | D_WALK_SKIP => {
                            break '__slate_break_1;
                        }
                        D_WALK_NORETRY => {
                            retry = false;
                        }
                        _ => {}
                    }
                    let mut __slate_state: usize = 19usize;
                    '__slate_dispatch: loop {
                        match __slate_state {
                            7 => {
                                '__slate_loop_7: loop {
                                    '__slate_loop_7: loop {
                                        if this_parent != parent {
                                            dentry = this_parent;
                                            this_parent = unsafe { (*dentry).d_parent };
                                            rcu_read_lock();
                                            spin_unlock(
                                                unsafe {
                                                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                                },
                                            );
                                            spin_lock(
                                                unsafe {
                                                    core::ptr::addr_of_mut!((*this_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                                },
                                            );
                                            rcu_read_unlock();
                                            // might go back up the wrong parent if we have had a rename.
                                            if need_seqretry(
                                                unsafe { core::ptr::addr_of_mut!(rename_lock.0) },
                                                seq as i32,
                                            ) != 0 {
                                                break '__slate_break_0;
                                            } else {
                                                // go into the first sibling still alive
                                                dentry = unsafe {
                                                    hlist_entry_safe__2!((*dentry).d_sib.next)
                                                };
                                                if !::slate_support::opaque_is_null(dentry) {
                                                    loop {
                                                        if likely!(
                                                            !((unsafe { (*dentry).d_flags }) & DCACHE_DENTRY_KILLED
                                                                != 0)
                                                        ) != 0 {
                                                            if !::slate_support::opaque_is_null(dentry) {
                                                                __slate_state = 18usize;
                                                                continue '__slate_dispatch;
                                                            } else {
                                                                // All done at this level ... ascend and resume the search.
                                                                continue '__slate_loop_7;
                                                            }
                                                        } else {
                                                            dentry = unsafe {
                                                                hlist_entry_safe__2!((*dentry).d_sib.next)
                                                            };
                                                            if !::slate_support::opaque_is_null(dentry) {
                                                                continue;
                                                            } else {
                                                                continue '__slate_loop_7;
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    continue '__slate_loop_7;
                                                }
                                            }
                                        } else {
                                            break '__slate_dispatch;
                                        }
                                    }
                                }
                            }
                            18 => {
                                loop {
                                    if unlikely__2!(
                                        (unsafe { (*dentry).d_flags }) & DCACHE_DENTRY_CURSOR
                                    ) != 0 {
                                        dentry = unsafe {
                                            hlist_entry_safe__2!((*dentry).d_sib.next)
                                        };
                                        if !::slate_support::opaque_is_null(dentry) {
                                            continue;
                                        } else {
                                            // All done at this level ... ascend and resume the search.
                                            __slate_state = 7usize;
                                            continue '__slate_dispatch;
                                        }
                                    } else {
                                        unsafe {
                                            spin_lock_nested!(
                                                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock),
                                                DENTRY_D_LOCK_NESTED as i32
                                            );
                                        }
                                        ret = unsafe { enter.unwrap()(data, dentry) };
                                        if ret != D_WALK_CONTINUE {
                                            if ret == D_WALK_QUIT {
                                                spin_unlock(
                                                    unsafe {
                                                        core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                                    },
                                                );
                                                break '__slate_break_1;
                                            } else {
                                                if ret == D_WALK_NORETRY {
                                                    retry = false;
                                                } else {
                                                    if ret == D_WALK_SKIP {
                                                        spin_unlock(
                                                            unsafe {
                                                                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                                            },
                                                        );
                                                        dentry = unsafe {
                                                            hlist_entry_safe__2!((*dentry).d_sib.next)
                                                        };
                                                        if !::slate_support::opaque_is_null(dentry) {
                                                            continue;
                                                        } else {
                                                            // All done at this level ... ascend and resume the search.
                                                            __slate_state = 7usize;
                                                            continue '__slate_dispatch;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if hlist_empty(
                                        unsafe {
                                            core::ptr::addr_of_mut!((*dentry).d_children)
                                                as *const hlist_head
                                        },
                                    ) == 0 {
                                        spin_unlock(
                                            unsafe {
                                                core::ptr::addr_of_mut!((*this_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                            },
                                        );
                                        spin_release!();
                                        this_parent = dentry;
                                        spin_acquire!();
                                        __slate_state = 19usize;
                                        continue '__slate_dispatch;
                                    } else {
                                        spin_unlock(
                                            unsafe {
                                                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                            },
                                        );
                                        dentry = unsafe {
                                            hlist_entry_safe__2!((*dentry).d_sib.next)
                                        };
                                        if !::slate_support::opaque_is_null(dentry) {
                                            continue;
                                        } else {
                                            // All done at this level ... ascend and resume the search.
                                            __slate_state = 7usize;
                                            continue '__slate_dispatch;
                                        }
                                    }
                                }
                            }
                            19 => {
                                dentry = d_first_child(this_parent as *const dentry);
                                if !::slate_support::opaque_is_null(dentry) {
                                    __slate_state = 18usize;
                                    continue '__slate_dispatch;
                                } else {
                                    // All done at this level ... ascend and resume the search.
                                    __slate_state = 7usize;
                                    continue '__slate_dispatch;
                                }
                            }
                            _ => {
                                unsafe { core::hint::unreachable_unchecked() };
                            }
                        }
                    }
                    if need_seqretry(
                        unsafe { core::ptr::addr_of_mut!(rename_lock.0) },
                        seq as i32,
                    ) != 0 {
                        break '__slate_break_0;
                    }
                }
            }
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*this_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            done_seqretry(unsafe { core::ptr::addr_of_mut!(rename_lock.0) }, seq as i32);
            return;
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*this_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        if unlikely__2!(seq & 1) != 0 {
            unsafe {
                core::arch::asm!(
                    "707: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 707b - ., 3; .popsection\n# {0}",
                    const 707i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                    sym __slate_asm_string_d_walk_12,
                    sym __slate_asm_string_d_walk_13,
                    const 1533i32,
                    const 0i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            unsafe { core::hint::unreachable_unchecked() };
        }
        if !retry {
            return;
        }
        seq = 1;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct check_mount {
    mnt: *mut vfsmount,
    mounted: u32,
}

/// locks: mount_locked_reader && dentry->d_lock
#[unsafe(link_section = ".text.slate_distinct.dcache.path_check_mount")]
extern "C" fn path_check_mount(data: *mut (), dentry: *mut dentry) -> u32 {
    let info: *mut check_mount = data as *mut check_mount;
    let path: path = path {
        mnt: unsafe { (*info).mnt },
        dentry: dentry,
    };
    if likely!(!d_mountpoint(dentry as *const dentry)) != 0 {
        return D_WALK_CONTINUE;
    }
    if __path_is_mountpoint(&path) {
        unsafe {
            (*info).mounted = 1;
        }
        return D_WALK_QUIT;
    }
    D_WALK_CONTINUE
}

/// path_has_submounts - check for mounts over a dentry in the
///                      current namespace.
/// @parent: path to check.
///
/// Return true if the parent or its subdirectories contain
/// a mount point in the current namespace.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.path_has_submounts")]
extern "C" fn path_has_submounts(parent: *const path) -> i32 {
    let mut data: check_mount = {
        let mut __t0: check_mount = unsafe { core::mem::zeroed() };
        __t0.mnt = unsafe { (*parent).mnt };
        __t0.mounted = 0u32;
        __t0
    };
    let mut __UNIQUE_ID_guard_708: __SlateRecord_mount_h_168 = class_mount_locked_reader_constructor();
    let __slate_cleanup_ptr_0 = core::ptr::addr_of_mut!(__UNIQUE_ID_guard_708) as *mut _;
    let __slate_cleanup_0 = ::slate_support::Guard(
        &mut || class_mount_locked_reader_destructor(__slate_cleanup_ptr_0 as *mut _),
    );
    d_walk(
        unsafe { (*parent).dentry },
        core::ptr::addr_of_mut!(data) as *mut (),
        Some(path_check_mount),
    );
    data.mounted as i32
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_path_has_submounts_709: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const path) -> i32>, *mut ()>(
        Some(path_has_submounts),
    )
};

/// Called by mount code to set a mountpoint and check if the mountpoint is
/// reachable (e.g. NFS can unhash a directory dentry and then the complete
/// subtree can become unreachable).
///
/// Only one of d_invalidate() and d_set_mounted() must succeed.  For
/// this reason take rename_lock and d_lock on dentry and ancestors.
#[unsafe(no_mangle)]
extern "C" fn d_set_mounted(dentry: *mut dentry) -> i32 {
    let mut p: *mut dentry = core::ptr::null_mut();
    let mut ret: i32 = ENOENT.wrapping_neg();
    read_seqlock_excl(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
    '__slate_break_0: {
        p = unsafe { (*dentry).d_parent };
        while !IS_ROOT!(p) {
            // Need exclusion wrt. d_invalidate()
            spin_lock(
                unsafe {
                    core::ptr::addr_of_mut!((*p).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            if unlikely__2!(d_unhashed(p as *const dentry)) != 0 {
                spin_unlock(
                    unsafe {
                        core::ptr::addr_of_mut!((*p).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                    },
                );
                break '__slate_break_0;
            }
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*p).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            p = unsafe { (*p).d_parent };
        }
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        if d_unlinked(dentry as *const dentry) == 0 {
            ret = EBUSY.wrapping_neg();
            if !d_mountpoint(dentry as *const dentry) {
                unsafe {
                    (*dentry).d_flags |= DCACHE_MOUNTED;
                }
                ret = 0;
            }
        }
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
    }
    read_sequnlock_excl(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
    ret
}

// Search the dentry child list of the specified parent,
// and move any unused dentries to the end of the unused
// list for prune_dcache(). We descend to the next level
// whenever the d_children list is non-empty and continue
// searching.
//
// It returns zero iff there are no unused children,
// otherwise  it returns the number of children moved to
// the end of the unused list. This may not be the total
// number of unused children, because select_parent can
// drop the lock and return early due to latency
// constraints.
#[repr(C)]
#[derive(Clone, Copy)]
struct select_data {
    start: *mut dentry,
    __slate_anon_1: __SlateRecord_dcache_c_1632,
    dispose: list_head,
}

#[unsafe(link_section = ".text.slate_distinct.dcache.select_collect")]
extern "C" fn select_collect(_data__0: *mut (), dentry: *mut dentry) -> u32 {
    let data: *mut select_data = _data__0 as *mut select_data;
    let mut ret: u32 = D_WALK_CONTINUE;
    if (unsafe { (*data).start }) != dentry {
        if lockref_is_dead_or_zero(
            unsafe { core::ptr::addr_of_mut!((*dentry).d_lockref) as *const lockref },
        ) {
            __move_to_shrink_list(
                dentry,
                unsafe { core::ptr::addr_of_mut!((*data).dispose) },
            );
            unsafe {
                (*data).__slate_anon_1.found = (*data).__slate_anon_1.found
                    .wrapping_add(1);
            }
        }
        // We can return to the caller if we have found some (this
        // ensures forward progress). We'll be coming back to find
        // the rest.
        if list_empty(
            unsafe { core::ptr::addr_of_mut!((*data).dispose) as *const list_head },
        ) == 0 {
            ret = (if need_resched() {
                D_WALK_QUIT as i32
            } else {
                D_WALK_NORETRY as i32
            }) as u32;
        }
    }
    ret
}

#[unsafe(link_section = ".text.slate_distinct.dcache.select_collect_umount")]
extern "C" fn select_collect_umount(_data__0: *mut (), dentry: *mut dentry) -> u32 {
    if (unsafe { (*dentry).d_flags }) & DCACHE_PERSISTENT != 0 {
        unsafe {
            (*dentry).d_flags &= !(DCACHE_PERSISTENT as i32) as u32;
            (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count = (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count
                .wrapping_sub(1);
        }
    }
    select_collect(_data__0, dentry)
}

#[unsafe(link_section = ".text.slate_distinct.dcache.select_collect2")]
extern "C" fn select_collect2(_data__0: *mut (), dentry: *mut dentry) -> u32 {
    let data: *mut select_data = _data__0 as *mut select_data;
    let mut ret: u32 = D_WALK_CONTINUE;
    if (unsafe { (*data).start }) != dentry {
        if lockref_is_dead_or_zero(
            unsafe { core::ptr::addr_of_mut!((*dentry).d_lockref) as *const lockref },
        ) {
            if !__move_to_shrink_list(
                dentry,
                unsafe { core::ptr::addr_of_mut!((*data).dispose) },
            ) {
                // We need an enter RCU read-side critical area that
                // would extend past the return from d_walk() and
                // we are in the scope of ->d_lock that will terminate
                // before that, so we use rcu_read_lock() to bridge
                // over to the scope of ->d_lock in d_walk() caller.
                // The scope of rcu_read_lock() spans from here to
                // paired rcu_read_unlock() in shrink_dcache_tree().
                rcu_read_lock();
                unsafe {
                    (*data).__slate_anon_1.victim = dentry;
                }
                return D_WALK_QUIT;
            }
        }
        // We can return to the caller if we have found some (this
        // ensures forward progress). We'll be coming back to find
        // the rest.
        if list_empty(
            unsafe { core::ptr::addr_of_mut!((*data).dispose) as *const list_head },
        ) == 0 {
            ret = (if need_resched() {
                D_WALK_QUIT as i32
            } else {
                D_WALK_NORETRY as i32
            }) as u32;
        }
    }
    ret
}

/// shrink_dcache_tree - prune dcache
/// @parent: parent of entries to prune
/// @for_umount: true if we want to unpin the persistent ones
///
/// Prune the dcache to remove unused children of the parent dentry.
fn shrink_dcache_tree(parent: *mut dentry, for_umount: bool) {
    loop {
        let mut wait: completion_list = completion_list::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(wait) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize)
            };
        }
        let mut need_wait: bool = false;
        let mut data: select_data = {
            let mut __t0: select_data = unsafe { core::mem::zeroed() };
            __t0.start = parent;
            __t0
        };
        INIT_LIST_HEAD(core::ptr::addr_of_mut!(data.dispose));
        d_walk(
            parent,
            core::ptr::addr_of_mut!(data) as *mut (),
            {
                let __t1: Option<unsafe extern "C" fn(*mut (), *mut dentry) -> u32> = if for_umount {
                    Some(select_collect_umount)
                } else {
                    Some(select_collect)
                };
                __t1
            },
        );
        if list_empty(core::ptr::addr_of_mut!(data.dispose) as *const list_head) == 0 {
            shrink_dentry_list(core::ptr::addr_of_mut!(data.dispose));
            continue;
        }
        cond_resched__12!();
        if (unsafe { data.__slate_anon_1.found }) == 0 {
            break;
        }
        data.__slate_anon_1.victim = core::ptr::null_mut::<dentry>();
        d_walk(parent, core::ptr::addr_of_mut!(data) as *mut (), Some(select_collect2));
        if !::slate_support::opaque_is_null(unsafe { data.__slate_anon_1.victim }) {
            let v: *mut dentry = unsafe { data.__slate_anon_1.victim };
            // select_collect2() has picked a dentry that was
            // either dying or on a shrink list and arranged
            // for it to be returned to us.  We are still in
            // the RCU read-side critical area started there
            // (rcu_read_lock() scope opened in select_collect2()),
            // so dentry couldn't have been freed yet, but its
            // state might've changed since we dropped ->d_lock
            // on the way out.  Switch over to ->d_lock scope
            // and recheck the dentry state.
            spin_lock(
                unsafe {
                    core::ptr::addr_of_mut!((*v).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            rcu_read_unlock();
            if unlikely!(
                lockref_is_dead(
                    unsafe { core::ptr::addr_of_mut!((*v).d_lockref) as *const lockref },
                )
            ) != 0 {
                // It's doomed; if it isn't dead yet, notify us
                //
                // once it becomes invisible to d_walk().
                need_wait = d_add_waiter(v, core::ptr::addr_of_mut!(wait));
                spin_unlock(
                    unsafe {
                        core::ptr::addr_of_mut!((*v).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                    },
                );
            } else {
                shrink_kill(v);
            }
        }
        shrink_dentry_list(core::ptr::addr_of_mut!(data.dispose));
        if unlikely!(need_wait) != 0 {
            unsafe { wait_for_completion(core::ptr::addr_of_mut!(wait.completion)) };
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.shrink_dcache_parent")]
extern "C" fn shrink_dcache_parent(parent: *mut dentry) {
    shrink_dcache_tree(parent, false);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_shrink_dcache_parent_710: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(shrink_dcache_parent),
    )
};

#[unsafe(link_section = ".text.slate_distinct.dcache.umount_check")]
extern "C" fn umount_check(_data__0: *mut (), dentry: *mut dentry) -> u32 {
    // it has busy descendents; complain about those instead
    if hlist_empty(
        unsafe { core::ptr::addr_of_mut!((*dentry).d_children) as *const hlist_head },
    ) == 0 {
        return D_WALK_CONTINUE;
    }
    // root with refcount 1 is fine
    if dentry == (_data__0 as *mut dentry)
        && (unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) == 1 {
        return D_WALK_CONTINUE;
    }
    let __ret_warn_on: i32 = true as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"BUG: Dentry %p{i=%llx,n=%pd}  still in use (%d) [unmount of %s %s]\n"
                    .as_ptr() as *const u8,
                dentry,
                if !::slate_support::opaque_is_null((*dentry).d_inode) {
                    (*(*dentry).d_inode).i_ino
                } else {
                    0i32 as u64
                },
                dentry,
                (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count,
                (*(*(*dentry).d_sb).s_type).name,
                (*(*dentry).d_sb).s_id.as_mut_ptr(),
            )
        };
        let mut __v0: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v0 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v1: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_umount_check_2,
                sym __slate_asm_string_umount_check_3,
                const 1789i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v1 = bug;
        unsafe {
            __v0
                .unwrap()(
                __v1,
                dentry,
                if !::slate_support::opaque_is_null((*dentry).d_inode) {
                    (*(*dentry).d_inode).i_ino
                } else {
                    0i32 as u64
                },
                dentry,
                (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count,
                (*(*(*dentry).d_sb).s_type).name,
                (*(*dentry).d_sb).s_id.as_mut_ptr(),
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    (__ret_warn_on != 0) as i64;
    D_WALK_CONTINUE
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_711: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn do_one_tree(dentry: *mut dentry) {
    shrink_dcache_tree(dentry, true);
    d_walk(dentry, dentry as *mut (), Some(umount_check));
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    __d_drop(dentry);
    // A busy root survives the dput() below so don't leave it on ->s_roots.
    if unlikely!(
        !(hlist_unhashed(
            unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) as *const hlist_node },
        ) != 0)
    ) != 0 {
        unlink_secondary_root(dentry);
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    dput(dentry);
}

/// destroy the dentries attached to a superblock on unmounting
#[unsafe(no_mangle)]
extern "C" fn shrink_dcache_for_umount(sb: *mut super_block) {
    let mut dentry: *mut dentry = core::ptr::null_mut();
    rwsem_assert_held_write(
        unsafe { core::ptr::addr_of_mut!((*sb).s_umount) as *const rw_semaphore },
    );
    dentry = unsafe { (*sb).s_root };
    unsafe {
        (*sb).s_root = core::ptr::null_mut::<dentry>();
    }
    do_one_tree(dentry);
    loop {
        spin_lock(unsafe { core::ptr::addr_of_mut!((*sb).s_roots_lock) });
        dentry = unsafe { hlist_entry_safe__5!((*sb).s_roots.first, dentry) };
        if ::slate_support::opaque_is_null(dentry) {
            spin_unlock(unsafe { core::ptr::addr_of_mut!((*sb).s_roots_lock) });
            break;
        }
        rcu_read_lock();
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*sb).s_roots_lock) });
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        rcu_read_unlock();
        if unlikely!(
            lockref_is_dead(
                unsafe { core::ptr::addr_of_mut!((*dentry).d_lockref) as *const lockref },
            )
        ) != 0 {
            let mut wait: completion_list = completion_list::ZERO;
            {
                let __slate_auto_bytes = (core::ptr::addr_of_mut!(wait) as *mut _)
                    as *mut u8;
                unsafe {
                    core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 40usize)
                };
            }
            let need_wait: bool = d_add_waiter(dentry, core::ptr::addr_of_mut!(wait));
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            if need_wait {
                unsafe { wait_for_completion(core::ptr::addr_of_mut!(wait.completion)) };
            }
        } else {
            dget_dlock(dentry);
            spin_unlock(
                unsafe {
                    core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            do_one_tree(dentry);
        }
    }
}

#[unsafe(link_section = ".text.slate_distinct.dcache.find_submount")]
extern "C" fn find_submount(_data__0: *mut (), dentry: *mut dentry) -> u32 {
    let victim: *mut *mut dentry = _data__0 as *mut *mut dentry;
    if d_mountpoint(dentry as *const dentry) {
        unsafe {
            *victim = dget_dlock(dentry);
        }
        return D_WALK_QUIT;
    }
    D_WALK_CONTINUE
}

/// d_invalidate - detach submounts, prune dcache, and drop
/// @dentry: dentry to invalidate (aka detach, prune and drop)
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_invalidate")]
extern "C" fn d_invalidate(dentry: *mut dentry) {
    let mut had_submounts: bool = false;
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    if d_unhashed(dentry as *const dentry) != 0 {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        return;
    }
    __d_drop(dentry);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    // Negative dentries can be dropped without further checks
    if ::slate_support::opaque_is_null(unsafe { (*dentry).d_inode }) {
        return;
    }
    shrink_dcache_parent(dentry);
    loop {
        let mut victim: *mut dentry = core::ptr::null_mut::<dentry>();
        d_walk(dentry, core::ptr::addr_of_mut!(victim) as *mut (), Some(find_submount));
        if ::slate_support::opaque_is_null(victim) {
            if had_submounts {
                shrink_dcache_parent(dentry);
            }
            return;
        }
        had_submounts = true;
        detach_mounts(victim);
        dput(victim);
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_invalidate_712: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(d_invalidate),
    )
};

// __d_alloc - allocate a dcache entry
// @sb: filesystem it will belong to
// @name: qstr of the name
//
// Allocates a dentry. It returns %NULL if there is insufficient memory
// available. On a success the dentry is returned. The name passed in is
// copied and the copy passed in may be reused after this call.
fn __d_alloc(sb: *mut super_block, mut name: *const qstr) -> *mut dentry {
    let mut __slate_compound_7: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_8: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_9: u64 = unsafe { core::mem::zeroed() };
    let mut dentry: *mut dentry = core::ptr::null_mut();
    let mut dname: *mut u8 = core::ptr::null_mut();
    let mut err: i32 = 0;
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        let mut __v2: *mut kmem_cache;
        let mut __ret: *mut kmem_cache = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___dentry_cache,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                lateout(reg) __ret,
                const 81985529216486895u64,
                const 8u64,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v2 = __ret;
        _res = unsafe {
            kmem_cache_alloc_lru_noprof(
                __v2,
                core::ptr::addr_of_mut!((*sb).s_dentry_lru),
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
        alloc_tag_restore!();
    } else {
        let mut __v3: *mut kmem_cache;
        let mut __ret: *mut kmem_cache = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___dentry_cache,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                lateout(reg) __ret,
                const 81985529216486895u64,
                const 8u64,
                options(pure, nomem, nostack, att_syntax),
            );
        }
        __v3 = __ret;
        _res = unsafe {
            kmem_cache_alloc_lru_noprof(
                __v3,
                core::ptr::addr_of_mut!((*sb).s_dentry_lru),
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            )
        };
    }
    __v1 = _res;
    __v0 = __v1;
    dentry = __v0 as *mut dentry;
    if ::slate_support::opaque_is_null(dentry) {
        return core::ptr::null_mut::<dentry>();
    }
    // We guarantee that the inline name is always NUL-terminated.
    // This way the memcpy() done by the name switching in rename
    // will still always have a NUL at the end, even if we might
    // be overwriting an internal NUL character
    unsafe {
        *(*dentry).d_shortname.string
            .as_mut_ptr()
            .wrapping_offset(
                5u64.wrapping_mul(core::mem::size_of::<u64>() as u64).wrapping_sub(1)
                    as isize,
            ) = 0;
    }
    // Racy __d_lookup_rcu() walk may read past the NUL; harmless
    kmsan_unpoison_memory(
        unsafe { (*dentry).d_shortname.string.as_mut_ptr() as *const () },
        5u64.wrapping_mul(core::mem::size_of::<u64>() as u64),
    );
    if unlikely!(name.is_null()) != 0 {
        name = core::ptr::addr_of!(slash_name.0);
        dname = unsafe { (*dentry).d_shortname.string.as_mut_ptr() };
    } else {
        if (unsafe { (*name).__slate_anon_0.__slate_anon_0.len as u64 })
            > 5u64.wrapping_mul(core::mem::size_of::<u64>() as u64).wrapping_sub(1) {
            let mut p: *mut external_name = core::ptr::null_mut();
            let mut __v4: *mut external_name;
            let __count: u64 = unsafe {
                (*name).__slate_anon_0.__slate_anon_0.len.wrapping_add(1) as u64
            };
            let __obj_size: u64 = struct_size_t__9!(__count);
            let mut __v5: *mut ();
            let mut __v6: *mut ();
            let mut _res: *mut () = core::ptr::null_mut();
            if mem_alloc_profiling_enabled() {
                let mut _old: *mut alloc_tag = core::ptr::null_mut();
                _old = core::ptr::null_mut::<alloc_tag>();
                _res = _kmalloc_noprof(
                    __obj_size,
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_ACCOUNT_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_RECLAIMABLE_BIT as i32)) as u32),
                    unsafe {
                        *{
                            __slate_compound_7 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_7)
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
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_ACCOUNT_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_RECLAIMABLE_BIT as i32)) as u32),
                    unsafe {
                        *{
                            __slate_compound_8 = __SlateRecord_slab_h_532 {};
                            core::ptr::addr_of_mut!(__slate_compound_8)
                        }
                    },
                );
            }
            __v6 = _res;
            __v5 = __v6;
            let __obj_ptr: *mut external_name = __v5 as *mut external_name;
            if !::slate_support::opaque_is_null(__obj_ptr) {
                unsafe {
                    *core::ptr::addr_of_mut!(*{
                        __slate_compound_9 = 0u64;
                        core::ptr::addr_of_mut!(__slate_compound_9)
                    }) = __count;
                }
                __count;
            }
            __v4 = __obj_ptr;
            p = __v4;
            if ::slate_support::opaque_is_null(p) {
                let mut __v10: *mut kmem_cache;
                let mut __ret: *mut kmem_cache = core::ptr::null_mut();
                unsafe {
                    core::arch::asm!(
                        "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___dentry_cache,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                        lateout(reg) __ret,
                        const 81985529216486895u64,
                        const 8u64,
                        options(pure, nomem, nostack, att_syntax),
                    );
                }
                __v10 = __ret;
                unsafe { kmem_cache_free(__v10, dentry as *mut ()) };
                return core::ptr::null_mut::<dentry>();
            }
            atomic_set(unsafe { core::ptr::addr_of_mut!((*p).count) }, 1i32);
            dname = unsafe { core::ptr::addr_of_mut!((*p).name) as *mut u8 };
        } else {
            dname = unsafe { (*dentry).d_shortname.string.as_mut_ptr() };
        }
    }
    unsafe {
        (*dentry).__slate_anon_4.__d_name.__slate_anon_0.__slate_anon_0.len = (*name).__slate_anon_0.__slate_anon_0.len;
        (*dentry).__slate_anon_4.__d_name.__slate_anon_0.__slate_anon_0.hash = (*name).__slate_anon_0.__slate_anon_0.hash;
    }
    unsafe {
        memcpy(
            dname as *mut (),
            (*name).name as *const (),
            (*name).__slate_anon_0.__slate_anon_0.len as u64,
        )
    };
    unsafe {
        *dname.wrapping_offset((*name).__slate_anon_0.__slate_anon_0.len as isize) = 0;
    }
    // Make sure we always see the terminating NUL character
    kcsan_release!();
    if !__native_word__34!() {
        unsafe { __compiletime_assert_713() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if !(__native_word__34!()
        || ((const { core::mem::size_of::<*const u8>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_714() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__39!(
            *core::ptr::addr_of_mut!((*dentry).__slate_anon_4.__d_name.name),
            dname
        );
    } // ^^^
    unsafe {
        (*dentry).d_flags = 0;
    }
    lockref_init(unsafe { core::ptr::addr_of_mut!((*dentry).d_lockref) });
    unsafe {
        seqcount_spinlock_init!(core::ptr::addr_of_mut!((*dentry).d_seq));
        (*dentry).d_inode = core::ptr::null_mut::<inode>();
        (*dentry).d_parent = dentry;
        (*dentry).d_sb = sb;
        (*dentry).d_op = (*sb).__s_d_op;
        (*dentry).d_flags = (*sb).s_d_flags;
        (*dentry).d_fsdata = core::ptr::null_mut::<()>();
    }
    INIT_HLIST_BL_NODE(unsafe { core::ptr::addr_of_mut!((*dentry).d_hash) });
    INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*dentry).d_lru) });
    unsafe {
        INIT_HLIST_HEAD!(core::ptr::addr_of_mut!((*dentry).d_children));
        (*dentry).__slate_anon_15.waiters = core::ptr::null_mut::<completion_list>();
    }
    INIT_HLIST_NODE(unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) });
    if !::slate_support::opaque_is_null(unsafe { (*dentry).d_op })
        && (unsafe { (*(*dentry).d_op).d_init }) != None {
        err = unsafe { (*(*dentry).d_op).d_init.unwrap()(dentry) };
        if err != 0 {
            if dname_external(dentry as *const dentry) != 0 {
                unsafe { kfree(external_name(dentry) as *const ()) };
            }
            let mut __v11: *mut kmem_cache;
            let mut __ret: *mut kmem_cache = core::ptr::null_mut();
            unsafe {
                core::arch::asm!(
                    "mov ${1},{0:r}\n1:\n.pushsection runtime_ptr___dentry_cache,\"a\"\n\t.long 1b - {2} - .\n.popsection",
                    lateout(reg) __ret,
                    const 81985529216486895u64,
                    const 8u64,
                    options(pure, nomem, nostack, att_syntax),
                );
            }
            __v11 = __ret;
            unsafe { kmem_cache_free(__v11, dentry as *mut ()) };
            return core::ptr::null_mut::<dentry>();
        }
    }
    __verify_pcpu_ptr__2!();
    match (const { core::mem::size_of::<i64>() }) as u64 {
        1 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incb %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decb %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u8 = ((1i32 as u64) & 0xff) as u8;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addb {1:l}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) (pto_val__ as u8) as u32,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        2 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incw %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decw %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u16 = ((1i32 as u64) & 0xffff) as u16;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addw {1:x}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        4 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incl %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decl %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u32 = ((1i32 as u64) & 0xffffffff) as u32;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addl {1:e}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        8 => {
            let pao_ID__: i32 = (true && (true || 1 == -1i32)) as i32;
            if false {
                let mut pao_tmp__: i64 = 0;
                pao_tmp__ = 1;
                pao_tmp__;
            }
            if pao_ID__ == 1 {
                unsafe {
                    core::arch::asm!(
                        "incq %gs:{0}(%rip)",
                        sym nr_dentry,
                        options(nostack, att_syntax),
                    );
                }
            } else {
                if pao_ID__ == -1 {
                    unsafe {
                        core::arch::asm!(
                            "decq %gs:{0}(%rip)",
                            sym nr_dentry,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    let pto_val__: u64 = 1i32 as u64;
                    if false {
                        let mut pto_tmp__: i64 = 0;
                        pto_tmp__ = 1;
                        pto_tmp__;
                    }
                    unsafe {
                        core::arch::asm!(
                            "addq {1:r}, %gs:{0}(%rip)",
                            sym nr_dentry,
                            in(reg) pto_val__,
                            options(nostack, att_syntax),
                        );
                    }
                }
            }
        }
        _ => {
            unsafe { __bad_size_call_parameter() };
        }
    }
    dentry
}

/// d_alloc - allocate a dcache entry
/// @parent: parent of entry to allocate
/// @name: qstr of the name
///
/// Allocates a dentry. It returns %NULL if there is insufficient memory
/// available. On a success the dentry is returned. The name passed in is
/// copied and the copy passed in may be reused after this call.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_alloc")]
extern "C" fn d_alloc(parent: *mut dentry, name: *const qstr) -> *mut dentry {
    let dentry: *mut dentry = __d_alloc(unsafe { (*parent).d_sb }, name);
    if ::slate_support::opaque_is_null(dentry) {
        return core::ptr::null_mut::<dentry>();
    }
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    // don't need child lock because it is not subject
    // to concurrency here
    unsafe {
        (*dentry).d_parent = dget_dlock(parent);
    }
    unsafe {
        hlist_add_head(
            core::ptr::addr_of_mut!((*dentry).d_sib),
            core::ptr::addr_of_mut!((*parent).d_children),
        )
    };
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    dentry
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_alloc_715: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *const qstr) -> *mut dentry>, *mut ()>(
        Some(d_alloc),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_alloc_anon")]
extern "C" fn d_alloc_anon(sb: *mut super_block) -> *mut dentry {
    __d_alloc(sb, core::ptr::null::<qstr>())
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_alloc_anon_716: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut super_block) -> *mut dentry>, *mut ()>(
        Some(d_alloc_anon),
    )
};

#[unsafe(no_mangle)]
extern "C" fn d_alloc_cursor(parent: *mut dentry) -> *mut dentry {
    let dentry: *mut dentry = d_alloc_anon(unsafe { (*parent).d_sb });
    if !::slate_support::opaque_is_null(dentry) {
        unsafe {
            (*dentry).d_flags |= ((DCACHE_DENTRY_CURSOR as i32) | (DCACHE_NORCU as i32))
                as u32;
            (*dentry).d_parent = dget(parent);
        }
    }
    dentry
}

/// d_alloc_pseudo - allocate a dentry (for lookup-less filesystems)
/// @sb: the superblock
/// @name: qstr of the name
///
/// For a filesystem that just pins its dentries in memory and never
/// performs lookups at all, return an unhashed IS_ROOT dentry.
/// This is used for pipes, sockets et.al. - the stuff that should
/// never be anyone's children or parents.  Unlike all other
/// dentries, these will not have RCU delay between dropping the
/// last reference and freeing them.
///
/// The only user is alloc_file_pseudo() and that's what should
/// be considered a public interface.  Don't use directly.
#[unsafe(no_mangle)]
extern "C" fn d_alloc_pseudo(sb: *mut super_block, name: *const qstr) -> *mut dentry {
    let dentry: *mut dentry = __d_alloc(sb, name);
    if likely__3!(dentry) != 0 {
        unsafe {
            (*dentry).d_flags |= DCACHE_NORCU;
        }
        // d_op_flags(&anon_ops) is 0
        if ::slate_support::opaque_is_null(unsafe { (*dentry).d_op }) {
            unsafe {
                (*dentry).d_op = core::ptr::addr_of!(anon_ops.0);
            }
        }
    }
    dentry
}

static anon_ops: __SlateConst<dentry_operations> = __SlateConst(
    {
        let mut __t0: dentry_operations = unsafe { core::mem::zeroed() };
        __t0.d_dname = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut dentry, *mut u8, i32) -> *mut u8>>(
                simple_dname as *const (),
            )
        };
        __t0
    },
);

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_alloc_name")]
extern "C" fn d_alloc_name(parent: *mut dentry, name: *const u8) -> *mut dentry {
    let mut q: qstr = qstr::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(q) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    q.name = name;
    q.__slate_anon_0.hash_len = unsafe { hashlen_string(parent as *const (), name) };
    d_alloc(parent, core::ptr::addr_of_mut!(q) as *const qstr)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_alloc_name_717: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *const u8) -> *mut dentry>, *mut ()>(
        Some(d_alloc_name),
    )
};

fn d_op_flags(op: *const dentry_operations) -> u32 {
    let mut flags: u32 = 0;
    if !::slate_support::opaque_is_null(op) {
        if (unsafe { (*op).d_hash }) != None {
            flags |= DCACHE_OP_HASH;
        }
        if (unsafe { (*op).d_compare }) != None {
            flags |= DCACHE_OP_COMPARE;
        }
        if (unsafe { (*op).d_revalidate }) != None {
            flags |= DCACHE_OP_REVALIDATE;
        }
        if (unsafe { (*op).d_weak_revalidate }) != None {
            flags |= DCACHE_OP_WEAK_REVALIDATE;
        }
        if (unsafe { (*op).d_delete }) != None {
            flags |= DCACHE_OP_DELETE;
        }
        if (unsafe { (*op).d_prune }) != None {
            flags |= DCACHE_OP_PRUNE;
        }
        if (unsafe { (*op).d_real }) != None {
            flags |= DCACHE_OP_REAL;
        }
    }
    flags
}

fn d_set_d_op(dentry: *mut dentry, op: *const dentry_operations) {
    let flags: u32 = d_op_flags(op);
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(unsafe { (*dentry).d_op })
        as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "718: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 718b - ., 3; .popsection\n# {0}",
                const 718i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_set_d_op_0,
                sym __slate_asm_string_d_set_d_op_1,
                const 2092i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "719: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 719b - ., 4; .popsection\n# {0}",
                const 719i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = ((unsafe { (*dentry).d_flags })
        & (DCACHE_OP_FLAGS!() as u32) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "720: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 720b - ., 3; .popsection\n# {0}",
                const 720i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_set_d_op_2,
                sym __slate_asm_string_d_set_d_op_3,
                const 2093i32,
                const 2307i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "721: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 721b - ., 4; .popsection\n# {0}",
                const 721i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe {
        (*dentry).d_op = op;
    }
    if flags != 0 {
        unsafe {
            (*dentry).d_flags |= flags;
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.set_default_d_op")]
extern "C" fn set_default_d_op(s: *mut super_block, ops: *const dentry_operations) {
    let flags: u32 = d_op_flags(ops);
    unsafe {
        (*s).__s_d_op = ops;
        (*s).s_d_flags = (*s).s_d_flags & (!DCACHE_OP_FLAGS!() as u32) | flags;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_set_default_d_op_722: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut super_block, *const dentry_operations)>, *mut ()>(
        Some(set_default_d_op),
    )
};

fn d_flags_for_inode(inode: *mut inode) -> u32 {
    let mut add_flags: u32 = DCACHE_REGULAR_TYPE;
    if ::slate_support::opaque_is_null(inode) {
        return DCACHE_MISS_TYPE;
    }
    '__slate_break_0: {
        if unsafe { S_ISDIR!((*inode).i_mode) } {
            add_flags = DCACHE_DIRECTORY_TYPE;
            if unlikely!(!((unsafe { (*inode).i_opflags as i32 }) & IOP_LOOKUP != 0))
                != 0 {
                if unlikely!(!((unsafe { (*(*inode).i_op).lookup }) != None)) != 0 {
                    add_flags = DCACHE_AUTODIR_TYPE;
                } else {
                    unsafe {
                        (*inode).i_opflags = (((*inode).i_opflags as i32) | IOP_LOOKUP)
                            as u16;
                    }
                }
            }
        } else {
            if unlikely!(!((unsafe { (*inode).i_opflags as i32 }) & IOP_NOFOLLOW != 0))
                != 0 {
                if (unsafe { unlikely__4!((*(*inode).i_op).get_link) }) != 0 {
                    add_flags = DCACHE_SYMLINK_TYPE;
                    break '__slate_break_0;
                }
                unsafe {
                    (*inode).i_opflags = (((*inode).i_opflags as i32) | IOP_NOFOLLOW)
                        as u16;
                }
            }
            if unlikely!(!unsafe { S_ISREG!((*inode).i_mode) }) != 0 {
                add_flags = DCACHE_SPECIAL_TYPE;
            }
        }
    }
    if unlikely__2!(IS_AUTOMOUNT!(inode)) != 0 {
        add_flags |= DCACHE_NEED_AUTOMOUNT;
    }
    add_flags
}

fn __d_instantiate(dentry: *mut dentry, inode: *mut inode) {
    let add_flags: u32 = d_flags_for_inode(inode);
    let __ret_warn_on: i32 = (d_in_lookup(dentry as *const dentry) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "723: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 723b - ., 3; .popsection\n# {0}",
                const 723i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___d_instantiate_0,
                sym __slate_asm_string___d_instantiate_1,
                const 2145i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "724: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 724b - ., 4; .popsection\n# {0}",
                const 724i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // The negative counter only tracks dentries on the LRU. Don't dec if
    // d_lru is on another list.
    if (unsafe { (*dentry).d_flags })
        & (((DCACHE_LRU_LIST as i32) | (DCACHE_SHRINK_LIST as i32)) as u32)
        == DCACHE_LRU_LIST {
        __verify_pcpu_ptr__2!();
        match (const { core::mem::size_of::<i64>() }) as u64 {
            1 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incb %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decb %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u8 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xff) as u8;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addb {1:l}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) (pto_val__ as u8) as u32,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            2 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incw %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decw %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u16 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffff) as u16;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addw {1:x}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            4 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incl %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decl %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u32 = (((1i32 as i64).wrapping_neg() as u64)
                            & 0xffffffff) as u32;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addl {1:e}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            8 => {
                let pao_ID__: i32 = if true
                    && ((1i32 as i64).wrapping_neg() == 1
                        || (1i32 as i64).wrapping_neg() == (-1i32 as i64)) {
                    (1i32 as i64).wrapping_neg() as i32
                } else {
                    0
                };
                if false {
                    let mut pao_tmp__: i64 = 0;
                    pao_tmp__ = (1i32 as i64).wrapping_neg();
                    pao_tmp__;
                }
                if pao_ID__ == 1 {
                    unsafe {
                        core::arch::asm!(
                            "incq %gs:{0}(%rip)",
                            sym nr_dentry_negative,
                            options(nostack, att_syntax),
                        );
                    }
                } else {
                    if pao_ID__ == -1 {
                        unsafe {
                            core::arch::asm!(
                                "decq %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                options(nostack, att_syntax),
                            );
                        }
                    } else {
                        let pto_val__: u64 = (1i32 as i64).wrapping_neg() as u64;
                        if false {
                            let mut pto_tmp__: i64 = 0;
                            pto_tmp__ = (1i32 as i64).wrapping_neg();
                            pto_tmp__;
                        }
                        unsafe {
                            core::arch::asm!(
                                "addq {1:r}, %gs:{0}(%rip)",
                                sym nr_dentry_negative,
                                in(reg) pto_val__,
                                options(nostack, att_syntax),
                            );
                        }
                    }
                }
            }
            _ => {
                unsafe { __bad_size_call_parameter() };
            }
        }
    }
    unsafe {
        hlist_add_head(
            core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_alias),
            core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry),
        )
    };
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
    do_raw_write_seqcount_begin(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
    );
    __d_set_inode_and_type(dentry, inode, add_flags);
    do_raw_write_seqcount_end(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
    );
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
    }
    fsnotify_update_flags(dentry);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_725: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

// d_instantiate - fill in inode information for a dentry
// @entry: dentry to complete
// @inode: inode to attach to this dentry
//
// Fill in inode information in the entry.
//
// This turns negative dentries into productive full members
// of society.
//
// NOTE! This assumes that the inode count has been incremented
// (or otherwise set) by the caller to indicate that it is now
// in use by the dcache.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_instantiate")]
extern "C" fn d_instantiate(entry: *mut dentry, inode: *mut inode) {
    if unlikely!(d_really_is_positive(entry as *const dentry)) != 0 {
        unsafe {
            core::arch::asm!(
                "726: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 726b - ., 3; .popsection\n# {0}",
                const 726i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_d_instantiate_0,
                sym __slate_asm_string_d_instantiate_1,
                const 2178i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if !::slate_support::opaque_is_null(inode) {
        unsafe { security_d_instantiate(entry, inode) };
        spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*entry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        __d_instantiate(entry, inode);
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*entry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_instantiate_727: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut inode)>, *mut ()>(
        Some(d_instantiate),
    )
};

/// This should be equivalent to d_instantiate() + unlock_new_inode(),
/// with lockdep-related part of unlock_new_inode() done before
/// anything else.  Use that instead of open-coding d_instantiate()/
/// unlock_new_inode() combinations.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_instantiate_new")]
extern "C" fn d_instantiate_new(entry: *mut dentry, inode: *mut inode) {
    if unlikely!(d_really_is_positive(entry as *const dentry)) != 0 {
        unsafe {
            core::arch::asm!(
                "728: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 728b - ., 3; .popsection\n# {0}",
                const 728i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_d_instantiate_new_0,
                sym __slate_asm_string_d_instantiate_new_1,
                const 2198i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if unlikely!(inode.is_null()) != 0 {
        unsafe {
            core::arch::asm!(
                "729: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 729b - ., 3; .popsection\n# {0}",
                const 729i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_d_instantiate_new_2,
                sym __slate_asm_string_d_instantiate_new_3,
                const 2199i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    lockdep_annotate_inode_mutex_key(inode);
    unsafe { security_d_instantiate(entry, inode) };
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*entry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    __d_instantiate(entry, inode);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*entry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    let __ret_warn_on: i32 = (inode_state_read(inode) & I_NEW == 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "730: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 730b - ., 3; .popsection\n# {0}",
                const 730i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_instantiate_new_4,
                sym __slate_asm_string_d_instantiate_new_5,
                const 2206i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "731: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 731b - ., 4; .popsection\n# {0}",
                const 731i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // Paired with igrab_from_hash()
    kcsan_wmb!();
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    inode_state_clear(inode, ((I_NEW as i32) | (I_CREATING as i32)) as u32);
    inode_wake_up_bit(inode, __I_NEW);
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_instantiate_new_732: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut inode)>, *mut ()>(
        Some(d_instantiate_new),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_make_root")]
extern "C" fn d_make_root(root_inode: *mut inode) -> *mut dentry {
    let mut res: *mut dentry = core::ptr::null_mut::<dentry>();
    if !::slate_support::opaque_is_null(root_inode) {
        res = d_alloc_anon(unsafe { (*root_inode).i_sb });
        if !::slate_support::opaque_is_null(res) {
            d_instantiate(res, root_inode);
        } else {
            unsafe { iput(root_inode) };
        }
    }
    res
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_make_root_733: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode) -> *mut dentry>, *mut ()>(
        Some(d_make_root),
    )
};

fn __d_obtain_alias(mut inode: *mut inode, disconnected: bool) -> *mut dentry {
    let mut sb: *mut super_block = core::ptr::null_mut();
    let mut new: *mut dentry = core::ptr::null_mut();
    let mut res: *mut dentry = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(inode) {
        return ERR_PTR(ESTALE.wrapping_neg() as i64) as *mut dentry;
    }
    if IS_ERR(inode as *const ()) {
        return ERR_CAST(inode as *const ()) as *mut dentry;
    }
    sb = unsafe { (*inode).i_sb };
    res = d_find_any_alias(inode); // existing alias?
    if ::slate_support::opaque_is_null(res) {
        new = d_alloc_anon(sb);
        if ::slate_support::opaque_is_null(new) {
            res = ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut dentry;
        } else {
            unsafe { security_d_instantiate(new, inode) };
            spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
            res = __d_find_any_alias(inode); // recheck under lock
            if likely!(res.is_null()) != 0 {
                // still no alias, attach a disconnected dentry
                let mut add_flags: u32 = d_flags_for_inode(inode);
                if disconnected {
                    add_flags |= DCACHE_DISCONNECTED;
                }
                spin_lock(
                    unsafe {
                        core::ptr::addr_of_mut!((*new).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                    },
                );
                __d_set_inode_and_type(new, inode, add_flags);
                unsafe {
                    hlist_add_head(
                        core::ptr::addr_of_mut!((*new).__slate_anon_15.d_alias),
                        core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry),
                    )
                };
                if !disconnected {
                    spin_lock(unsafe { core::ptr::addr_of_mut!((*sb).s_roots_lock) });
                    unsafe {
                        hlist_add_head(
                            core::ptr::addr_of_mut!((*new).d_sib),
                            core::ptr::addr_of_mut!((*sb).s_roots),
                        )
                    };
                    spin_unlock(unsafe { core::ptr::addr_of_mut!((*sb).s_roots_lock) });
                }
                spin_unlock(
                    unsafe {
                        core::ptr::addr_of_mut!((*new).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                    },
                );
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
                inode = core::ptr::null_mut::<inode>(); // consumed by new->d_inode
                res = new;
            } else {
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
                dput(new);
            }
        }
    }
    unsafe { iput(inode) };
    res
}

/// d_obtain_alias - find or allocate a DISCONNECTED dentry for a given inode
/// @inode: inode to allocate the dentry for
///
/// Obtain a dentry for an inode resulting from NFS filehandle conversion or
/// similar open by handle operations.  The returned dentry may be anonymous,
/// or may have a full name (if the inode was already in the cache).
///
/// When called on a directory inode, we must ensure that the inode only ever
/// has one dentry.  If a dentry is found, that is returned instead of
/// allocating a new one.
///
/// On successful return, the reference to the inode has been transferred
/// to the dentry.  In case of an error the reference on the inode is released.
/// To make it easier to use in export operations a %NULL or IS_ERR inode may
/// be passed in and the error will be propagated to the return value,
/// with a %NULL @inode replaced by ERR_PTR(-ESTALE).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_obtain_alias")]
extern "C" fn d_obtain_alias(inode: *mut inode) -> *mut dentry {
    __d_obtain_alias(inode, true)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_obtain_alias_734: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode) -> *mut dentry>, *mut ()>(
        Some(d_obtain_alias),
    )
};

/// d_obtain_root - find or allocate a dentry for a given inode
/// @inode: inode to allocate the dentry for
///
/// Obtain an IS_ROOT dentry for the root of a filesystem.
///
/// We must ensure that directory inodes only ever have one dentry.  If a
/// dentry is found, that is returned instead of allocating a new one.
///
/// On successful return, the reference to the inode has been transferred
/// to the dentry.  In case of an error the reference on the inode is
/// released.  A %NULL or IS_ERR inode may be passed in and will be the
/// error will be propagate to the return value, with a %NULL @inode
/// replaced by ERR_PTR(-ESTALE).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_obtain_root")]
extern "C" fn d_obtain_root(inode: *mut inode) -> *mut dentry {
    __d_obtain_alias(inode, false)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_obtain_root_735: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode) -> *mut dentry>, *mut ()>(
        Some(d_obtain_root),
    )
};

/// d_add_ci - lookup or allocate new dentry with case-exact name
/// @dentry: the negative dentry that was passed to the parent's lookup func
/// @inode:  the inode case-insensitive lookup has found
/// @name:   the case-exact name to be associated with the returned dentry
///
/// This is to avoid filling the dcache with case-insensitive names to the
/// same inode, only the actual correct case is stored in the dcache for
/// case-insensitive filesystems.
///
/// For a case-insensitive lookup match and if the case-exact dentry
/// already exists in the dcache, use it and return it.
///
/// If no entry exists with the exact case name, allocate new dentry with
/// the exact case, and return the spliced entry.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_add_ci")]
extern "C" fn d_add_ci(
    dentry: *mut dentry,
    inode: *mut inode,
    name: *mut qstr,
) -> *mut dentry {
    let mut found: *mut dentry = core::ptr::null_mut();
    let mut res: *mut dentry = core::ptr::null_mut();
    // First check if a dentry matching the name already exists,
    // if not go ahead and create it now.
    found = d_hash_and_lookup(unsafe { (*dentry).d_parent }, name);
    if !::slate_support::opaque_is_null(found) {
        unsafe { iput(inode) };
        return found;
    }
    if d_in_lookup(dentry as *const dentry) != 0 {
        found = d_alloc_parallel(unsafe { (*dentry).d_parent }, name as *const qstr);
        if IS_ERR(found as *const ()) || d_in_lookup(found as *const dentry) == 0 {
            unsafe { iput(inode) };
            return found;
        }
    } else {
        found = d_alloc(unsafe { (*dentry).d_parent }, name as *const qstr);
        if ::slate_support::opaque_is_null(found) {
            unsafe { iput(inode) };
            return ERR_PTR(ENOMEM.wrapping_neg() as i64) as *mut dentry;
        }
    }
    res = d_splice_alias(inode, found);
    if !::slate_support::opaque_is_null(res) {
        d_lookup_done(found);
        dput(found);
        return res;
    }
    found
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_add_ci_736: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut inode, *mut qstr) -> *mut dentry>, *mut ()>(
        Some(d_add_ci),
    )
};

/// d_same_name - compare dentry name with case-exact name
/// @dentry: the negative dentry that was passed to the parent's lookup func
/// @parent: parent dentry
/// @name:   the case-exact name to be associated with the returned dentry
///
/// Return: true if names are same, or false
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_same_name")]
extern "C" fn d_same_name(
    dentry: *const dentry,
    parent: *const dentry,
    name: *const qstr,
) -> bool {
    if likely!(!((unsafe { (*parent).d_flags }) & DCACHE_OP_COMPARE != 0)) != 0 {
        if unsafe {
            (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.len
                != (*name).__slate_anon_0.__slate_anon_0.len
        } {
            return false;
        }
        return (unsafe {
            dentry_cmp(dentry, (*name).name, (*name).__slate_anon_0.__slate_anon_0.len)
        }) == 0;
    }
    (unsafe {
        (*(*parent).d_op).d_compare
            .unwrap()(
            dentry,
            (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.len,
            (*dentry).__slate_anon_4.d_name.name,
            name,
        )
    }) == 0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_same_name_737: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const dentry, *const dentry, *const qstr) -> bool>, *mut ()>(
        Some(d_same_name),
    )
};

// This is __d_lookup_rcu() when the parent dentry has
// DCACHE_OP_COMPARE, which makes things much nastier.
#[inline(never)]
fn __d_lookup_rcu_op_compare(
    parent: *const dentry,
    name: *const qstr,
    seqp: *mut u32,
) -> *mut dentry {
    let hashlen: u64 = unsafe { (*name).__slate_anon_0.hash_len };
    let b: *mut hlist_bl_head = d_hash(hashlen);
    let mut node: *mut hlist_bl_node = core::ptr::null_mut();
    let mut dentry: *mut dentry = core::ptr::null_mut();
    let mut __v0: *mut hlist_bl_node;
    let __head: *mut hlist_bl_head = b;
    let mut __v1: *mut hlist_bl_node;
    let mut __v2: *mut hlist_bl_node;
    if !(__native_word__21!()
        || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_739() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v2 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*__head).first) as *const *mut hlist_bl_node,
        )
    };
    let __UNIQUE_ID_rcu_738: *mut hlist_bl_node = __v2;
    RCU_LOCKDEP_WARN!(!(hlist_bl_is_locked(__head) || rcu_read_lock_held() != 0));
    __v1 = __UNIQUE_ID_rcu_738;
    __v0 = ((__v1 as u64) & !1) as *mut hlist_bl_node;
    node = __v0;
    loop {
        let __v9: bool = if !::slate_support::opaque_is_null(node) {
            let mut __v10: i32;
            dentry = hlist_bl_entry!(node);
            __v10 = 1;
            __v10 != 0
        } else {
            false
        };
        if !__v9 {
            break;
        }
        '__slate_continue_7: {
            let mut tlen: i32 = 0;
            let mut tname: *const u8 = core::ptr::null();
            let mut seq: u32 = 0;
            loop {
                seq = unsafe {
                    raw_seqcount_begin!(core::ptr::addr_of_mut!((*dentry).d_seq))
                };
                if (unsafe { (*dentry).d_parent }) != (parent as *mut dentry) {
                    break '__slate_continue_7;
                }
                if d_unhashed(dentry as *const dentry) != 0 {
                    break '__slate_continue_7;
                }
                if (unsafe {
                    (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash
                }) != hashlen_hash!(hashlen) {
                    break '__slate_continue_7;
                }
                tlen = unsafe {
                    (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.len
                        as i32
                };
                tname = unsafe { (*dentry).__slate_anon_4.d_name.name };
                // we want a consistent (name,len) pair
                if (unsafe {
                    read_seqcount_retry!(core::ptr::addr_of_mut!((*dentry).d_seq), seq)
                }) != 0 {
                    cpu_relax();
                    continue;
                }
                break;
            }
            if (unsafe {
                (*(*parent).d_op).d_compare
                    .unwrap()(dentry as *const dentry, tlen as u32, tname, name)
            }) == 0 {
                unsafe {
                    *seqp = seq;
                }
                return dentry;
            }
        }
        let mut __v12: *mut hlist_bl_node;
        let mut __v14: *mut hlist_bl_node;
        if !(__native_word__21!()
            || ((const { core::mem::size_of::<*mut hlist_bl_node>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_741() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v14 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*node).next) as *const *mut hlist_bl_node,
            )
        };
        let __v13: *mut hlist_bl_node = __v14;
        __v12 = __v13;
        node = __v12;
    }
    core::ptr::null_mut::<dentry>()
}

// __d_lookup_rcu - search for a dentry (racy, store-free)
// @parent: parent dentry
// @name: qstr of name we wish to find
// @seqp: returns d_seq value at the point where the dentry was found
// Returns: dentry, or NULL
//
// __d_lookup_rcu is the dcache lookup function for rcu-walk name
// resolution (store-free path walking) design described in
// Documentation/filesystems/path-lookup.txt.
//
// This is not to be used outside core vfs.
//
// __d_lookup_rcu must only be used in rcu-walk mode, ie. with vfsmount lock
// held, and rcu_read_lock held. The returned dentry must not be stored into
// without taking d_lock and checking d_seq sequence count against @seq
// returned here.
//
// Alternatively, __d_lookup_rcu may be called again to look up the child of
// the returned dentry, so long as its parent's seqlock is checked after the
// child is looked up. Thus, an interlocking stepping of sequence lock checks
// is formed, giving integrity down the path walk.
//
// NOTE! The caller *has* to check the resulting dentry against the sequence
// number we've returned before using any of the resulting dentry state!
/// d_lookup - search for a dentry
/// @parent: parent dentry
/// @name: qstr of name we wish to find
/// Returns: dentry, or NULL
///
/// d_lookup searches the children of the parent dentry for the name in
/// question. If the dentry is found its reference count is incremented and the
/// dentry is returned. The caller must use dput to free the entry when it has
/// finished using it. %NULL is returned if the dentry does not exist.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_lookup")]
extern "C" fn d_lookup(parent: *const dentry, name: *const qstr) -> *mut dentry {
    let mut dentry: *mut dentry = core::ptr::null_mut();
    let mut seq: u32 = 0;
    loop {
        seq = read_seqbegin(
            unsafe { core::ptr::addr_of_mut!(rename_lock.0) as *const seqlock },
        );
        dentry = __d_lookup(parent, name);
        if !::slate_support::opaque_is_null(dentry) {
            break;
        }
        if read_seqretry(
            unsafe { core::ptr::addr_of_mut!(rename_lock.0) as *const seqlock },
            seq,
        ) == 0 {
            break;
        }
    }
    dentry
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_lookup_746: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const dentry, *const qstr) -> *mut dentry>, *mut ()>(
        Some(d_lookup),
    )
};

// __d_lookup - search for a dentry (racy)
// @parent: parent dentry
// @name: qstr of name we wish to find
// Returns: dentry, or NULL
//
// __d_lookup is like d_lookup, however it may (rarely) return a
// false-negative result due to unrelated rename activity.
//
// __d_lookup is slightly faster by avoiding rename_lock read seqlock,
// however it must be used carefully, eg. with a following d_lookup in
// the case of failure.
//
// __d_lookup callers must be commented.
/// d_hash_and_lookup - hash the qstr then search for a dentry
/// @dir: Directory to search in
/// @name: qstr of name we wish to find
///
/// On lookup failure NULL is returned; on bad name - ERR_PTR(-error)
#[unsafe(no_mangle)]
extern "C" fn d_hash_and_lookup(dir: *mut dentry, name: *mut qstr) -> *mut dentry {
    // Check for a fs-specific hash function. Note that we must
    // calculate the standard hash first, as the d_op->d_hash()
    // routine may choose to leave the hash value unchanged.
    unsafe {
        (*name).__slate_anon_0.__slate_anon_0.hash = full_name_hash(
            dir as *const (),
            (*name).name,
            (*name).__slate_anon_0.__slate_anon_0.len,
        );
    }
    if (unsafe { (*dir).d_flags }) & DCACHE_OP_HASH != 0 {
        let err: i32 = unsafe {
            (*(*dir).d_op).d_hash.unwrap()(dir as *const dentry, name)
        };
        if unlikely!(err < 0) != 0 {
            return ERR_PTR(err as i64) as *mut dentry;
        }
    }
    d_lookup(dir as *const dentry, name as *const qstr)
}

// When a file is deleted, we have two options:
// - turn this dentry into a negative dentry
// - unhash this dentry and free it.
//
// Usually, we want to just turn this into
// a negative dentry, but if anybody else is
// currently using the dentry or the inode
// we can't do that and we fall back on removing
// it from the hash queues and waiting for
// it to be deleted later when it has no users
// d_delete - delete a dentry
// @dentry: The dentry to delete
//
// Turn the dentry into a negative dentry if possible, otherwise
// remove it from the hash queues so it can be deleted later
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_delete")]
extern "C" fn d_delete(dentry: *mut dentry) {
    let inode: *mut inode = unsafe { (*dentry).d_inode };
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    // Are we the only user?
    if (unsafe { (*dentry).d_lockref.__slate_anon_0.__slate_anon_1.count }) == 1 {
        if (unsafe { dentry_negative_policy }) != 0 {
            __d_drop(dentry);
        }
        unsafe {
            (*dentry).d_flags &= !(DCACHE_CANT_MOUNT as i32) as u32;
        }
        dentry_unlink_inode(dentry);
    } else {
        __d_drop(dentry);
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_delete_751: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(d_delete),
    )
};

fn __d_rehash(entry: *mut dentry) {
    let b: *mut hlist_bl_head = d_hash(
        unsafe {
            (*entry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash as u64
        },
    );
    hlist_bl_lock(b);
    hlist_bl_add_head_rcu(unsafe { core::ptr::addr_of_mut!((*entry).d_hash) }, b);
    hlist_bl_unlock(b);
}

// d_rehash - add an entry back to the hash
// @entry: dentry to add to the hash
//
// Adds a dentry to the hash according to its name.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_rehash")]
extern "C" fn d_rehash(entry: *mut dentry) {
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*entry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    __d_rehash(entry);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*entry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_rehash_752: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(d_rehash),
    )
};

fn start_dir_add(dir: *mut inode) -> u32 {
    if IS_ENABLED!() != 0 {
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    } else {
        lockdep_assert_preemption_disabled!();
    }
    loop {
        let mut __v0: u32;
        if !(__native_word!()
            || ((const { core::mem::size_of::<u32>() }) as u64)
                == ((const { core::mem::size_of::<i64>() }) as u64)) {
            unsafe { __compiletime_assert_753() };
            unsafe { core::hint::unreachable_unchecked() };
        }
        __v0 = unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of_mut!((*dir).__slate_anon_47.i_dir_seq) as *const u32,
            )
        };
        let mut n: u32 = __v0;
        let __v1: bool = if n & 1 == 0 {
            let mut __v2: i64;
            let __ai_ptr: *mut u32 = unsafe {
                core::ptr::addr_of_mut!((*dir).__slate_anon_47.i_dir_seq)
            };
            let __ai_oldp: *mut u32 = core::ptr::addr_of_mut!(n);
            kcsan_mb!();
            instrument_atomic_read_write(
                __ai_ptr as *const (),
                core::mem::size_of::<u32>() as u64,
            );
            instrument_read_write(
                __ai_oldp as *const (),
                core::mem::size_of::<u32>() as u64,
            );
            let mut __v3: i64;
            let mut success: bool = false;
            let _old: *mut u32 = __ai_oldp;
            let mut __old: u32 = unsafe { *_old };
            let __new: u32 = n.wrapping_add(1);
            match (const { core::mem::size_of::<u32>() }) as u64 {
                1 => {
                    let __ptr: *mut u8 = __ai_ptr as *mut u8;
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
                    let __ptr: *mut u16 = __ai_ptr as *mut u16;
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
                    let __ptr: *mut u32 = __ai_ptr as *mut u32;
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
                    let __ptr: *mut u64 = __ai_ptr as *mut u64;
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
            __v3 = success as i64;
            __v2 = __v3;
            __v2 != 0
        } else {
            false
        };
        if __v1 {
            return n;
        }
        cpu_relax();
    }
}

fn end_dir_add(dir: *mut inode, n: u32) {
    kcsan_release!();
    if !__native_word!() {
        unsafe { __compiletime_assert_754() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<u32>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_755() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE__9!(
            *core::ptr::addr_of_mut!((*dir).__slate_anon_47.i_dir_seq),
            n.wrapping_add(2)
        );
    }
    preempt_enable_nested();
}

fn d_wait_lookup(dentry: *mut dentry) {
    if likely__2!(d_in_lookup(dentry as *const dentry)) != 0 {
        unsafe {
            (*dentry).d_flags |= DCACHE_LOOKUP_WAITERS;
        }
        let mut __ret: i32 = 0;
        if d_in_lookup(dentry as *const dentry) != 0 {
            let mut __v0: i64;
            {
                let __wq_head: *mut wait_queue_head = unsafe {
                    __var_waitqueue(
                        core::ptr::addr_of_mut!((*dentry).d_flags) as *mut (),
                    )
                };
                let mut __wbq_entry: wait_bit_queue_entry = wait_bit_queue_entry::ZERO;
                {
                    let __slate_auto_bytes = (core::ptr::addr_of_mut!(__wbq_entry)
                        as *mut _) as *mut u8;
                    unsafe {
                        core::ptr::write_bytes(
                            __slate_auto_bytes.add(0usize),
                            0u8,
                            64usize,
                        )
                    };
                }
                let mut __ret: i64 = 0;
                unsafe {
                    init_wait_var_entry(
                        core::ptr::addr_of_mut!(__wbq_entry),
                        core::ptr::addr_of_mut!((*dentry).d_flags) as *mut (),
                        false as i32,
                    )
                };
                '__slate_break_1: {
                    loop {
                        let __int: i64 = unsafe {
                            prepare_to_wait_event(
                                __wq_head,
                                core::ptr::addr_of_mut!(__wbq_entry.wq_entry),
                                0x00000002i32,
                            )
                        };
                        if d_in_lookup(dentry as *const dentry) == 0 {
                            break;
                        }
                        if ___wait_is_interruptible!(0x00000002i32) && __int != 0 {
                            __ret = __int;
                            break '__slate_break_1;
                        }
                        spin_unlock(
                            unsafe {
                                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                            },
                        );
                        unsafe { schedule() };
                        spin_lock(
                            unsafe {
                                core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                            },
                        );
                    }
                    unsafe {
                        finish_wait(
                            __wq_head,
                            core::ptr::addr_of_mut!(__wbq_entry.wq_entry),
                        )
                    };
                }
                __v0 = __ret;
            }
            __ret = __v0 as i32;
        }
        __ret;
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_alloc_parallel_759: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *const qstr) -> *mut dentry>, *mut ()>(
        Some(d_alloc_parallel),
    )
};

/// Move dentry from in-lookup state to busy-negative one.
///
/// From now on d_in_lookup(dentry) will return false and dentry is gone from
/// in-lookup hash.
///
/// Anyone who had been waiting on it in d_alloc_parallel() is free to
/// proceed after that.  Note that waking such waiters up is left to
/// the callers; PREEMPT_RT kernels can't have that wakeup done while
/// in write-side critical area for ->i_dir_seq, so it's done by calling
/// __d_wake_in_lookup_waiters() once it's safe to do so.
///
/// Both __d_lookup_unhash() and __d_wake_in_lookup_waiters() should
/// be called within the same ->d_lock scope.  PAR_LOOKUP is cleared
/// here, while LOOKUP_WAITERS (set by somebody finding dentry in
/// the in-lookup hash and setting down to wait) is checked and cleared
/// in __d_wake_in_lookup_waiters().  Both are gone by the end of
/// ->d_lock scope.
fn __d_lookup_unhash(dentry: *mut dentry) {
    let mut b: *mut hlist_bl_head = core::ptr::null_mut();
    unsafe {
        lockdep_assert_held!(
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        );
    }
    b = unsafe {
        in_lookup_hash(
            (*dentry).d_parent as *const dentry,
            (*dentry).__slate_anon_4.d_name.__slate_anon_0.__slate_anon_0.hash,
        )
    };
    hlist_bl_lock(b);
    unsafe {
        (*dentry).d_flags &= !(DCACHE_PAR_LOOKUP as i32) as u32;
    }
    __hlist_bl_del(
        unsafe { core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_in_lookup_hash) },
    );
    hlist_bl_unlock(b);
    unsafe {
        (*dentry).__slate_anon_15.waiters = core::ptr::null_mut::<completion_list>();
    }
}

fn __d_wake_in_lookup_waiters(dentry: *mut dentry) {
    if (unsafe { (*dentry).d_flags }) & DCACHE_LOOKUP_WAITERS != 0 {
        unsafe {
            wake_up_var_locked!(core::ptr::addr_of_mut!((*dentry).d_flags));
            (*dentry).d_flags &= !(DCACHE_LOOKUP_WAITERS as i32) as u32;
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.__d_lookup_unhash_wake")]
extern "C" fn __d_lookup_unhash_wake(dentry: *mut dentry) {
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    __d_lookup_unhash(dentry);
    __d_wake_in_lookup_waiters(dentry);
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___d_lookup_unhash_wake_760: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry)>, *mut ()>(
        Some(__d_lookup_unhash_wake),
    )
};

// inode->i_lock held if inode is non-NULL
fn __d_add(dentry: *mut dentry, inode: *mut inode, ops: *const dentry_operations) {
    let mut dir: *mut inode = core::ptr::null_mut::<inode>();
    let mut n: u32 = 0;
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    if unlikely__2!(d_in_lookup(dentry as *const dentry)) != 0 {
        dir = unsafe { (*(*dentry).d_parent).d_inode };
        n = start_dir_add(dir);
        __d_lookup_unhash(dentry);
    }
    if unlikely__3!(ops) != 0 {
        d_set_d_op(dentry, ops);
    }
    if !::slate_support::opaque_is_null(inode) {
        let add_flags: u32 = d_flags_for_inode(inode);
        unsafe {
            hlist_add_head(
                core::ptr::addr_of_mut!((*dentry).__slate_anon_15.d_alias),
                core::ptr::addr_of_mut!((*inode).__slate_anon_36.i_dentry),
            )
        };
        if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
            preempt_count_inc!();
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
        }
        do_raw_write_seqcount_begin(
            unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
        );
        __d_set_inode_and_type(dentry, inode, add_flags);
        do_raw_write_seqcount_end(
            unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
        );
        if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            if unlikely!(preempt_count_dec_and_test!()) != 0 {
                unsafe {
                    core::arch::asm!(
                        "call __SCT__preempt_schedule",
                        options(att_syntax),
                    );
                }
            }
        }
        fsnotify_update_flags(dentry);
    }
    __d_rehash(dentry);
    if !::slate_support::opaque_is_null(dir) {
        end_dir_add(dir, n);
        __d_wake_in_lookup_waiters(dentry);
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    if !::slate_support::opaque_is_null(inode) {
        spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_761: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

// d_add - add dentry to hash queues
// @entry: dentry to add
// @inode: The inode to attach to this dentry
//
// This adds the entry to the hash queues and initializes @inode.
// The entry was actually filled in earlier during d_alloc().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_add")]
extern "C" fn d_add(entry: *mut dentry, inode: *mut inode) {
    if !::slate_support::opaque_is_null(inode) {
        unsafe { security_d_instantiate(entry, inode) };
        spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    }
    __d_add(entry, inode, core::ptr::null::<dentry_operations>());
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_add_762: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut inode)>, *mut ()>(
        Some(d_add),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_make_persistent")]
extern "C" fn d_make_persistent(dentry: *mut dentry, inode: *mut inode) -> *mut dentry {
    let __ret_warn_on: i32 = d_really_is_positive(dentry as *const dentry) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "763: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 763b - ., 3; .popsection\n# {0}",
                const 763i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_make_persistent_0,
                sym __slate_asm_string_d_make_persistent_1,
                const 2977i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "764: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 764b - ., 4; .popsection\n# {0}",
                const 764i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(inode) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "765: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 765b - ., 3; .popsection\n# {0}",
                const 765i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_make_persistent_2,
                sym __slate_asm_string_d_make_persistent_3,
                const 2978i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "766: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 766b - ., 4; .popsection\n# {0}",
                const 766i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    unsafe { security_d_instantiate(dentry, inode) };
    spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    __d_instantiate(dentry, inode);
    unsafe {
        (*dentry).d_flags |= DCACHE_PERSISTENT;
    }
    dget_dlock(dentry);
    if d_unhashed(dentry as *const dentry) != 0 {
        __d_rehash(dentry);
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
    dentry
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_make_persistent_767: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut inode) -> *mut dentry>, *mut ()>(
        Some(d_make_persistent),
    )
};

fn swap_names(dentry: *mut dentry, target: *mut dentry) {
    if unlikely__2!(dname_external(target as *const dentry)) != 0 {
        if unlikely__2!(dname_external(dentry as *const dentry)) != 0 {
            // Both external: swap the pointers
            unsafe {
                swap__4!(
                    (*target).__slate_anon_4.__d_name.name,
                    (*dentry).__slate_anon_4.__d_name.name
                );
            }
        } else {
            // dentry:internal, target:external.  Steal target's
            // storage and make target internal.
            unsafe {
                (*dentry).__slate_anon_4.__d_name.name = (*target).__slate_anon_4.__d_name.name;
                (*target).d_shortname = (*dentry).d_shortname;
                (*target).__slate_anon_4.__d_name.name = (*target).d_shortname.string
                    .as_mut_ptr() as *const u8;
            }
        }
    } else {
        if unlikely__2!(dname_external(dentry as *const dentry)) != 0 {
            // dentry:external, target:internal.  Give dentry's
            // storage to target and make dentry internal
            unsafe {
                (*target).__slate_anon_4.__d_name.name = (*dentry).__slate_anon_4.__d_name.name;
                (*dentry).d_shortname = (*target).d_shortname;
                (*dentry).__slate_anon_4.__d_name.name = (*dentry).d_shortname.string
                    .as_mut_ptr() as *const u8;
            }
        } else {
            // Both are internal.
            for i in 0..DNAME_INLINE_WORDS {
                unsafe {
                    swap!(
                        *(*dentry).d_shortname.words
                            .as_mut_ptr()
                            .wrapping_offset(i as isize),
                        *(*target).d_shortname.words
                            .as_mut_ptr()
                            .wrapping_offset(i as isize)
                    );
                }
            }
        }
    }
    unsafe {
        swap!(
            (*dentry).__slate_anon_4.__d_name.__slate_anon_0.hash_len,
            (*target).__slate_anon_4.__d_name.__slate_anon_0.hash_len
        );
    }
}

fn copy_name(dentry: *mut dentry, target: *mut dentry) {
    let mut old_name: *mut external_name = core::ptr::null_mut::<external_name>();
    if unlikely__2!(dname_external(dentry as *const dentry)) != 0 {
        old_name = external_name(dentry);
    }
    if unlikely__2!(dname_external(target as *const dentry)) != 0 {
        atomic_inc(unsafe { core::ptr::addr_of_mut!((*external_name(target)).count) });
        unsafe {
            (*dentry).__slate_anon_4.__d_name = (*target).__slate_anon_4.__d_name;
        }
    } else {
        unsafe {
            (*dentry).d_shortname = (*target).d_shortname;
            (*dentry).__slate_anon_4.__d_name.name = (*dentry).d_shortname.string
                .as_mut_ptr() as *const u8;
            (*dentry).__slate_anon_4.__d_name.__slate_anon_0.hash_len = (*target).__slate_anon_4.__d_name.__slate_anon_0.hash_len;
        }
    }
    if !::slate_support::opaque_is_null(old_name)
        && likely!(
            atomic_dec_and_test(unsafe { core::ptr::addr_of_mut!((*old_name).count) })
        ) != 0 {
        let ___p: *mut external_name = old_name;
        let mut ___head: *mut kvfree_rcu_head = core::ptr::null_mut();
        if !::slate_support::opaque_is_null(___p) {
            if offsetof__5!() >= 4096 {
                unsafe { __compiletime_assert_768() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            ___head = unsafe {
                core::ptr::addr_of_mut!((*___p).head) as *mut kvfree_rcu_head
            };
            unsafe { kvfree_call_rcu(___head, ___p as *mut ()) };
        }
    }
}

/// __d_move - move a dentry
/// @dentry: entry to move
/// @target: new dentry
/// @exchange: exchange the two dentries
///
/// Update the dcache to reflect the move of a file name. Negative dcache
/// entries should not be moved in this way. Caller must hold rename_lock, the
/// i_rwsem of the source and target directories (exclusively), and the sb->
/// s_vfs_rename_mutex if they differ. See lock_rename().
fn __d_move(dentry: *mut dentry, target: *mut dentry, exchange: bool) {
    let mut old_parent: *mut dentry = core::ptr::null_mut();
    let mut p: *mut dentry = core::ptr::null_mut();
    let mut dir: *mut inode = core::ptr::null_mut::<inode>();
    let mut n: u32 = 0;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(
        unsafe { (*dentry).d_inode },
    ) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "769: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 769b - ., 3; .popsection\n# {0}",
                const 769i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___d_move_0,
                sym __slate_asm_string___d_move_1,
                const 3066i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "770: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 770b - ., 4; .popsection\n# {0}",
                const 770i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let mut __v2: i64;
    let __ret_warn_on: i32 = (dentry == target) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "771: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 771b - ., 3; .popsection\n# {0}",
                const 771i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string___d_move_3,
                sym __slate_asm_string___d_move_4,
                const 3067i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "772: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 772b - ., 4; .popsection\n# {0}",
                const 772i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v2 = (__ret_warn_on != 0) as i64;
    if __v2 != 0 {
        return;
    }
    if unlikely__3!(d_ancestor(target, dentry)) != 0 {
        unsafe {
            core::arch::asm!(
                "773: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 773b - ., 3; .popsection\n# {0}",
                const 773i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string___d_move_5,
                sym __slate_asm_string___d_move_6,
                const 3070i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    old_parent = unsafe { (*dentry).d_parent };
    p = d_ancestor(old_parent, target);
    if IS_ROOT!(dentry) {
        if unlikely__3!(p) != 0 {
            unsafe {
                core::arch::asm!(
                    "774: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 774b - ., 3; .popsection\n# {0}",
                    const 774i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                    sym __slate_asm_string___d_move_7,
                    sym __slate_asm_string___d_move_8,
                    const 3074i32,
                    const 0i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
            }
            unsafe { core::hint::unreachable_unchecked() };
        }
        spin_lock(
            unsafe {
                core::ptr::addr_of_mut!((*(*target).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
    } else {
        if ::slate_support::opaque_is_null(p) {
            // target is not a descendent of dentry->d_parent
            spin_lock(
                unsafe {
                    core::ptr::addr_of_mut!((*(*target).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            unsafe {
                spin_lock_nested!(
                    core::ptr::addr_of_mut!((*old_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock),
                    DENTRY_D_LOCK_NESTED as i32
                );
            }
        } else {
            if unlikely!(p == dentry) != 0 {
                unsafe {
                    core::arch::asm!(
                        "775: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 775b - ., 3; .popsection\n# {0}",
                        const 775i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                        sym __slate_asm_string___d_move_9,
                        sym __slate_asm_string___d_move_10,
                        const 3081i32,
                        const 0i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                }
                unsafe { core::hint::unreachable_unchecked() };
            }
            spin_lock(
                unsafe {
                    core::ptr::addr_of_mut!((*old_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                },
            );
            if p != target {
                unsafe {
                    spin_lock_nested!(
                        core::ptr::addr_of_mut!((*(*target).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock),
                        DENTRY_D_LOCK_NESTED as i32
                    );
                }
            }
        }
    }
    unsafe {
        spin_lock_nested!(
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock),
            2i32
        );
        spin_lock_nested!(
            core::ptr::addr_of_mut!((*target).d_lockref.__slate_anon_0.__slate_anon_1.lock),
            3i32
        );
    }
    if unlikely__2!(d_in_lookup(target as *const dentry)) != 0 {
        dir = unsafe { (*(*target).d_parent).d_inode };
        n = start_dir_add(dir);
        __d_lookup_unhash(target);
    }
    unsafe {
        seqprop_assert!(core::ptr::addr_of_mut!((*dentry).d_seq));
    }
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
    do_write_seqcount_begin(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
    );
    unsafe {
        seqprop_assert!(core::ptr::addr_of_mut!((*target).d_seq));
    }
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*target).d_seq)) } {
        preempt_count_inc!();
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    }
    do_write_seqcount_begin_nested(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*target).d_seq)) },
        DENTRY_D_LOCK_NESTED as i32,
    );
    // unhash both
    if d_unhashed(dentry as *const dentry) == 0 {
        ___d_drop(dentry);
    }
    if d_unhashed(target as *const dentry) == 0 {
        ___d_drop(target);
    }
    // ... and switch them in the tree
    unsafe {
        (*dentry).d_parent = (*target).d_parent;
    }
    if !exchange {
        copy_name(dentry, target);
        unsafe {
            (*target).d_hash.pprev = core::ptr::null_mut::<*mut hlist_bl_node>();
            (*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.count = (*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.count
                .wrapping_add(1);
        }
        if dentry != old_parent {
            let __v11: i32 = unsafe {
                (*old_parent).d_lockref.__slate_anon_0.__slate_anon_1.count
                    .wrapping_sub(1)
            };
            unsafe {
                (*old_parent).d_lockref.__slate_anon_0.__slate_anon_1.count = __v11;
            }
            let __ret_warn_on: i32 = (__v11 == 0) as i32;
            if unlikely__2!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "776: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 776b - ., 3; .popsection\n# {0}",
                        const 776i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string___d_move_12,
                        sym __slate_asm_string___d_move_13,
                        const 3112i32,
                        const 2305i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "777: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 777b - ., 4; .popsection\n# {0}",
                        const 777i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
        } // wasn't IS_ROOT
    } else {
        unsafe {
            (*target).d_parent = old_parent;
        }
        swap_names(dentry, target);
        if hlist_unhashed(
            unsafe { core::ptr::addr_of_mut!((*target).d_sib) as *const hlist_node },
        ) == 0 {
            __hlist_del(unsafe { core::ptr::addr_of_mut!((*target).d_sib) });
        }
        unsafe {
            hlist_add_head(
                core::ptr::addr_of_mut!((*target).d_sib),
                core::ptr::addr_of_mut!((*(*target).d_parent).d_children),
            )
        };
        __d_rehash(target);
        fsnotify_update_flags(target);
    }
    if hlist_unhashed(
        unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) as *const hlist_node },
    ) == 0 {
        __hlist_del(unsafe { core::ptr::addr_of_mut!((*dentry).d_sib) });
    }
    unsafe {
        hlist_add_head(
            core::ptr::addr_of_mut!((*dentry).d_sib),
            core::ptr::addr_of_mut!((*(*dentry).d_parent).d_children),
        )
    };
    __d_rehash(dentry);
    fsnotify_update_flags(dentry);
    fscrypt_handle_d_move(dentry);
    do_write_seqcount_end(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*target).d_seq)) },
    );
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*target).d_seq)) } {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
    }
    do_write_seqcount_end(
        unsafe { seqprop_ptr!(core::ptr::addr_of_mut!((*dentry).d_seq)) },
    );
    if unsafe { seqprop_preemptible!(core::ptr::addr_of_mut!((*dentry).d_seq)) } {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
        if unlikely!(preempt_count_dec_and_test!()) != 0 {
            unsafe {
                core::arch::asm!("call __SCT__preempt_schedule", options(att_syntax));
            }
        }
    }
    if !::slate_support::opaque_is_null(dir) {
        end_dir_add(dir, n);
        __d_wake_in_lookup_waiters(target);
    }
    if (unsafe { (*dentry).d_parent }) != old_parent {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
    }
    if dentry != old_parent {
        spin_unlock(
            unsafe {
                core::ptr::addr_of_mut!((*old_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
            },
        );
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*target).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_778: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__preempt_schedule_779: *mut () = core::ptr::addr_of_mut!(__SCK__preempt_schedule)
    as *mut ();

/// d_move - move a dentry
/// @dentry: entry to move
/// @target: new dentry
///
/// Update the dcache to reflect the move of a file name. Negative
/// dcache entries should not be moved in this way. See the locking
/// requirements for __d_move.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_move")]
extern "C" fn d_move(dentry: *mut dentry, target: *mut dentry) {
    write_seqlock(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
    __d_move(dentry, target, false);
    write_sequnlock(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_move_780: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut dentry)>, *mut ()>(
        Some(d_move),
    )
};

/// d_exchange - exchange two dentries
/// @dentry1: first dentry
/// @dentry2: second dentry
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_exchange")]
extern "C" fn d_exchange(dentry1: *mut dentry, dentry2: *mut dentry) {
    write_seqlock(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(
        unsafe { (*dentry1).d_inode },
    ) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "781: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 781b - ., 3; .popsection\n# {0}",
                const 781i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_exchange_0,
                sym __slate_asm_string_d_exchange_1,
                const 3170i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "782: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 782b - ., 4; .popsection\n# {0}",
                const 782i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = ::slate_support::opaque_is_null(
        unsafe { (*dentry2).d_inode },
    ) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "783: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 783b - ., 3; .popsection\n# {0}",
                const 783i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_exchange_2,
                sym __slate_asm_string_d_exchange_3,
                const 3171i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "784: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 784b - ., 4; .popsection\n# {0}",
                const 784i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = IS_ROOT!(dentry1) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "785: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 785b - ., 3; .popsection\n# {0}",
                const 785i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_exchange_4,
                sym __slate_asm_string_d_exchange_5,
                const 3172i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "786: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 786b - ., 4; .popsection\n# {0}",
                const 786i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    let __ret_warn_on: i32 = IS_ROOT!(dentry2) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "787: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 787b - ., 3; .popsection\n# {0}",
                const 787i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_d_exchange_6,
                sym __slate_asm_string_d_exchange_7,
                const 3173i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "788: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 788b - ., 4; .popsection\n# {0}",
                const 788i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    __d_move(dentry1, dentry2, true);
    write_sequnlock(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_exchange_789: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut dentry)>, *mut ()>(
        Some(d_exchange),
    )
};

/// d_ancestor - search for an ancestor
/// @p1: ancestor dentry
/// @p2: child dentry
///
/// Returns the ancestor dentry of p2 which is a child of p1, if p1 is
/// an ancestor of p2, else NULL.
#[unsafe(no_mangle)]
extern "C" fn d_ancestor(p1: *mut dentry, p2: *mut dentry) -> *mut dentry {
    let mut p: *mut dentry = core::ptr::null_mut();
    p = p2;
    while !IS_ROOT!(p) {
        if (unsafe { (*p).d_parent }) == p1 {
            return p;
        }
        p = unsafe { (*p).d_parent };
    }
    core::ptr::null_mut::<dentry>()
}

/// This helper attempts to cope with remotely renamed directories
///
/// It assumes that the caller is already holding
/// dentry->d_parent->d_inode->i_rwsem, and rename_lock
///
/// Note: If ever the locking in lock_rename() changes, then please
/// remember to update this too...
fn __d_unalias(dentry: *mut dentry, alias: *mut dentry) -> i32 {
    let mut m1: *mut mutex = core::ptr::null_mut::<mutex>();
    let mut m2: *mut rw_semaphore = core::ptr::null_mut::<rw_semaphore>();
    let mut ret: i32 = ESTALE.wrapping_neg();
    // If alias and dentry share a parent, then no extra locks required
    '__slate_break_0: {
        if unsafe { (*alias).d_parent != (*dentry).d_parent } {
            // See lock_rename()
            if (unsafe {
                mutex_trylock(
                    core::ptr::addr_of_mut!((*(*dentry).d_sb).s_vfs_rename_mutex),
                )
            }) == 0 {
                break '__slate_break_0;
            }
            m1 = unsafe {
                core::ptr::addr_of_mut!((*(*dentry).d_sb).s_vfs_rename_mutex)
            };
            if inode_trylock_shared(unsafe { (*(*alias).d_parent).d_inode }) == 0 {
                break '__slate_break_0;
            }
            m2 = unsafe {
                core::ptr::addr_of_mut!((*(*(*alias).d_parent).d_inode).i_rwsem)
            };
        }
        if !(!::slate_support::opaque_is_null(unsafe { (*alias).d_op })
            && (unsafe { (*(*alias).d_op).d_unalias_trylock }) != None
            && !unsafe {
                (*(*alias).d_op).d_unalias_trylock.unwrap()(alias as *const dentry)
            }) {
            __d_move(alias, dentry, false);
            if !::slate_support::opaque_is_null(unsafe { (*alias).d_op })
                && (unsafe { (*(*alias).d_op).d_unalias_unlock }) != None {
                unsafe {
                    (*(*alias).d_op).d_unalias_unlock.unwrap()(alias as *const dentry)
                };
            }
            ret = 0;
        }
    }
    if !::slate_support::opaque_is_null(m2) {
        unsafe { up_read(m2) };
    }
    if !::slate_support::opaque_is_null(m1) {
        unsafe { mutex_unlock(m1) };
    }
    ret
}

#[unsafe(no_mangle)]
extern "C" fn d_splice_alias_ops(
    inode: *mut inode,
    dentry: *mut dentry,
    ops: *const dentry_operations,
) -> *mut dentry {
    if IS_ERR(inode as *const ()) {
        return ERR_CAST(inode as *const ()) as *mut dentry;
    }
    if unlikely!(!(d_unhashed(dentry as *const dentry) != 0)) != 0 {
        unsafe {
            core::arch::asm!(
                "790: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 790b - ., 3; .popsection\n# {0}",
                const 790i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_d_splice_alias_ops_0,
                sym __slate_asm_string_d_splice_alias_ops_1,
                const 3248i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    if !::slate_support::opaque_is_null(inode) {
        unsafe { security_d_instantiate(dentry, inode) };
        spin_lock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
        if unsafe { S_ISDIR!((*inode).i_mode) } {
            let mut new: *mut dentry = __d_find_dir_alias(inode);
            if unlikely__3!(new) != 0 {
                // The reference to new ensures it remains an alias
                spin_unlock(unsafe { core::ptr::addr_of_mut!((*inode).i_lock) });
                write_seqlock(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
                if unlikely__3!(d_ancestor(new, dentry)) != 0 {
                    write_sequnlock(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
                    dput(new);
                    new = ERR_PTR(ELOOP.wrapping_neg() as i64) as *mut dentry;
                    if __ratelimit__13!(core::ptr::addr_of_mut!(_rs)) != 0 {
                        unsafe {
                            printk!(
                                c"\x014VFS: Lookup of '%s' in %s %s would have caused loop\n"
                                    .as_ptr() as *mut u8,
                                (*dentry).__slate_anon_4.d_name.name,
                                (*(*(*inode).i_sb).s_type).name,
                                (*(*inode).i_sb).s_id.as_mut_ptr()
                            );
                        }
                    }
                } else {
                    if !IS_ROOT!(new) {
                        let old_parent: *mut dentry = dget(unsafe { (*new).d_parent });
                        let err: i32 = __d_unalias(dentry, new);
                        write_sequnlock(
                            unsafe { core::ptr::addr_of_mut!(rename_lock.0) },
                        );
                        if err != 0 {
                            dput(new);
                            new = ERR_PTR(err as i64) as *mut dentry;
                        }
                        dput(old_parent);
                    } else {
                        if unlikely!(
                            !(hlist_unhashed(
                                unsafe {
                                    core::ptr::addr_of_mut!((*new).d_sib) as *const hlist_node
                                },
                            ) != 0)
                        ) != 0 {
                            // secondary root getting spliced
                            spin_lock(
                                unsafe {
                                    core::ptr::addr_of_mut!((*new).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                },
                            );
                            unlink_secondary_root(new);
                            spin_unlock(
                                unsafe {
                                    core::ptr::addr_of_mut!((*new).d_lockref.__slate_anon_0.__slate_anon_1.lock)
                                },
                            );
                        }
                        __d_move(new, dentry, false);
                        write_sequnlock(
                            unsafe { core::ptr::addr_of_mut!(rename_lock.0) },
                        );
                    }
                }
                unsafe { iput(inode) };
                return new;
            }
        }
    }
    __d_add(dentry, inode, ops);
    core::ptr::null_mut::<dentry>()
}

static mut _rs: ratelimit_state = ratelimit_state {
    lock: raw_spinlock {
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
    interval: 5i32.wrapping_mul(1000i32),
    burst: 10i32,
    flags: 0u32,
    ..ratelimit_state::ZERO
};

/// d_splice_alias - splice a disconnected dentry into the tree if one exists
/// @inode:  the inode which may have a disconnected dentry
/// @dentry: a negative dentry which we want to point to the inode.
///
/// If inode is a directory and has an IS_ROOT alias, then d_move that in
/// place of the given dentry and return it, else simply d_add the inode
/// to the dentry and return NULL.
///
/// If a non-IS_ROOT directory is found, the filesystem is corrupt, and
/// we should error out: directories can't have multiple aliases.
///
/// This is needed in the lookup routine of any filesystem that is exportable
/// (via knfsd) so that we can build dcache paths to directories effectively.
///
/// If a dentry was found and moved, then it is returned.  Otherwise NULL
/// is returned.  This matches the expected return value of ->lookup.
///
/// Cluster filesystems may call this function with a negative, hashed dentry.
/// In that case, we know that the inode will be a regular file, and also this
/// will only occur during atomic_open. So we need to check for the dentry
/// being already hashed only in the final case.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_splice_alias")]
extern "C" fn d_splice_alias(inode: *mut inode, dentry: *mut dentry) -> *mut dentry {
    d_splice_alias_ops(inode, dentry, core::ptr::null::<dentry_operations>())
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_splice_alias_791: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut inode, *mut dentry) -> *mut dentry>, *mut ()>(
        Some(d_splice_alias),
    )
};

// Test whether new_dentry is a subdirectory of old_dentry.
//
// Trivially implemented using the dcache structure
// is_subdir - is new dentry a subdirectory of old_dentry
// @new_dentry: new dentry
// @old_dentry: old dentry
//
// Returns true if new_dentry is a subdirectory of the parent (at any depth).
// Returns false otherwise.
// Caller must ensure that "new_dentry" is pinned before calling is_subdir()
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.is_subdir")]
extern "C" fn is_subdir(new_dentry: *mut dentry, old_dentry: *mut dentry) -> bool {
    let mut subdir: bool = false;
    let mut seq: u32 = 0;
    if new_dentry == old_dentry {
        return true;
    }
    // Access d_parent under rcu as d_move() may change it.
    rcu_read_lock();
    seq = read_seqbegin(
        unsafe { core::ptr::addr_of_mut!(rename_lock.0) as *const seqlock },
    );
    subdir = !::slate_support::opaque_is_null(d_ancestor(old_dentry, new_dentry));
    // Try lockless once...
    if read_seqretry(
        unsafe { core::ptr::addr_of_mut!(rename_lock.0) as *const seqlock },
        seq,
    ) != 0 {
        // ...else acquire lock for progress even on deep chains.
        read_seqlock_excl(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
        subdir = !::slate_support::opaque_is_null(d_ancestor(old_dentry, new_dentry));
        read_sequnlock_excl(unsafe { core::ptr::addr_of_mut!(rename_lock.0) });
    }
    rcu_read_unlock();
    subdir
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_is_subdir_792: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry, *mut dentry) -> bool>, *mut ()>(
        Some(is_subdir),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_mark_tmpfile")]
extern "C" fn d_mark_tmpfile(file: *mut file, inode: *mut inode) {
    let dentry: *mut dentry = unsafe { (*file).__slate_anon_10.f_path.dentry };
    if ((dname_external(dentry as *const dentry) != 0
        || d_really_is_positive(dentry as *const dentry)
        || d_unlinked(dentry as *const dentry) == 0) as i64) != 0 {
        unsafe {
            core::arch::asm!(
                "793: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 793b - ., 3; .popsection\n# {0}",
                const 793i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_d_mark_tmpfile_0,
                sym __slate_asm_string_d_mark_tmpfile_1,
                const 3374i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    }
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    unsafe {
        spin_lock_nested!(
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock),
            DENTRY_D_LOCK_NESTED as i32
        );
        (*dentry).__slate_anon_4.__d_name.__slate_anon_0.__slate_anon_0.len = sprintf(
            (*dentry).d_shortname.string.as_mut_ptr(),
            c"#%llu".as_ptr() as *const u8,
            (*inode).i_ino as u64,
        ) as u32;
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_mark_tmpfile_794: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut file, *mut inode)>, *mut ()>(
        Some(d_mark_tmpfile),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_mark_tmpfile_name")]
extern "C" fn d_mark_tmpfile_name(file: *mut file, name: *const qstr) -> i32 {
    let dentry: *mut dentry = unsafe { (*file).__slate_anon_10.f_path.dentry };
    let dname: *mut u8 = unsafe { (*dentry).d_shortname.string.as_mut_ptr() };
    if ((dname_external(dentry as *const dentry) != 0
        || d_really_is_positive(dentry as *const dentry)
        || d_unlinked(dentry as *const dentry) == 0) as i64) != 0 {
        return EINVAL.wrapping_neg();
    }
    if unlikely!(
        (unsafe { (*name).__slate_anon_0.__slate_anon_0.len as u64 })
            > 5u64.wrapping_mul(core::mem::size_of::<u64>() as u64).wrapping_sub(1)
    ) != 0 {
        return ENAMETOOLONG.wrapping_neg();
    }
    spin_lock(
        unsafe {
            core::ptr::addr_of_mut!((*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    unsafe {
        spin_lock_nested!(
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock),
            DENTRY_D_LOCK_NESTED as i32
        );
        (*dentry).__slate_anon_4.__d_name.__slate_anon_0.__slate_anon_0.len = (*name).__slate_anon_0.__slate_anon_0.len;
    }
    unsafe {
        memcpy(
            dname as *mut (),
            (*name).name as *const (),
            (*name).__slate_anon_0.__slate_anon_0.len as u64,
        )
    };
    unsafe {
        *dname.wrapping_offset((*name).__slate_anon_0.__slate_anon_0.len as isize) = b'\0';
    }
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*dentry).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    spin_unlock(
        unsafe {
            core::ptr::addr_of_mut!((*(*dentry).d_parent).d_lockref.__slate_anon_0.__slate_anon_1.lock)
        },
    );
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_mark_tmpfile_name_795: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut file, *const qstr) -> i32>, *mut ()>(
        Some(d_mark_tmpfile_name),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.dcache.d_tmpfile")]
extern "C" fn d_tmpfile(file: *mut file, inode: *mut inode) {
    let dentry: *mut dentry = unsafe { (*file).__slate_anon_10.f_path.dentry };
    inode_dec_link_count(inode);
    d_mark_tmpfile(file, inode);
    d_instantiate(dentry, inode);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_tmpfile_796: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut file, *mut inode)>, *mut ()>(
        Some(d_tmpfile),
    )
};

// Obtain inode number of the parent dentry.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_d_parent_ino_799: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut dentry) -> u64>, *mut ()>(
        Some(d_parent_ino),
    )
};

#[unsafe(link_section = ".init.data")]
static mut dhash_entries: u64 = unsafe { core::mem::zeroed() };

#[unsafe(link_section = ".init.text")]
extern "C" fn set_dhash_entries(str: *mut u8) -> i32 {
    (kstrtoul(str as *const u8, 0u32, core::ptr::addr_of_mut!(dhash_entries)) == 0)
        as i32
}

#[unsafe(link_section = ".init.rodata")]
static __setup_str_set_dhash_entries: [u8; 15] = *b"dhash_entries=\0";

#[used(compiler)]
#[unsafe(link_section = ".init.setup")]
static mut __setup_set_dhash_entries: obs_kernel_param = {
    let mut __t0: obs_kernel_param = unsafe { core::mem::zeroed() };
    __t0.str = core::ptr::addr_of!(__setup_str_set_dhash_entries) as *const u8;
    __t0.setup_func = Some(set_dhash_entries);
    __t0.early = 0i32;
    __t0
};

#[unsafe(link_section = ".init.text")]
fn dcache_init_early() {
    // If hashes are distributed across NUMA nodes, defer
    // hash allocation until vmalloc space is available.
    if unsafe { hashdist } {
        return;
    }
    unsafe {
        dentry_hashtable = alloc_large_system_hash(
            c"Dentry cache".as_ptr() as *const u8,
            core::mem::size_of::<hlist_bl_head>() as u64,
            dhash_entries,
            13i32,
            HASH_EARLY | HASH_ZERO,
            core::ptr::addr_of_mut!(d_hash_shift),
            core::ptr::null_mut::<u32>(),
            2u64,
            0u64,
        ) as *mut hlist_bl_head;
        d_hash_shift = 32u32.wrapping_sub(d_hash_shift);
    }
    runtime_const_fixup(
        Some(__runtime_fixup_shift),
        unsafe { d_hash_shift as u64 },
        core::ptr::addr_of_mut!(__start_runtime_shift_d_hash_shift) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_shift_d_hash_shift) as *mut i32,
    );
    runtime_const_fixup(
        Some(__runtime_fixup_ptr),
        unsafe { dentry_hashtable as u64 },
        core::ptr::addr_of_mut!(__start_runtime_ptr_dentry_hashtable) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_ptr_dentry_hashtable) as *mut i32,
    );
}

#[unsafe(link_section = ".init.text")]
fn dcache_init() {
    let mut __slate_compound_0: kmem_cache_args = unsafe { core::mem::zeroed() };
    // A constructor could be added for stable state like the lists,
    // but it is probably not worth it because of the cache nature
    // of the dcache.
    unsafe {
        __dentry_cache = __kmem_cache_create_args(
            c"dentry".as_ptr() as *const u8,
            core::mem::size_of::<dentry>() as u32,
            core::ptr::addr_of_mut!(*{
                __slate_compound_0 = {
                    let mut __t0: kmem_cache_args = core::mem::zeroed();
                    __t0.align = core::mem::align_of::<dentry>() as u32;
                    __t0.useroffset = offsetof__84!(dentry) as u32;
                    __t0.usersize = core::mem::size_of::<[u8; 40]>() as u32;
                    __t0
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }),
            SLAB_RECLAIM_ACCOUNT!() | SLAB_PANIC!() | SLAB_ACCOUNT,
        );
    }
    runtime_const_fixup(
        Some(__runtime_fixup_ptr),
        unsafe { __dentry_cache as u64 },
        core::ptr::addr_of_mut!(__start_runtime_ptr___dentry_cache) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_ptr___dentry_cache) as *mut i32,
    );
    // Hash may have been set up in dcache_init_early
    if !unsafe { hashdist } {
        return;
    }
    unsafe {
        dentry_hashtable = alloc_large_system_hash(
            c"Dentry cache".as_ptr() as *const u8,
            core::mem::size_of::<hlist_bl_head>() as u64,
            dhash_entries,
            13i32,
            HASH_ZERO,
            core::ptr::addr_of_mut!(d_hash_shift),
            core::ptr::null_mut::<u32>(),
            2u64,
            0u64,
        ) as *mut hlist_bl_head;
        d_hash_shift = 32u32.wrapping_sub(d_hash_shift);
    }
    runtime_const_fixup(
        Some(__runtime_fixup_shift),
        unsafe { d_hash_shift as u64 },
        core::ptr::addr_of_mut!(__start_runtime_shift_d_hash_shift) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_shift_d_hash_shift) as *mut i32,
    );
    runtime_const_fixup(
        Some(__runtime_fixup_ptr),
        unsafe { dentry_hashtable as u64 },
        core::ptr::addr_of_mut!(__start_runtime_ptr_dentry_hashtable) as *mut i32,
        core::ptr::addr_of_mut!(__stop_runtime_ptr_dentry_hashtable) as *mut i32,
    );
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".init.text")]
extern "C" fn vfs_caches_init_early() {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__13!() {
        unsafe {
            INIT_HLIST_BL_HEAD!(
                (core::ptr::addr_of_mut!(in_lookup_hashtable.0) as *mut hlist_bl_head)
                    .wrapping_offset(i as isize)
            );
        }
        i = i.wrapping_add(1);
    }
    dcache_init_early();
    unsafe { inode_init_early() };
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".init.text")]
extern "C" fn vfs_caches_init() {
    unsafe { filename_init() };
    dcache_init();
    unsafe { inode_init() };
    unsafe { files_init() };
    unsafe { files_maxfiles_init() };
    unsafe { mnt_init() };
    unsafe { bdev_cache_init() };
    unsafe { chrdev_init() };
}

static __slate_asm_string___d_instantiate_0: [u8; 1] = *b"\0";

static __slate_asm_string___d_instantiate_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_0: [u8; 1] = *b"\0";

static __slate_asm_string___d_move_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_10: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_12: [u8; 1] = *b"\0";

static __slate_asm_string___d_move_13: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_3: [u8; 1] = *b"\0";

static __slate_asm_string___d_move_4: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_5: [u8; 1] = *b"\0";

static __slate_asm_string___d_move_6: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_7: [u8; 1] = *b"\0";

static __slate_asm_string___d_move_8: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string___d_move_9: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_d_exchange_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_exchange_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_exchange_2: [u8; 1] = *b"\0";

static __slate_asm_string_d_exchange_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_exchange_4: [u8; 1] = *b"\0";

static __slate_asm_string_d_exchange_5: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_exchange_6: [u8; 1] = *b"\0";

static __slate_asm_string_d_exchange_7: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_instantiate_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_instantiate_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_instantiate_new_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_instantiate_new_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_instantiate_new_2: [u8; 1] = *b"\0";

static __slate_asm_string_d_instantiate_new_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_instantiate_new_4: [u8; 1] = *b"\0";

static __slate_asm_string_d_instantiate_new_5: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_lru_add_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_d_lru_add_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_lru_add_6: [u8; 1] = *b"\0";

static __slate_asm_string_d_lru_add_7: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_lru_del_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_d_lru_del_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_lru_del_6: [u8; 1] = *b"\0";

static __slate_asm_string_d_lru_del_7: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_lru_isolate_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_d_lru_isolate_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_lru_shrink_move_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_d_lru_shrink_move_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_make_discardable_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_make_discardable_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_make_persistent_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_make_persistent_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_make_persistent_2: [u8; 1] = *b"\0";

static __slate_asm_string_d_make_persistent_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_mark_tmpfile_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_mark_tmpfile_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_set_d_op_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_set_d_op_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_set_d_op_2: [u8; 1] = *b"\0";

static __slate_asm_string_d_set_d_op_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_shrink_add_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_d_shrink_add_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_shrink_del_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_d_shrink_del_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_splice_alias_ops_0: [u8; 1] = *b"\0";

static __slate_asm_string_d_splice_alias_ops_1: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_d_walk_12: [u8; 1] = *b"\0";

static __slate_asm_string_d_walk_13: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_dentry_free_10: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_dentry_free_11: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_dentry_free_2: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_dentry_free_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_dentry_free_6: [u8; 24] = *b"dentry=%p d_flags=0x%x\n\0";

static __slate_asm_string_dentry_free_7: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_dget_parent_4: [u8; 1] = *b"\0";

static __slate_asm_string_dget_parent_5: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_fast_dput_1: [u8; 1] = *b"\0";

static __slate_asm_string_fast_dput_2: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";

static __slate_asm_string_fsnotify_update_flags_0: [u8; 1] = *b"\0";

static __slate_asm_string_fsnotify_update_flags_1: [u8; 62] = *b"/home/takashi/c-corpus/linux/include/linux/fsnotify_backend.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_rwsem_assert_held_write_nolockdep_0: [u8; 1] = *b"\0";

static __slate_asm_string_rwsem_assert_held_write_nolockdep_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/include/linux/rwsem.h\0";

static __slate_asm_string_umount_check_2: [u8; 68] = *b"BUG: Dentry %p{i=%llx,n=%pd}  still in use (%d) [unmount of %s %s]\n\0";

static __slate_asm_string_umount_check_3: [u8; 41] = *b"/home/takashi/c-corpus/linux/fs/dcache.c\0";
