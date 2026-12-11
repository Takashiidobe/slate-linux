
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
//! Copyright (c) 2016 Intel Corporation
//!
//! Permission to use, copy, modify, distribute, and sell this software and its
//! documentation for any purpose is hereby granted without fee, provided that
//! the above copyright notice appear in all copies and that both that copyright
//! notice and this permission notice appear in supporting documentation, and
//! that the name of the copyright holders not be used in advertising or
//! publicity pertaining to distribution of the software without specific,
//! written prior permission.  The copyright holders make no representations
//! about the suitability of this software for any purpose.  It is provided "as
//! is" without express or implied warranty.
//!
//! THE COPYRIGHT HOLDERS DISCLAIM ALL WARRANTIES WITH REGARD TO THIS SOFTWARE,
//! INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS, IN NO
//! EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY SPECIAL, INDIRECT OR
//! CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE,
//! DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
//! TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
//! OF THIS SOFTWARE.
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
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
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
//! Internal kernel timer frequency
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
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! LIST_HEAD_INIT - initialize a &struct list_head's links to point to itself
//! @name: name of the list_head
//! Operation not permitted
//! Value too large for defined data type
//! restart by calling sys_restart_syscall
//! @a is a power of 2 value
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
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
//! Maximum supported processors.  Setting this smaller saves quite a
//! bit of memory.  Use nr_cpu_ids instead of this except for static bitmaps.
//!
//! Places which use this should consider cpumask_var_t.
//! ilog2 - log base 2 of 32-bit or a 64-bit unsigned value
//! @n: parameter
//!
//! constant-capable log of base 2 calculation
//! - this can be used to initialise global variables from constant data, hence
//! the massive ternary operator construction
//!
//! selects the appropriately-sized optimised version depending on sizeof(n)
//! do_div - returns 2 values: calculate remainder and update new dividend
//! @n: uint64_t dividend (will be updated)
//! @base: uint32_t divisor
//!
//! Summary:
//! ``uint32_t remainder = n % base;``
//! ``n = n / base;``
//!
//! Return: (uint32_t)remainder
//!
//! NOTE: macro parameter @n is evaluated multiple times,
//! beware of side effects!
//! This looks more complex than it should be. But we need to
//! get the type for the ~ right in round_down (it needs to be
//! as wide as the result!), and we want to evaluate the macro
//! arguments just once each.
//! for_each_if - helper for handling conditionals in various for_each macros
//! @condition: The condition to check
//!
//! Typical use::
//!
//! 	#define for_each_foo_bar(x, y) \'
//! 		list_for_each_entry(x, y->list, head) \'
//! 			for_each_if(x->something == SOMETHING)
//!
//! The for_each_if() macro makes the use of for_each_foo_bar() less error
//! prone.
//! used to decode ioctl numbers..
//! The inline keyword gives the compiler room to decide to inline, or
//! not inline a function as it sees best.  However, as these functions
//! are called in both __init and non-__init functions, if they are not
//! inlined we will end up with a section mismatch error (of the type of
//! freeable items not being freed).  So we must use __always_inline here
//! to fix the problem.  If other functions in the future also end up in
//! this situation they will also need to be annotated as __always_inline
//! PAGE_SHIFT determines the page size.
//!
//! Note: This definition is required because PAGE_SHIFT is used
//! in several places throughout the codebase.
//! for_each_cpu - iterate over every cpu in a mask
//! @cpu: the (optionally unsigned) integer iterator
//! @mask: the cpumask pointer
//!
//! After the loop, cpu is >= nr_cpu_ids.
//! The generic per-CPU infrastrucutre is not suitable for
//! reading const-qualified variables.
//! Base implementations of per-CPU variable declarations and definitions, where
//! the section in which the variable is to be placed is provided by the
//! 'sec' argument.  This may be used to affect the parameters governing the
//! variable's storage.
//!
//! NOTE!  The sections for the DECLARE and for the DEFINE must match, lest
//! linkage errors occur due the compiler generating the wrong code to access
//! that section.
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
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
//! The __sme_pa() and __sme_pa_nodebug() macros are meant for use when
//! writing to or comparing values from the cr3 register.  Having the
//! encryption mask set in cr3 enables the PGD entry to be encrypted and
//! avoid special case handling of PGD allocations.
//! virt_to_page(kaddr) returns a valid pointer if and only if
//! virt_addr_valid(kaddr) returns true.
//! Sign Flag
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
//! Ensure that leaf 0x2 cache and TLB type values do not intersect,
//! since they share the same type field at struct cpuid_0x2_table.
//! writeable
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
//! signal pending
//! This function is needed by all SMP systems. It must _always_ be valid
//! from the initial startup.
//! If !LOCKDEP, the value is meaningless
//! New user namespace
//! These constants are defined in the MSan LLVM instrumentation pass.
//! ignore signal
//! bit-flags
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
//! wait_queue_entry::flags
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
//! Keep unconverted code working
//! number of env pointers
//! Generate SD flag indexes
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
//! Must be a compile-time constant, so implement it as a macro
//! Bits set in the VMA until the stack is in its final location
//! modes for vm.memfd_noexec sysctl
//! These values are stored in task->ptrace_message
//! by ptrace_stop to describe the current syscall-stop.
//! SEIZE used, enable new behavior
//! Currently, the max observed size in the kernel code is
//! JUMP_LABEL_NOP_SIZE/RELATIVEJUMP_SIZE, which are 5.
//! Raise it if needed.
//! Legacy last prefixes
//! REX2 M0
//! Kprobe status flags
//! Number of bits in the handle that stack depot doesn't use. Users may store
//! information in them via stack_depot_set/get_extra_bits.
//! See the comment in asm-generic/io.h about ioremap_np().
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
// __must_not_hold() - function attribute, caller must not hold context lock
//
// Function attribute declaring that the caller must not hold the given context
// lock instance(s).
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
// informational
// __swahw32 - return a word-swapped 32-bit value
// @x: value to wordswap
//
// __swahw32(0x12340000) is 0x00001234
// __swahb32 - return a high and low byte-swapped 32-bit value
// @x: value to byteswap
//
// __swahb32(0x12345678) is 0x34127856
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
// "rdpid" RDPID instruction
// "fsrm" Fast Short Rep Mov
// "serialize" SERIALIZE instruction
// LFENCE always serializing / synchronizes RDTSC
// BUG word(s)
// "l1tf" CPU is affected by L1 Terminal Fault
// "div0" AMD DIV0 speculation bug
// Check that the bitops prototypes are sane
// assign_bit - Assign value to a bit in memory
// @nr: the bit to set
// @addr: the address to start counting from
// @value: the value to assign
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
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
// No such device or address
// Argument list too long
// Try again
// Device or resource busy
// Text file busy
// No space left on device
// Memory page has hardware error
// Operation is not supported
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
// strtomem_pad - Copy NUL-terminated string to non-NUL-terminated buffer
//
// @dest: Pointer of destination character array (marked as __nonstring)
// @src: Pointer to NUL-terminated string
// @pad: Padding character to fill any remaining bytes of @dest after copy
//
// This is a replacement for strncpy() uses where the destination is not
// a NUL-terminated string, but with bounds checking on the source size, and
// an explicit padding character. If padding is not required, use strtomem().
//
// Note that the size of @dest is not an argument, as the length of @dest
// must be discoverable by the compiler.
// min - return minimum of two values of the same or compatible types
// @x: first value
// @y: second value
// max - return maximum of two values of the same or compatible types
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
// round_up - round up to next specified power of 2
// @x: the value to round
// @y: multiple to round up to (must be a power of 2)
//
// Rounds @x up to next multiple of @y (which must be a power of 2).
// To perform arbitrary rounding up, use roundup() below.
// Same as above but for u64 dividends. divisor must be a 32-bit
// number.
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
// No static inline type checking - see Subtlety (1) above.
// for_each_cpu_wrap - iterate over every cpu in a mask, starting at a specified location
// @cpu: the (optionally unsigned) integer iterator
// @mask: the cpumask pointer
// @start: the start location
//
// The implementation does not assume any bit in @mask is set (including @start).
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
// Are we running in atomic context?  WARNING: this macro cannot
// always detect atomic context; in particular, it cannot know about
// held spinlocks in non-preemptible kernels.  Thus it should not be
// used in the general case to determine whether sleeping is possible.
// Do not use in_atomic() in driver code.
// Overflow Flag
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
// N 32-bit words worth of info
// signal notifications exist
// rescheduling necessary
// idle is polling for TIF_NEED_RESCHED
// re-arm the timer
// For trivial one-depth nesting of a lock-class, the following
// global define can be used. (Subsystems with multiple levels
// of nesting should define their own lock-nesting subclasses.)
// SCHED_ISO: reserved but not implemented yet
// disable sas during sighandling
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
// Generate SD flag bits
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
// PT_TRACE_* event enable flags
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
// breakpoint has already gone
// probe is temporarily disabled
// probe is really optimized.
// NOTE:
// this flag is only for optimized_kprobe.
// probe is using ftrace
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
macro_rules! ARRAY_SIZE {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__30!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__2 {
    () => {
        ((core::mem::size_of::<[*const u8; 16]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__22!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__9 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 8]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__21!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__10 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 5]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__51!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__13 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__42!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__21 {
    () => {
        ((core::mem::size_of::<[*const u8; 4]>() as u64)
                / (core::mem::size_of::<*const u8>() as u64))
            .wrapping_add(__must_be_array__47!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__22 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 2]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__34!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__24 {
    () => {
        ((core::mem::size_of::<[drm_conn_prop_enum_list; 21]>() as u64)
                / (core::mem::size_of::<drm_conn_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__23!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__29 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 7]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__11!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__35 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__2!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__36 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__6!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__37 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__66!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__42 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__71!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__44 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 8]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__63!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__45 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 5]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__85!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__46 {
    () => {
        ((core::mem::size_of::<[u8; 16]>() as u64) / (core::mem::size_of::<u8>() as u64))
            .wrapping_add(__must_be_array__74!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__50 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 5]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__36!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__52 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__44!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__55 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__86!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__56 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__88!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__58 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__78!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__61 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 5]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__8!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__70 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__37!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__77 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__89!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__78 {
    () => {
        ((core::mem::size_of::<[u8; 8]>() as u64) / (core::mem::size_of::<u8>() as u64))
            .wrapping_add(__must_be_array__57!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__79 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__87!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__80 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 7]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__53!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__82 {
    () => {
        ((core::mem::size_of::<[drm_conn_prop_enum_list; 21]>() as u64)
                / (core::mem::size_of::<drm_conn_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__55!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__87 {
    () => {
        ((core::mem::size_of::<[drm_conn_prop_enum_list; 21]>() as u64)
                / (core::mem::size_of::<drm_conn_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__79!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__88 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 4]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__64!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__90 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 3]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__76!() as u64)
    };
}

/// ARRAY_SIZE - get the number of elements in array @arr
/// @arr: array to be sized
macro_rules! ARRAY_SIZE__91 {
    () => {
        ((core::mem::size_of::<[drm_prop_enum_list; 5]>() as u64)
                / (core::mem::size_of::<drm_prop_enum_list>() as u64))
            .wrapping_add(__must_be_array__58!() as u64)
    };
}

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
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
macro_rules! BUILD_BUG_ON_ZERO__3 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_3044>() as i32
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

const DRM_CONNECTOR_HDMI_PRODUCT_LEN: i32 = 16i32;

const DRM_CONNECTOR_HDMI_VENDOR_LEN: i32 = 8i32;

/// NOTE: this is deprecated in favor of drm_dbg_kms(NULL, ...).
macro_rules! DRM_DEBUG_KMS__3 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        __drm_dbg!(DRM_UT_KMS as i32, $fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

/// NOTE: this is deprecated in favor of drm_dbg_kms(NULL, ...).
macro_rules! DRM_DEBUG_KMS__8 {
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr, $__VA_ARGS____2:expr, $__VA_ARGS____3:expr, $__VA_ARGS____4:expr, $__VA_ARGS____5:expr, $__VA_ARGS____6:expr, $__VA_ARGS____7:expr) => {
        __drm_dbg!(
            DRM_UT_KMS as i32,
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

const DRM_MODE_CONNECTOR_HDMIA: i32 = 11i32;

const DRM_MODE_CONNECTOR_HDMIB: i32 = 12i32;

const DRM_MODE_CONNECTOR_VIRTUAL: i32 = 15i32;

const DRM_MODE_CONNECTOR_WRITEBACK: i32 = 18i32;

const DRM_MODE_CONTENT_TYPE_NO_DATA: i32 = 0i32;

const DRM_MODE_FLAG_3D_MASK: i32 = 0x1fi32 << 14i32;

const DRM_MODE_FLAG_PIC_AR_MASK: i32 = 0x0fi32 << 19i32;

const DRM_MODE_MATCH_3D_FLAGS: i32 = 1i32 << 3i32;

const DRM_MODE_MATCH_CLOCK: i32 = 1i32 << 1i32;

const DRM_MODE_MATCH_FLAGS: i32 = 1i32 << 2i32;

const DRM_MODE_MATCH_TIMINGS: i32 = 1i32 << 0i32;

const DRM_MODE_OBJECT_CONNECTOR: u32 = 0xc0c0c0c0u32;

const DRM_MODE_PANEL_TYPE_UNKNOWN: i32 = 0i32;

const DRM_MODE_PROP_BLOB: i32 = 1i32 << 4i32;

const DRM_MODE_PROP_ENUM: i32 = 1i32 << 3i32;

const DRM_MODE_PROP_IMMUTABLE: i32 = 1i32 << 2i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const ENODEV: i32 = 19i32;

const ENOENT: i32 = 2i32;

const ENOMEM: i32 = 12i32;

const EOPNOTSUPP: i32 = 95i32;

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__4 {
    () => {
        BUILD_BUG_ON_ZERO__3!()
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
macro_rules! GENMASK_TYPE__7 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__4!() as $t)
            .wrapping_add(
                type_max!() << $l
                    & type_max!()
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as $t),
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

macro_rules! GENMASK__6 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__7!(u64, $h, $l)
    };
}

macro_rules! GFP_KERNEL {
    () => {
        ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
            | (BIT!(___GFP_IO_BIT as i32) as u32) | (BIT!(___GFP_FS_BIT as i32) as u32)
    };
}

macro_rules! IDA_INIT_FLAGS {
    () => {
        XA_LOCK_IRQ | (4u32 | XA_FLAGS_MARK!(0u32))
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
        unlikely__2!(((($x) as *mut ()) as u64) >= (4095i32.wrapping_neg() as u64))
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

const NOTIFY_DONE: i32 = 0x0000i32;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

macro_rules! RELOC_HIDE {
    ($ptr:expr, $off:expr) => {
        (($ptr) as u64).wrapping_add(($off) as u64) as *mut ()
    };
}

const SIZE_MAX: u64 = !(0i32 as u64);

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! XA_FLAGS_MARK {
    ($mark:expr) => {
        (1u32 << (___GFP_LAST_BIT as i32) << (($mark) as u32)) as u32
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _AC__2 {
    () => {
        __AC__2!()
    };
}

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC__2 {
    () => {
        0xdead000000000000u64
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

macro_rules! __const_hweight16 {
    ($w:expr) => {
        __const_hweight8!($w).wrapping_add(__const_hweight8!(($w) >> 8i32))
    };
}

macro_rules! __const_hweight32 {
    ($w:expr) => {
        __const_hweight16!($w).wrapping_add(__const_hweight16!(($w) >> 16i32))
    };
}

/// Compile time versions of __arch_hweightN()
macro_rules! __const_hweight8 {
    ($w:expr) => {
        (!(!((($w) as u64) & 1u64 << 0i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 1i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 2i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 3i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 4i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 5i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 6i32 != 0)) as i32)
            .wrapping_add(!(!((($w) as u64) & 1u64 << 7i32 != 0)) as i32) as u32
    };
}

macro_rules! __drm_dbg {
    ($cat:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        unsafe {
            __drm_dev_dbg(
                core::ptr::null_mut::<_ddebug>(),
                core::ptr::null::<device>(),
                ($cat) as u32,
                ($fmt) as *const u8,
                $($__VA_ARGS__,)*
            )
        };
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

macro_rules! __must_be_array__2 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1273>() as i32
    };
}

macro_rules! __must_be_array__6 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2468>() as i32
    };
}

macro_rules! __must_be_array__8 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2213>() as i32
    };
}

macro_rules! __must_be_array__11 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1341>() as i32
    };
}

macro_rules! __must_be_array__21 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1301>() as i32
    };
}

macro_rules! __must_be_array__22 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1385>() as i32
    };
}

macro_rules! __must_be_array__23 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_129>() as i32
    };
}

macro_rules! __must_be_array__30 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1890>() as i32
    };
}

macro_rules! __must_be_array__34 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1883>() as i32
    };
}

macro_rules! __must_be_array__36 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2722>() as i32
    };
}

macro_rules! __must_be_array__37 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1929>() as i32
    };
}

macro_rules! __must_be_array__42 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1452>() as i32
    };
}

macro_rules! __must_be_array__44 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_3201>() as i32
    };
}

macro_rules! __must_be_array__47 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1476>() as i32
    };
}

macro_rules! __must_be_array__51 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1328>() as i32
    };
}

macro_rules! __must_be_array__53 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1958>() as i32
    };
}

macro_rules! __must_be_array__55 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_121>() as i32
    };
}

macro_rules! __must_be_array__57 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_614_3>() as i32
    };
}

macro_rules! __must_be_array__58 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2223>() as i32
    };
}

macro_rules! __must_be_array__63 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1286>() as i32
    };
}

macro_rules! __must_be_array__64 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1860>() as i32
    };
}

macro_rules! __must_be_array__66 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_3303>() as i32
    };
}

macro_rules! __must_be_array__71 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1182>() as i32
    };
}

macro_rules! __must_be_array__74 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_615_3>() as i32
    };
}

macro_rules! __must_be_array__76 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2931>() as i32
    };
}

macro_rules! __must_be_array__78 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2525>() as i32
    };
}

macro_rules! __must_be_array__79 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_141>() as i32
    };
}

macro_rules! __must_be_array__85 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1319>() as i32
    };
}

macro_rules! __must_be_array__86 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1266>() as i32
    };
}

macro_rules! __must_be_array__87 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2346>() as i32
    };
}

macro_rules! __must_be_array__88 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_2481>() as i32
    };
}

macro_rules! __must_be_array__89 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_1935>() as i32
    };
}

macro_rules! __must_be_byte_array {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_614>() as i32
    };
}

macro_rules! __must_be_byte_array__2 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_615>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__2 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_614_4>() as i32
    };
}

/// Require C Strings (i.e. NUL-terminated) lack the "nonstring" attribute.
macro_rules! __must_be_cstr__9 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_615_4>() as i32
    };
}

macro_rules! __must_be_noncstr {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_614_2>() as i32
    };
}

macro_rules! __must_be_noncstr__2 {
    () => {
        core::mem::size_of::<__SlateRecord_drm_connector_c_615_2>() as i32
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
macro_rules! __native_word__13 {
    () => {
        ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<u8>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i16>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
                == ((const { core::mem::size_of::<i32>() }) as u64)
            || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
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
        if is_signed_type!() {
            2i32.wrapping_add(__is_nonneg!($ux) as i32)
        } else {
            1i32
                .wrapping_add(
                    2i32
                        .wrapping_mul(
                            (((const { core::mem::size_of::<u64>() }) as u64) < 4) as i32,
                        ),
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

macro_rules! __types_ok__2 {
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

macro_rules! arch_atomic_fetch_sub {
    ($i:expr, $v:expr) => {
        arch_atomic_fetch_add($i.wrapping_neg(), $v)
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
macro_rules! container_of__8 {
    ($ptr:expr) => {
        {
            let mut __v: *mut drm_display_mode;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__5!() as isize)) as *mut ())
                    as *mut drm_display_mode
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
macro_rules! container_of__33 {
    ($ptr:expr) => {
        {
            let mut __v: *mut drm_connector;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__18!() as isize)) as *mut ())
                    as *mut drm_connector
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
macro_rules! container_of__35 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__77!($type) as isize)) as *mut ())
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
macro_rules! container_of__16 {
    ($ptr:expr) => {
        {
            let mut __v: *const drm_display_mode;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__5!() as isize)) as *mut ())
                    as *const drm_display_mode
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
macro_rules! container_of__9 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__10!($type) as isize)) as *mut ())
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
macro_rules! container_of__6 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__7!($type) as isize)) as *mut ())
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
macro_rules! container_of__7 {
    ($ptr:expr) => {
        {
            let mut __v: *mut drm_encoder;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__8!() as isize)) as *mut ())
                    as *mut drm_encoder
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
macro_rules! container_of__66 {
    ($ptr:expr) => {
        {
            let mut __v: *mut drm_connector;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__48!() as isize)) as *mut ())
                    as *mut drm_connector
            };
            __v
        }
    };
}

/// Need to take variadic arguments even though we don't use them, as dev_fmt()
/// may only just have been expanded and may result in multiple arguments.
macro_rules! dev_printk_index_emit {
    () => {
        printk_index_subsys_emit!();
    };
}

macro_rules! dev_printk_index_wrap__2 {
    ($dev:expr, $fmt:expr) => {
        dev_printk_index_emit!();
        unsafe { _dev_err(($dev) as *const device, ($fmt) as *const u8) };
    };
}

macro_rules! dev_printk_index_wrap {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_err(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! dev_printk_index_wrap__3 {
    ($dev:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        dev_printk_index_emit!();
        unsafe {
            _dev_warn(($dev) as *const device, ($fmt) as *const u8, $($__VA_ARGS__,)*)
        };
    };
}

macro_rules! drm_dbg_kms {
    ($drm:expr, $fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        drm_dev_dbg!(
            __drm_to_dev(($drm) as *const drm_device),
            DRM_UT_KMS as i32,
            $fmt,
            $__VA_ARGS____0,
            $__VA_ARGS____1
        );
    };
}

macro_rules! drm_dev_dbg {
    ($dev:expr, $cat:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        unsafe {
            __drm_dev_dbg(
                core::ptr::null_mut::<_ddebug>(),
                ($dev) as *const device,
                ($cat) as u32,
                ($fmt) as *const u8,
                $($__VA_ARGS__,)*
            )
        };
    };
}

/// drmm_add_action_or_reset - add a managed release action to a &drm_device
/// @dev: DRM device
/// @action: function which should be called when @dev is released
/// @data: opaque pointer, passed to @action
///
/// Similar to drmm_add_action(), with the only difference that upon failure
/// @action is directly called for any cleanup work necessary on failures.
macro_rules! drmm_add_action_or_reset__5 {
    ($dev:expr, $action:expr, $data:expr) => {
        unsafe {
            __drmm_add_action_or_reset(
                $dev,
                $action,
                ($data) as *mut (),
                c"drm_connector_cleanup_action".as_ptr() as *const u8,
            )
        }
    };
}

macro_rules! fwnode_call_void_op {
    ($fwnode:expr, $op:ident) => {
        if fwnode_has_op!($fwnode, $op) {
            unsafe { (*(*$fwnode).ops).$op.unwrap()($fwnode) };
        }
    };
}

macro_rules! fwnode_has_op {
    ($fwnode:expr, $op:ident) => {
        !IS_ERR_OR_NULL(($fwnode) as *const ())
            && !::slate_support::opaque_is_null(unsafe { (*$fwnode).ops })
            && (unsafe { (*(*$fwnode).ops).$op }) != None
    };
}

macro_rules! hweight32 {
    ($w:expr) => {
        {
            let __v: u32 = if unsafe { __slate_intrinsic_1c5364fcd9da51fe($w) } {
                __const_hweight32!($w)
            } else {
                __arch_hweight32($w)
            };
            __v
        }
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
            core::mem::size_of::<u32>() as u64,
            0u64,
        );
    };
}

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type {
    () => {
        (1i32.wrapping_neg() as u64) < (1i32 as u64)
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
macro_rules! list_entry__3 {
    ($ptr:expr) => {
        container_of__7!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__7 {
    ($ptr:expr, $type:ty) => {
        container_of__9!($ptr, $type)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__4 {
    ($ptr:expr) => {
        container_of__8!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__10 {
    ($ptr:expr) => {
        container_of__16!($ptr)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__34 {
    ($ptr:expr) => {
        container_of__66!($ptr)
    };
}

/// list_entry_is_head - test if the entry points to the head of the list
/// @pos:	the type * to cursor
/// @head:	the head for your list.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry_is_head__2 {
    ($pos:expr, $head:expr, $member:ident) => {
        list_is_head(unsafe { core::ptr::addr_of!((*$pos).$member) }, $head)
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
macro_rules! list_first_entry__22 {
    ($ptr:expr) => {
        unsafe { list_entry__34!((*$ptr).next) }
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
macro_rules! list_first_entry__12 {
    ($ptr:expr) => {
        unsafe { list_entry__10!((*$ptr).next) }
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry__4 {
    ($ptr:expr) => {
        unsafe { list_entry__4!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__4!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__29 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__34!((*$pos).$member.next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__14 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__10!((*$pos).$member.next) }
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

/// llist_entry - get the struct of this entry
/// @ptr:	the &struct llist_node pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the llist_node within the struct.
macro_rules! llist_entry {
    ($ptr:expr) => {
        container_of__33!($ptr)
    };
}

macro_rules! lock_acquire {
    () => {};
}

macro_rules! lock_acquire_shared_recursive {
    () => {
        lock_acquire!();
    };
}

macro_rules! lock_release {
    () => {};
}

macro_rules! lockdep_assert_held {
    ($l:expr) => {
        __assume_ctx_lock!($l);
    };
}

/// member_address_is_nonnull - check whether the member address is not NULL
/// @ptr:	the object pointer (struct type * that contains the llist_node)
/// @member:	the name of the llist_node within the struct.
///
/// This macro is conceptually the same as
/// 	&ptr->member != NULL
/// but it works around the fact that compilers can decide that taking a member
/// address is never a NULL pointer.
///
/// Real objects that start at a high address and have a member at NULL are
/// unlikely to exist, but such pointers may be returned e.g. by the
/// container_of() macro.
macro_rules! member_address_is_nonnull {
    ($ptr:expr) => {
        (($ptr) as u64).wrapping_add(offsetof__18!()) != 0
    };
}

macro_rules! obj_to_connector {
    ($x:expr) => {
        {
            let mut __v: *mut drm_connector;
            __v = unsafe {
                (((($x) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof!(drm_connector) as isize)) as *mut ())
                    as *mut drm_connector
            };
            __v
        }
    };
}

macro_rules! offsetof__13 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, base.refcount) as u64
    };
}

macro_rules! offsetof__10 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, head) as u64
    };
}

macro_rules! offsetof__18 {
    () => {
        core::mem::offset_of!(drm_connector, free_node) as u64
    };
}

macro_rules! offsetof__48 {
    () => {
        core::mem::offset_of!(drm_connector, global_connector_list_entry) as u64
    };
}

macro_rules! offsetof__7 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, refcount) as u64
    };
}

macro_rules! offsetof__57 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, mode_config.connector_free_work) as u64
    };
}

macro_rules! offsetof__5 {
    () => {
        core::mem::offset_of!(drm_display_mode, head) as u64
    };
}

macro_rules! offsetof__8 {
    () => {
        core::mem::offset_of!(drm_encoder, head) as u64
    };
}

macro_rules! offsetof__77 {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, privacy_screen_notifier) as u64
    };
}

macro_rules! offsetof {
    ($TYPE:ty) => {
        core::mem::offset_of!($TYPE, base) as u64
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
    ($fmt:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        printk_index_wrap!($fmt, $__VA_ARGS____0, $__VA_ARGS____1);
    };
}

/// Some subsystems have their own custom printk that applies a va_format to a
/// generic format, for example, to include a device number or other metadata
/// alongside the format supplied by the caller.
///
/// In order to store these in the way they would be emitted by the printk
/// infrastructure, the subsystem provides us with the start, fixed string, and
/// any subsequent text in the format string.
///
/// We take a variable argument list as pr_fmt/dev_fmt/etc are sometimes passed
/// as multiple arguments (eg: `"%s: ", "blah"`), and we must only take the
/// first one.
///
/// subsys_fmt_prefix must be known at compile time, or compilation will fail
/// (since this is a mistake). If fmt or level is not known at compile time, no
/// index entry will be made (since this can legitimately happen).
macro_rules! printk_index_subsys_emit {
    () => {
        __printk_index_emit!();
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

macro_rules! spin_lock_irqsave {
    ($lock:expr, $flags:expr) => {
        raw_spin_lock_irqsave!(spinlock_check($lock), $flags);
        __release!();
        __acquire!();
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

macro_rules! type_max {
    () => {
        __type_max!()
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
    static mut __SCK__WARN_trap: static_call_key;
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut system_percpu_wq: *mut workqueue_struct;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __WARN_trap(arg0: *mut bug_entry, ...);
    fn __SCT__WARN_trap(arg0: *mut bug_entry, ...);
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __compiletime_assert_4();
    fn __compiletime_assert_5();
    fn __compiletime_assert_6();
    fn __compiletime_assert_9();
    fn __compiletime_assert_10();
    fn __xchg_wrong_size();
    fn __cmpxchg_wrong_size();
    fn __xadd_wrong_size();
    fn _find_next_bit(arg0: *const u64, arg1: u64, arg2: u64) -> u64;
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn memcmp(arg0: *const (), arg1: *const (), arg2: u64) -> i32;
    fn strlen(arg0: *const u8) -> u64;
    fn strncmp(arg0: *const u8, arg1: *const u8, arg2: u64) -> i32;
    fn strnlen(arg0: *const u8, arg1: u64) -> u64;
    fn kmemdup_noprof(arg0: *const (), arg1: u64, arg2: u32) -> *mut ();
    fn memcpy_and_pad(arg0: *mut (), arg1: u64, arg2: *const (), arg3: u64, arg4: i32);
    fn snprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn kasprintf(arg0: u32, arg1: *const u8, ...) -> *mut u8;
    fn __compiletime_assert_58();
    fn __bad_size_call_parameter();
    fn __compiletime_assert_62();
    fn _raw_spin_lock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_lock_irqsave(arg0: *mut raw_spinlock) -> u64;
    fn _raw_spin_unlock_irq(arg0: *mut raw_spinlock);
    fn _raw_spin_unlock_irqrestore(arg0: *mut raw_spinlock, arg1: u64);
    fn mutex_init_generic(arg0: *mut mutex);
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn refcount_warn_saturate(arg0: *mut refcount_struct, arg1: u32);
    fn queue_work_on(
        arg0: i32,
        arg1: *mut workqueue_struct,
        arg2: *mut work_struct,
    ) -> bool;
    fn idr_alloc(arg0: *mut idr, arg1: *mut (), arg2: i32, arg3: i32, arg4: u32) -> i32;
    fn idr_remove(arg0: *mut idr, arg1: u64) -> *mut ();
    fn idr_get_next(arg0: *mut idr, arg1: *mut i32) -> *mut ();
    fn ida_alloc_range(arg0: *mut ida, arg1: u32, arg2: u32, arg3: u32) -> i32;
    fn ida_free(arg0: *mut ida, arg1: u32);
    fn ida_destroy(arg0: *mut ida);
    fn drm_is_current_master(arg0: *mut drm_file) -> bool;
    fn _dev_err(arg0: *const device, arg1: *const u8, ...);
    fn _dev_warn(arg0: *const device, arg1: *const u8, ...);
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn capable(arg0: i32) -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_388();
    fn __compiletime_assert_409();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_415();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn dev_driver_string(arg0: *const device) -> *const u8;
    fn drm_mode_object_find(
        arg0: *mut drm_device,
        arg1: *mut drm_file,
        arg2: u32,
        arg3: u32,
    ) -> *mut drm_mode_object;
    fn drm_mode_object_get(arg0: *mut drm_mode_object);
    fn drm_mode_object_put(arg0: *mut drm_mode_object);
    fn drm_object_property_set_value(
        arg0: *mut drm_mode_object,
        arg1: *mut drm_property,
        arg2: u64,
    ) -> i32;
    fn drm_object_attach_property(
        arg0: *mut drm_mode_object,
        arg1: *mut drm_property,
        arg2: u64,
    );
    fn drm_property_create(
        arg0: *mut drm_device,
        arg1: u32,
        arg2: *const u8,
        arg3: i32,
    ) -> *mut drm_property;
    fn drm_property_create_enum(
        arg0: *mut drm_device,
        arg1: u32,
        arg2: *const u8,
        arg3: *const drm_prop_enum_list,
        arg4: i32,
    ) -> *mut drm_property;
    fn drm_property_create_range(
        arg0: *mut drm_device,
        arg1: u32,
        arg2: *const u8,
        arg3: u64,
        arg4: u64,
    ) -> *mut drm_property;
    fn drm_property_create_bool(
        arg0: *mut drm_device,
        arg1: u32,
        arg2: *const u8,
    ) -> *mut drm_property;
    fn drm_property_add_enum(arg0: *mut drm_property, arg1: u64, arg2: *const u8) -> i32;
    fn drm_property_destroy(arg0: *mut drm_device, arg1: *mut drm_property);
    fn drm_property_replace_global_blob(
        arg0: *mut drm_device,
        arg1: *mut *mut drm_property_blob,
        arg2: u64,
        arg3: *const (),
        arg4: *mut drm_mode_object,
        arg5: *mut drm_property,
    ) -> i32;
    fn drm_modeset_lock(
        arg0: *mut drm_modeset_lock,
        arg1: *mut drm_modeset_acquire_ctx,
    ) -> i32;
    fn drm_modeset_unlock(arg0: *mut drm_modeset_lock);
    fn drm_mode_destroy(arg0: *mut drm_device, arg1: *mut drm_display_mode);
    fn drm_mode_convert_to_umode(
        arg0: *mut drm_mode_modeinfo,
        arg1: *const drm_display_mode,
    );
    fn drm_mode_match(
        arg0: *const drm_display_mode,
        arg1: *const drm_display_mode,
        arg2: u32,
    ) -> bool;
    fn drm_mode_parse_command_line_for_connector(
        arg0: *const u8,
        arg1: *const drm_connector,
        arg2: *mut drm_cmdline_mode,
    ) -> bool;
    fn __drmm_add_action_or_reset(
        arg0: *mut drm_device,
        arg1: Option<unsafe extern "C" fn(*mut drm_device, *mut ())>,
        arg2: *mut (),
        arg3: *const u8,
    ) -> i32;
    fn __drm_dev_dbg(
        arg0: *mut _ddebug,
        arg1: *const device,
        arg2: u32,
        arg3: *const u8,
        ...
    );
    fn drm_sysfs_hotplug_event(arg0: *mut drm_device);
    fn drm_sysfs_connector_hotplug_event(arg0: *mut drm_connector);
    fn drm_sysfs_connector_property_event(
        arg0: *mut drm_connector,
        arg1: *mut drm_property,
    );
    fn drm_get_panel_orientation_quirk(arg0: i32, arg1: i32) -> i32;
    fn platform_device_unregister(arg0: *mut platform_device);
    fn video_get_options(arg0: *const u8) -> *const u8;
    fn drm_mode_create_dumb(
        arg0: *mut drm_device,
        arg1: *mut drm_mode_create_dumb,
        arg2: *mut drm_file,
    ) -> i32;
    fn __drm_mode_object_add(
        arg0: *mut drm_device,
        arg1: *mut drm_mode_object,
        arg2: u32,
        arg3: bool,
        arg4: Option<unsafe extern "C" fn(*mut kref)>,
    ) -> i32;
    fn drm_mode_object_register(arg0: *mut drm_device, arg1: *mut drm_mode_object);
    fn drm_mode_object_unregister(arg0: *mut drm_device, arg1: *mut drm_mode_object);
    fn drm_mode_object_get_properties(
        arg0: *mut drm_mode_object,
        arg1: bool,
        arg2: bool,
        arg3: *mut u32,
        arg4: *mut u64,
        arg5: *mut u32,
    ) -> i32;
    fn drm_mode_obj_set_property_ioctl(
        arg0: *mut drm_device,
        arg1: *mut (),
        arg2: *mut drm_file,
    ) -> i32;
    fn drm_ioctl_flags(arg0: u32, arg1: *mut u32) -> bool;
    fn drm_sysfs_connector_add(arg0: *mut drm_connector) -> i32;
    fn drm_sysfs_connector_add_late(arg0: *mut drm_connector) -> i32;
    fn drm_sysfs_connector_remove_early(arg0: *mut drm_connector);
    fn drm_sysfs_connector_remove(arg0: *mut drm_connector);
    fn drm_debugfs_connector_add(arg0: *mut drm_connector);
    fn drm_debugfs_connector_remove(arg0: *mut drm_connector);
    fn __compiletime_assert_548();
    fn __compiletime_assert_551();
    fn __compiletime_assert_552();
    fn __compiletime_assert_555();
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
    #[link_name = "llvm.objectsize.i64.p0"]
    fn __slate_intrinsic_e3a60dcca69d9a8e(
        arg0: *const u8,
        arg1: bool,
        arg2: bool,
        arg3: bool,
    ) -> u64;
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
#[inline(always)]
fn __must_check_overflow(overflow: bool) -> bool {
    unlikely__2!(overflow) != 0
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
struct static_call_site {
    addr: i32,
    key: i32,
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

#[inline(always)]
unsafe extern "C" fn __WARN_validate_printf(fmt: *const u8, mut __va_args: ...) {}

// inhibit tail-call optimization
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
struct lockdep_map {}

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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_find_h_67 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct va_format {
    fmt: *const u8,
    va: *mut core::ffi::VaList<'static>,
}

// pr_warn - Print a warning-level message
// @fmt: format string
// @...: arguments for the format string
//
// This macro expands to a printk with KERN_WARNING loglevel. It uses pr_fmt()
// to generate the format string.
#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_jump_label_h_95 {
    r#type: u64,
    entries: *mut jump_entry,
    next: *mut static_key_mod,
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
struct static_key_mod {}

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
fn __arch_hweight32(w: u32) -> u32 {
    let mut res: u32 = 0;
    unsafe {
        core::arch::asm!(
            "# ALT: oldinstr\n771:\n\tcall __sw_hweight32\n772:\n# ALT: padding\n.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90\n773:\n.pushsection .altinstructions, \"aM\", @progbits, 14\n .long 771b - .\n .long 774f - .\n .4byte ( 4*32+23)\n .byte 773b-771b\n .byte 775f-774f\n.popsection\n.pushsection .altinstr_replacement, \"ax\"\n912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n# ALT: replacement\n774:\n\tpopcntl %edi, %eax\n775:\n.popsection\n",
            lateout("ax") res,
            in("di") w,
            options(pure, nomem, att_syntax),
        );
    }
    res
}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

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

// instrument_get_user() - add instrumentation to get_user()-like macros
// @to: destination variable, may not be address-taken
//
// get_user() and friends are fragile, so it may depend on the implementation
// whether the instrumentation happens before or after the data is copied from
// the userspace.
// LIST_HEAD - definition of a &struct list_head with initialization values
// @name: name of the list_head
fn INIT_LIST_HEAD(list: *mut list_head) {
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_4() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*list).next, list);
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_5() };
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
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
        unsafe { __compiletime_assert_6() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    unsafe {
        __WRITE_ONCE!((*prev).next, new);
    }
}

fn list_add_tail(new: *mut list_head, head: *mut list_head) {
    __list_add(new, unsafe { (*head).prev }, head);
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
    }
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_9() };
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

fn list_del(entry: *mut list_head) {
    __list_del_entry(entry);
    unsafe {
        (*entry).next = (((0x100i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
        (*entry).prev = (((0x122i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
    }
}

fn list_del_init(entry: *mut list_head) {
    __list_del_entry(entry);
    INIT_LIST_HEAD(entry);
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
}

fn list_empty(head: *const list_head) -> i32 {
    let mut __v0: *mut list_head;
    if !(__native_word!()
        || ((const { core::mem::size_of::<*mut list_head>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_10() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of!((*head).next) as *const *mut list_head,
        )
    };
    (__v0 == (head as *mut list_head)) as i32
}

// list_for_each	-	iterate over a list
// @pos:	the &struct list_head to use as a loop cursor.
// @head:	the head for your list.
// list_for_each_entry	-	iterate over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
// list_for_each_entry_continue - continue iteration over list of given type
// @pos:	the type * to use as a loop cursor.
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
//
// Continue to iterate over list of given type, continuing after
// the current position.
// list_for_each_entry_safe - iterate over list of given type safe against removal of list entry
// @pos:	the type * to use as a loop cursor.
// @n:		another type * to use as temporary storage
// @head:	the head for your list.
// @member:	the name of the list_head within the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
}

#[inline(always)]
fn arch_atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    unsafe {
        __WRITE_ONCE__2!((*v).counter, i);
    }
}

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
    if unlikely__2!(!success) != 0 {
        unsafe {
            *_old = __old;
        }
    }
    __v0 = success as i64;
    __v0 != 0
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
fn raw_atomic_fetch_sub_release(i: i32, v: *mut __SlateRecord_types_h_188) -> i32 {
    arch_atomic_fetch_sub!(i, v)
}

#[inline(always)]
fn raw_atomic_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    arch_atomic_try_cmpxchg(v, old, new)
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
struct perf_event {}

#[inline(always)]
fn atomic_set(v: *mut __SlateRecord_types_h_188, i: i32) {
    instrument_atomic_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_set(v, i);
}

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
fn atomic_try_cmpxchg_relaxed(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    instrument_read_write(
        (old as *mut i32) as *const (),
        core::mem::size_of::<i32>() as u64,
    );
    raw_atomic_try_cmpxchg_relaxed(v, old, new)
}

#[inline(always)]
fn ERR_PTR(error: i64) -> *mut () {
    error as *mut ()
}

#[inline(always)]
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

#[inline(always)]
fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
}

#[inline(always)]
fn IS_ERR_OR_NULL(ptr: *const ()) -> bool {
    unlikely__2!(ptr.is_null()) != 0 || IS_ERR_VALUE!(ptr as u64) != 0
}

#[inline(always)]
fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        let mut val: u64 = 0;
        if unlikely__2!(offset >= size) != 0 {
            return size;
        }
        val = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs!(val) } else { size };
    }
    unsafe { _find_next_bit(addr, size, offset) }
}

// for_each_set_bit_wrap - iterate over all set bits starting from @start, and
// wrapping around the end of bitmap.
// @bit: offset for current iteration
// @addr: bitmap address to base the search on
// @size: bitmap size in number of bits
// @start: Starting bit for bitmap traversing, wrapping around the bitmap end
#[repr(C)]
#[derive(Clone, Copy)]
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key {
    enabled: __SlateRecord_types_h_188,
    __slate_anon_1: __SlateRecord_jump_label_h_95,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

#[repr(C)]
#[derive(Clone, Copy)]
struct jump_entry {
    code: i32,
    target: i32,
    key: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_true {
    key: static_key,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

#[repr(C)]
#[derive(Clone, Copy)]
struct static_key_false {
    key: static_key,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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

// llist_for_each_entry_safe - iterate over some deleted entries of lock-less list of given type
// 			       safe against removal of list entry
// @pos:	the type * to use as a loop cursor.
// @n:		another type * to use as temporary storage
// @node:	the first entry of deleted list entries.
// @member:	the name of the llist_node with the struct.
//
// In general, some entries of the lock-less list can be traversed
// safely only after being removed from list, so start with an entry
// instead of list head.
//
// If being used on entries deleted from lock-less list directly, the
// traverse order is from the newest to the oldest added entry.  If
// you want to traverse from the oldest to the newest, you must
// reverse the order by yourself before traversing.
fn llist_add_batch(
    new_first: *mut llist_node,
    new_last: *mut llist_node,
    head: *mut llist_head,
) -> bool {
    let mut __v0: *mut llist_node;
    if !(__native_word__13!()
        || ((const { core::mem::size_of::<*mut llist_node>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_58() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = unsafe {
        core::ptr::read_volatile(
            core::ptr::addr_of_mut!((*head).first) as *const *mut llist_node,
        )
    };
    let mut first: *mut llist_node = __v0;
    loop {
        unsafe {
            (*new_last).next = first;
        }
        let mut __v2: i64;
        let __v3: *mut *mut llist_node = unsafe {
            core::ptr::addr_of_mut!((*head).first)
        };
        let __v4: *mut *mut llist_node = core::ptr::addr_of_mut!(first);
        kcsan_mb!();
        instrument_atomic_read_write(
            __v3 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        instrument_read_write(
            __v4 as *const (),
            core::mem::size_of::<*mut llist_node>() as u64,
        );
        let mut __v5: i64;
        let mut __v6: bool = false;
        let __v7: *mut *mut llist_node = __v4;
        let mut __v8: *mut llist_node = unsafe { *__v7 };
        let __v9: *mut llist_node = new_first;
        match (const { core::mem::size_of::<*mut llist_node>() }) as u64 {
            1 => {
                let __v10: *mut u8 = __v3 as *mut u8;
                let __t0: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgb {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t0,
                        in(reg) __v10,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t0 != 0;
            }
            2 => {
                let __v12: *mut u16 = __v3 as *mut u16;
                let __t1: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgw {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t1,
                        in(reg) __v12,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t1 != 0;
            }
            4 => {
                let __v13: *mut u32 = __v3 as *mut u32;
                let __t2: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgl {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t2,
                        in(reg) __v13,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t2 != 0;
            }
            8 => {
                let __v14: *mut u64 = __v3 as *mut u64;
                let __t3: u8;
                unsafe {
                    core::arch::asm!(
                        "lock cmpxchgq {2:r}, ({1:r})\nsetz {0}",
                        lateout(reg_byte) __t3,
                        in(reg) __v14,
                        in(reg) __v9,
                        inlateout("ax") __v8 => __v8,
                        options(nostack, att_syntax),
                    );
                }
                __v6 = __t3 != 0;
            }
            _ => {
                unsafe { __cmpxchg_wrong_size() };
            }
        }
        if unlikely__2!(!__v6) != 0 {
            unsafe {
                *__v7 = __v8;
            }
        }
        __v5 = __v6 as i64;
        __v2 = __v5;
        if __v2 != 0 {
            break;
        }
    }
    ::slate_support::opaque_is_null(first)
}

fn llist_add(new: *mut llist_node, head: *mut llist_head) -> bool {
    llist_add_batch(new, new, head)
}

fn llist_del_all(head: *mut llist_head) -> *mut llist_node {
    let mut __v0: *mut llist_node;
    let __ai_ptr: *mut *mut llist_node = unsafe {
        core::ptr::addr_of_mut!((*head).first)
    };
    kcsan_mb!();
    instrument_atomic_read_write(
        __ai_ptr as *const (),
        core::mem::size_of::<*mut llist_node>() as u64,
    );
    let mut __v1: *mut llist_node;
    let mut __ret: *mut llist_node = core::ptr::null_mut::<llist_node>();
    match (const { core::mem::size_of::<*mut llist_node>() }) as u64 {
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
                    "xchgl {0:r}, ({1:r})",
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
    __v0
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
struct hrtimer_clock_base {}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_62() };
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
struct range {
    start: u64,
    end: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seccomp_filter {}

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
    __slate_bits_0: __slate_bits::__SlateBits150U0,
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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct orc_entry {
    sp_offset: i16,
    bp_offset: i16,
    __slate_bits_0: __slate_bits::__SlateBits151U0,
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
    __slate_bits_0: __slate_bits::__SlateBits152U0,
    pkru: u32,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_range {
    start_ip: u64,
    len: u32,
    pop_size32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_unlock_cs_ranges {
    cs_ranges: [futex_unlock_cs_range; 2],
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
struct futex_mm_data {
    phash: futex_mm_phash,
    unlock: futex_unlock_cs_ranges,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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
struct refcount_struct {
    refs: __SlateRecord_types_h_188,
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
struct rlimit {
    rlim_cur: u64,
    rlim_max: u64,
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
struct __SlateRecord_signal_h_23 {
    sig: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_file {}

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
struct task_delay_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_exec_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct task_group {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_flags {}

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
struct __SlateRecord_sched_h_791 {
    blocked: u8,
    need_qs: u8,
    exp_hint: u8,
    need_mb: u8,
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
struct page_frag {
    page: *mut page,
    offset: u32,
    size: u32,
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
struct posix_cputimers {
    bases: [posix_cputimer_base; 3],
    timers_active: u32,
    expiry_active: u32,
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
struct posix_cputimers_work {
    work: callback_head,
    mutex: mutex,
    scheduled: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_work {
    node: __call_single_node,
    func: Option<unsafe extern "C" fn(*mut irq_work)>,
    irqwait: rcuwait,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct mm_cid_pcpu {
    cid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwsem_waiter {}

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
struct uprobe {}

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
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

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
struct xol_area {}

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
    __slate_bits_0: __slate_bits::__SlateBits284U0,
    dl_timer: hrtimer,
    inactive_timer: hrtimer,
    rq: *mut rq,
    server_pick_task: Option<unsafe extern "C" fn(*mut sched_dl_entity, *mut rq_flags) -> *mut task_struct>,
    pi_se: *mut sched_dl_entity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmap_ctrl {}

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
    __slate_bits_0: __slate_bits::__SlateBits70U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits70U1,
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
    __slate_bits_2: __slate_bits::__SlateBits70U2,
    mce_kill_me: callback_head,
    mce_count: i32,
    kretprobe_instances: llist_head,
    rethooks: llist_head,
    l1d_flush_kill: callback_head,
    unwind_info: unwind_task_info,
    thread: thread_struct,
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
#[repr(C)]
#[derive(Clone, Copy)]
struct wait_queue_head {
    lock: spinlock,
    head: list_head,
}

fn mutex_destroy(lock: *mut mutex) {}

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

// mutex_init - initialize the mutex
// @mutex: the mutex to be initialized
//
// Initialize the mutex to unlocked state.
//
// It is not allowed to initialize an already locked mutex.
fn __mutex_init(lock: *mut mutex, name: *const u8, key: *mut lock_class_key) {
    unsafe { mutex_init_generic(lock) };
}

fn refcount_set(r: *mut refcount_struct, n: i32) {
    atomic_set(unsafe { core::ptr::addr_of_mut!((*r).refs) }, n);
}

fn refcount_read(r: *const refcount_struct) -> u32 {
    atomic_read(unsafe { core::ptr::addr_of!((*r).refs) }) as u32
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

fn __refcount_add_not_zero(
    i: i32,
    r: *mut refcount_struct,
    oldp: Option<&mut i32>,
) -> bool {
    let mut oldp = oldp;
    let mut old: i32 = refcount_read(r as *const refcount_struct) as i32;
    while !(old == 0) {
        if {
            let __t0 = unsafe { core::ptr::addr_of_mut!((*r).refs) };
            let __t1 = old.wrapping_add(i);
            atomic_try_cmpxchg_relaxed(__t0, &mut old, __t1)
        } {
            break;
        }
    }
    if let Some(oldp) = oldp.as_deref_mut() {
        *oldp = old;
    }
    if unlikely__2!(old < 0 || old.wrapping_add(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_ADD_NOT_ZERO_OVF) };
    }
    old != 0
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

fn __refcount_inc_not_zero(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_add_not_zero(1i32, r, oldp.as_deref_mut())
}

fn refcount_inc_not_zero(r: *mut refcount_struct) -> bool {
    __refcount_inc_not_zero(r, None)
}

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
    if unlikely__2!(old <= 0 || old.wrapping_sub(i) < 0) != 0 {
        unsafe { refcount_warn_saturate(r, REFCOUNT_SUB_UAF) };
    }
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

fn __refcount_dec_and_test(r: *mut refcount_struct, oldp: Option<&mut i32>) -> bool {
    let mut oldp = oldp;
    __refcount_sub_and_test(1i32, r, oldp.as_deref_mut())
}

fn refcount_dec_and_test(r: *mut refcount_struct) -> bool {
    __refcount_dec_and_test(r, None)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kref {
    refcount: refcount_struct,
}

fn kref_init(kref: *mut kref) {
    refcount_set(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }, 1i32);
}

fn kref_put(kref: *mut kref, release: Option<unsafe extern "C" fn(*mut kref)>) -> i32 {
    if refcount_dec_and_test(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }) {
        unsafe { release.unwrap()(kref) };
        return 1;
    }
    0
}

fn kref_get_unless_zero(kref: *mut kref) -> i32 {
    refcount_inc_not_zero(unsafe { core::ptr::addr_of_mut!((*kref).refcount) }) as i32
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
struct user_namespace {}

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

#[repr(C)]
#[derive(Clone, Copy)]
struct old_timespec32 {
    tv_sec: i32,
    tv_nsec: i32,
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
struct fs_context {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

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
struct kernfs_root {}

fn queue_work(wq: *mut workqueue_struct, work: *mut work_struct) -> bool {
    unsafe { queue_work_on(WORK_CPU_UNBOUND as i32, wq, work) }
}

fn schedule_work(work: *mut work_struct) -> bool {
    queue_work(unsafe { system_percpu_wq }, work)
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
struct sock {}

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
struct wake_irq {}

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
struct dev_pm_qos {}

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
struct mmap_action {
    __slate_anon_0: __SlateRecord_mm_types_h_830,
    r#type: u32,
    error_override: i32,
    __slate_bits_0: __slate_bits::__SlateBits407U0,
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
struct xarray {
    xa_lock: spinlock,
    xa_flags: u32,
    xa_head: *mut (),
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

fn xa_init_flags(xa: *mut xarray, flags: u32) {
    let mut __slate_compound_0: spinlock = unsafe { core::mem::zeroed() };
    spinlock_check(unsafe { core::ptr::addr_of_mut!((*xa).xa_lock) });
    unsafe {
        *core::ptr::addr_of_mut!((*xa).xa_lock) = *{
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
        (*xa).xa_flags = flags;
        (*xa).xa_head = core::ptr::null_mut::<()>();
    }
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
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
// idr_for_each_entry() - Iterate over an IDR's elements of a given type.
// @idr: IDR handle.
// @entry: The type * to use as cursor
// @id: Entry ID.
//
// @entry and @id do not need to be initialized before the loop, and
// after normal termination @entry is left with the value NULL.  This
// is convenient for a "not found" value.
#[repr(C)]
#[derive(Clone, Copy)]
struct ida {
    xa: xarray,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio_queue {}

fn ida_alloc_min(ida: *mut ida, min: u32, gfp: u32) -> i32 {
    unsafe { ida_alloc_range(ida, min, !0i32 as u32, gfp) }
}

fn ida_alloc_max(ida: *mut ida, max: u32, gfp: u32) -> i32 {
    unsafe { ida_alloc_range(ida, 0u32, max, gfp) }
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
union __SlateRecord_uio_h_78 {
    nr_segs: u64,
    folioq_slot: u8,
    xarray_start: i64,
}

fn ida_init(ida: *mut ida) {
    xa_init_flags(unsafe { core::ptr::addr_of_mut!((*ida).xa) }, IDA_INIT_FLAGS!());
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_master {
    refcount: kref,
    dev: *mut drm_device,
    unique: *mut u8,
    unique_len: i32,
    magic_map: idr,
    driver_priv: *mut (),
    lessor: *mut drm_master,
    lessee_id: i32,
    lessee_list: list_head,
    lessees: list_head,
    leases: idr,
    lessee_idr: idr,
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
    __slate_bits_0: __slate_bits::__SlateBits462U0,
    vm_ops: *const vm_operations_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmem_cache {}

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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct net {}

#[repr(C)]
#[derive(Clone, Copy)]
struct attribute {
    name: *const u8,
    mode: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct key_type {}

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
    __slate_bits_0: __slate_bits::__SlateBits464U0,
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

fn kobject_name(kobj: *const kobject) -> *const u8 {
    unsafe { (*kobj).name }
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
struct __SlateRecord_pid_h_62 {
    ino: u64,
    pidfs_hash: rhash_head,
    stashed: *mut dentry,
    attr: *mut pidfs_attr,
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
struct tty_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
struct taskstats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct tty_audit_buf {}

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
    __slate_bits_0: __slate_bits::__SlateBits489U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits489U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits489U2,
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
    __slate_bits_3: __slate_bits::__SlateBits489U3,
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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
    if unlikely__2!(sz >= 0 && (sz as u64) < bytes) != 0 {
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
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
        unsafe {
            core::arch::asm!(
                "242: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 242b - ., 3; .popsection\n# {0}",
                const 242i32,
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
                "243: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 243b - ., 4; .popsection\n# {0}",
                const 243i32,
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
struct backing_dev_info {}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kvec {
    iov_base: *mut (),
    iov_len: u64,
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
struct list_lru {
    node: *mut list_lru_node,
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
struct io_comp_batch {}

#[repr(C)]
#[derive(Clone, Copy)]
struct fiemap_extent_info {}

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
union key_payload {
    rcu_data0: *mut (),
    data: [*mut (); 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
struct io_uring_cmd {}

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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
union __SlateRecord_dynamic_debug_h_55 {
    dd_key_true: static_key_true,
    dd_key_false: static_key_false,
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
struct module_param_attrs {}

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
    __slate_bits_0: __slate_bits::__SlateBits287U0,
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
    if !(__native_word__2!()
        || ((const { core::mem::size_of::<u64>() }) as u64)
            == ((const { core::mem::size_of::<i64>() }) as u64)) {
        unsafe { __compiletime_assert_388() };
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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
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
struct __SlateRecord_hdmi_h_214 {
    x: u16,
    y: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_hdmi_h_217 {
    x: u16,
    y: u16,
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
union __SlateRecord_hdmi_h_406 {
    hdmi_type1: hdr_static_metadata,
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
struct __SlateRecord_hdmi_h_419 {
    r#type: u32,
    version: u8,
    length: u8,
    oui: u32,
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
struct mnt_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct uts_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ipc_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct cgroup_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct time_namespace {}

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
struct proc_ns_operations {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct __SlateRecord_ns_common_types_h_112 {
    __ns_ref: refcount_struct,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct fs_pin {}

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
        unsafe { __compiletime_assert_409() };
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
    __slate_bits_0: __slate_bits::__SlateBits628U0,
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
            unsafe { __compiletime_assert_415() };
            unsafe { core::hint::unreachable_unchecked() };
        }
    } else {
        unsafe {
            core::arch::asm!(
                "416: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 416b - ., 3; .popsection\n# {0}",
                const 416i32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_helper_funcs {}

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
struct drm_privacy_screen {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_edid {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_codec_daifmt {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_codec_params {}

#[repr(C)]
#[derive(Clone, Copy)]
struct i2c_adapter {}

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
struct __SlateRecord_drm_connector_h_1088 {
    avi: drm_connector_hdmi_infoframe,
    hdr_drm: drm_connector_hdmi_infoframe,
    spd: drm_connector_hdmi_infoframe,
    hdmi: drm_connector_hdmi_infoframe,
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
struct drm_atomic_commit {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_commit {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_writeback_job {}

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
struct _ddebug {
    modname: *const u8,
    function: *const u8,
    filename: *const u8,
    format: *const u8,
    __slate_bits_0: __slate_bits::__SlateBits688U0,
    key: __SlateRecord_dynamic_debug_h_55,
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
struct __SlateRecord_drm_connector_h_2062 {
    lock: mutex,
    audio: drm_connector_hdmi_infoframe,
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
struct drm_format_info {}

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
struct drm_framebuffer {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dev_archdata {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_config_helper_funcs {}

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
struct device_attribute {
    attr: attribute,
    __slate_anon_1: __SlateRecord_device_h_108,
    __slate_anon_2: __SlateRecord_device_h_114,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vma_offset_manager {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vram_mm {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_fb_helper {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_device_h_113 {
    resources: list_head,
    final_kfree: *mut (),
    lock: spinlock,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_fb_helper_surface_size {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_gem_object {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_buf {}

#[repr(C)]
#[derive(Clone, Copy)]
struct dma_buf_attachment {}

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
struct dma_fence {}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_colorop {}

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
    __slate_bits_0: __slate_bits::__SlateBits486U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane_helper_funcs {}

fn dev_name(dev: *const device) -> *const u8 {
    // Use the init name until the kobject becomes available
    if !::slate_support::opaque_is_null(unsafe { (*dev).init_name }) {
        return unsafe { (*dev).init_name };
    }
    kobject_name(unsafe { core::ptr::addr_of!((*dev).kobj) })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_any_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_avi_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    itc: bool,
    pixel_repeat: u8,
    colorspace: u32,
    scan_mode: u32,
    colorimetry: u32,
    picture_aspect: u32,
    active_aspect: u32,
    extended_colorimetry: u32,
    quantization_range: u32,
    nups: u32,
    video_code: u8,
    ycc_quantization_range: u32,
    content_type: u32,
    top_bar: u16,
    bottom_bar: u16,
    left_bar: u16,
    right_bar: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_self_refresh_data {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_drm_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    eotf: u32,
    metadata_type: u32,
    display_primaries: [__SlateRecord_hdmi_h_214; 3],
    white_point: __SlateRecord_hdmi_h_217,
    max_display_mastering_luminance: u16,
    min_display_mastering_luminance: u16,
    max_cll: u16,
    max_fall: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_helper_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_spd_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    vendor: [u8; 8],
    product: [u8; 16],
    sdi: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_audio_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    channels: u8,
    coding_type: u32,
    sample_size: u32,
    sample_frequency: u32,
    coding_type_ext: u32,
    channel_allocation: u8,
    level_shift_value: u8,
    downmix_inhibit: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdmi_vendor_infoframe {
    r#type: u32,
    version: u8,
    length: u8,
    oui: u32,
    vic: u8,
    s3d_struct: i32,
    s3d_ext_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_encoder_helper_funcs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdr_static_metadata {
    eotf: u8,
    metadata_type: u8,
    max_cll: u16,
    max_fall: u16,
    min_cll: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct hdr_sink_metadata {
    metadata_type: u32,
    __slate_anon_1: __SlateRecord_hdmi_h_406,
}

#[repr(C)]
#[derive(Clone, Copy)]
union hdmi_vendor_any_infoframe {
    any: __SlateRecord_hdmi_h_419,
    hdmi: hdmi_vendor_infoframe,
}

#[repr(C)]
#[derive(Clone, Copy)]
union hdmi_infoframe {
    any: hdmi_any_infoframe,
    avi: hdmi_avi_infoframe,
    spd: hdmi_spd_infoframe,
    vendor: hdmi_vendor_any_infoframe,
    audio: hdmi_audio_infoframe,
    drm: hdmi_drm_infoframe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_object {
    id: u32,
    r#type: u32,
    properties: *mut drm_object_properties,
    refcount: kref,
    free_cb: Option<unsafe extern "C" fn(*mut kref)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_object_properties {
    count: i32,
    properties: [*mut drm_property; 64],
    values: [u64; 64],
}

// Avoid boilerplate.  I'm tired of typing.
#[repr(C)]
#[derive(Clone, Copy)]
struct backlight_device {}

#[repr(C)]
#[derive(Clone, Copy)]
struct display_timing {}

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
struct __SlateRecord_drm_print_h_181 {
    series: u32,
    counter: u32,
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
struct mfd_cell {}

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
union __SlateRecord_drm_vblank_h_59 {
    base: drm_event,
    vbl: drm_event_vblank,
    seq: drm_event_crtc_sequence,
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
struct __SlateRecord_drm_connector_c_121 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_129 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_141 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_614 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_614_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_614_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_614_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_615 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_615_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_615_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_615_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1182 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1266 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1273 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1286 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1301 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1319 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1328 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1341 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1385 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1452 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1476 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1860 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1883 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1890 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1929 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1935 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_1958 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2213 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2223 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2346 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2468 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2481 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2525 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2722 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_2931 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_3044 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_3201 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_drm_connector_c_3303 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const ___GFP_LAST_BIT: u32 = 24;

const REFCOUNT_ADD_NOT_ZERO_OVF: u32 = 0;

const REFCOUNT_SUB_UAF: u32 = 3;

const WORK_CPU_UNBOUND: u32 = 64;

const XA_LOCK_IRQ: u32 = 1;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const DRM_MODE_SUBCONNECTOR_Automatic: u32 = 0;

const DRM_MODE_SUBCONNECTOR_Unknown: u32 = 0;

const DRM_MODE_SUBCONNECTOR_VGA: u32 = 1;

const DRM_MODE_SUBCONNECTOR_DVID: u32 = 3;

const DRM_MODE_SUBCONNECTOR_DVIA: u32 = 4;

const DRM_MODE_SUBCONNECTOR_Composite: u32 = 5;

const DRM_MODE_SUBCONNECTOR_SVIDEO: u32 = 6;

const DRM_MODE_SUBCONNECTOR_Component: u32 = 8;

const DRM_MODE_SUBCONNECTOR_SCART: u32 = 9;

const DRM_MODE_SUBCONNECTOR_DisplayPort: u32 = 10;

const DRM_MODE_SUBCONNECTOR_HDMIA: u32 = 11;

const DRM_MODE_SUBCONNECTOR_Native: u32 = 15;

const DRM_MODE_SUBCONNECTOR_Wireless: u32 = 18;

const DRM_FORCE_UNSPECIFIED: u32 = 0;

const DRM_FORCE_OFF: u32 = 1;

const DRM_FORCE_ON: u32 = 2;

const DRM_FORCE_ON_DIGITAL: u32 = 3;

const connector_status_connected: u32 = 1;

const connector_status_disconnected: u32 = 2;

const connector_status_unknown: u32 = 3;

const DRM_CONNECTOR_INITIALIZING: u32 = 0;

const DRM_CONNECTOR_REGISTERED: u32 = 1;

const DRM_CONNECTOR_UNREGISTERED: u32 = 2;

const SubPixelUnknown: u32 = 0;

const SubPixelHorizontalRGB: u32 = 1;

const SubPixelHorizontalBGR: u32 = 2;

const SubPixelVerticalRGB: u32 = 3;

const SubPixelVerticalBGR: u32 = 4;

const SubPixelNone: u32 = 5;

const DRM_MODE_TV_MODE_NTSC: u32 = 0;

const DRM_MODE_TV_MODE_NTSC_443: u32 = 1;

const DRM_MODE_TV_MODE_NTSC_J: u32 = 2;

const DRM_MODE_TV_MODE_PAL: u32 = 3;

const DRM_MODE_TV_MODE_PAL_M: u32 = 4;

const DRM_MODE_TV_MODE_PAL_N: u32 = 5;

const DRM_MODE_TV_MODE_SECAM: u32 = 6;

const DRM_MODE_TV_MODE_MONOCHROME: u32 = 7;

const DRM_MODE_TV_MODE_MAX: u32 = 8;

const DRM_MODE_PANEL_ORIENTATION_UNKNOWN: i32 = -1;

const DRM_MODE_PANEL_ORIENTATION_NORMAL: i32 = 0;

const DRM_MODE_PANEL_ORIENTATION_BOTTOM_UP: i32 = 1;

const DRM_MODE_PANEL_ORIENTATION_LEFT_UP: i32 = 2;

const DRM_MODE_PANEL_ORIENTATION_RIGHT_UP: i32 = 3;

const DRM_HDMI_BROADCAST_RGB_AUTO: u32 = 0;

const DRM_HDMI_BROADCAST_RGB_FULL: u32 = 1;

const DRM_HDMI_BROADCAST_RGB_LIMITED: u32 = 2;

const PRIVACY_SCREEN_DISABLED: u32 = 0;

const PRIVACY_SCREEN_ENABLED: u32 = 1;

const PRIVACY_SCREEN_DISABLED_LOCKED: u32 = 2;

const PRIVACY_SCREEN_ENABLED_LOCKED: u32 = 3;

const DRM_MODE_COLORIMETRY_DEFAULT: u32 = 0;

const DRM_MODE_COLORIMETRY_SMPTE_170M_YCC: u32 = 1;

const DRM_MODE_COLORIMETRY_BT709_YCC: u32 = 2;

const DRM_MODE_COLORIMETRY_XVYCC_601: u32 = 3;

const DRM_MODE_COLORIMETRY_XVYCC_709: u32 = 4;

const DRM_MODE_COLORIMETRY_SYCC_601: u32 = 5;

const DRM_MODE_COLORIMETRY_OPYCC_601: u32 = 6;

const DRM_MODE_COLORIMETRY_OPRGB: u32 = 7;

const DRM_MODE_COLORIMETRY_BT2020_CYCC: u32 = 8;

const DRM_MODE_COLORIMETRY_BT2020_RGB: u32 = 9;

const DRM_MODE_COLORIMETRY_BT2020_YCC: u32 = 10;

const DRM_MODE_COLORIMETRY_DCI_P3_RGB_D65: u32 = 11;

const DRM_MODE_COLORIMETRY_DCI_P3_RGB_THEATER: u32 = 12;

const DRM_MODE_COLORIMETRY_RGB_WIDE_FIXED: u32 = 13;

const DRM_MODE_COLORIMETRY_RGB_WIDE_FLOAT: u32 = 14;

const DRM_MODE_COLORIMETRY_BT601_YCC: u32 = 15;

const DRM_MODE_COLORIMETRY_COUNT: u32 = 16;

const DRM_OUTPUT_COLOR_FORMAT_RGB444: u32 = 0;

const DRM_OUTPUT_COLOR_FORMAT_YCBCR444: u32 = 1;

const DRM_OUTPUT_COLOR_FORMAT_YCBCR422: u32 = 2;

const DRM_OUTPUT_COLOR_FORMAT_YCBCR420: u32 = 3;

const DRM_OUTPUT_COLOR_FORMAT_COUNT: u32 = 4;

const DRM_CONNECTOR_COLOR_FORMAT_AUTO: u32 = 0;

const DRM_CONNECTOR_COLOR_FORMAT_RGB444: u32 = 1;

const DRM_CONNECTOR_COLOR_FORMAT_YCBCR444: u32 = 2;

const DRM_CONNECTOR_COLOR_FORMAT_YCBCR422: u32 = 3;

const DRM_CONNECTOR_COLOR_FORMAT_YCBCR420: u32 = 4;

const DRIVER_MODESET: u32 = 2;

const DRIVER_ATOMIC: u32 = 16;

const DRM_UT_KMS: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits284U0 {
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
    pub struct __SlateBits70U0 {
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
    pub struct __SlateBits70U1 {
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
    pub struct __SlateBits287U0 {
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
    pub struct __SlateBits70U2 {
        #[bits(1)]
        pub mce_ripv: u64,
        #[bits(1)]
        pub mce_whole_page: u64,
        #[bits(62)]
        pub __mce_reserved: u64,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits150U0 {
        pub bytes: [u8; 4],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits152U0 {
        #[bits(1)]
        pub iopl_warn: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits628U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits462U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits464U0 {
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
    pub struct __SlateBits151U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits407U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits489U0 {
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
    pub struct __SlateBits486U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits489U1 {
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
    pub struct __SlateBits489U2 {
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
    pub struct __SlateBits489U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits887U0 {
        #[bits(1)]
        pub color_mgmt_changed: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits899U0 {
        #[bits(1)]
        pub planes_changed: bool,
        #[bits(1)]
        pub mode_changed: bool,
        #[bits(1)]
        pub active_changed: bool,
        #[bits(1)]
        pub connectors_changed: bool,
        #[bits(1)]
        pub zpos_changed: bool,
        #[bits(1)]
        pub color_mgmt_changed: bool,
        #[bits(2, access = na)]
        pub __slate_pad_6: u8,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits688U0 {
        #[bits(18)]
        pub lineno: u32,
        #[bits(6)]
        pub class_id: u32,
        #[bits(8)]
        pub flags: u32,
    }
}

impl __slate_bits::__SlateBits150U0 {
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

impl __slate_bits::__SlateBits151U0 {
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

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_event {
    r#type: u32,
    length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_event_vblank {
    base: drm_event,
    user_data: u64,
    tv_sec: u32,
    tv_usec: u32,
    sequence: u32,
    crtc_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_event_crtc_sequence {
    base: drm_event,
    user_data: u64,
    time_ns: i64,
    sequence: u64,
}

// Picture aspect ratio options
// DPMS flags
//
// bit compatible with the xorg definitions.
// Scaling mode options
// Unmodified timing (display or
// software can still scale)
// Full screen, ignore aspect
// Centered, no scaling
// Full screen, preserve aspect
// Link Status options
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_modeinfo {
    clock: u32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    vrefresh: u32,
    flags: u32,
    r#type: u32,
    name: [u8; 32],
}

impl drm_mode_modeinfo {
    const ZERO: Self = Self {
        clock: 0u32,
        hdisplay: 0u16,
        hsync_start: 0u16,
        hsync_end: 0u16,
        htotal: 0u16,
        hskew: 0u16,
        vdisplay: 0u16,
        vsync_start: 0u16,
        vsync_end: 0u16,
        vtotal: 0u16,
        vscan: 0u16,
        vrefresh: 0u32,
        flags: 0u32,
        r#type: 0u32,
        name: [0u8; 32],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_get_connector {
    encoders_ptr: u64,
    modes_ptr: u64,
    props_ptr: u64,
    prop_values_ptr: u64,
    count_modes: u32,
    count_props: u32,
    count_encoders: u32,
    encoder_id: u32,
    connector_id: u32,
    connector_type: u32,
    connector_type_id: u32,
    connection: u32,
    mm_width: u32,
    mm_height: u32,
    subpixel: u32,
    pad: u32,
}

// extended-types: rather than continue to consume a bit per type,
// grab a chunk of the bits to use as integer type id.
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_connector_set_property {
    value: u64,
    prop_id: u32,
    connector_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_obj_set_property {
    value: u64,
    prop_id: u32,
    obj_id: u32,
    obj_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_fb_cmd2 {
    fb_id: u32,
    width: u32,
    height: u32,
    pixel_format: u32,
    flags: u32,
    handles: [u32; 4],
    pitches: [u32; 4],
    offsets: [u32; 4],
    modifier: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_create_dumb {
    height: u32,
    width: u32,
    bpp: u32,
    flags: u32,
    handle: u32,
    pitch: u32,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_property {
    head: list_head,
    base: drm_mode_object,
    flags: u32,
    name: [u8; 32],
    num_values: u32,
    values: *mut u64,
    dev: *mut drm_device,
    enum_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_property_blob {
    base: drm_mode_object,
    dev: *mut drm_device,
    head_global: list_head,
    head_file: list_head,
    length: u64,
    data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_prop_enum_list {
    r#type: i32,
    name: *const u8,
}

impl drm_prop_enum_list {
    const ZERO: Self = Self {
        r#type: 0i32,
        name: core::ptr::null(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_scrambling {
    supported: bool,
    low_rates: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_scdc {
    supported: bool,
    read_request: bool,
    scrambling: drm_scrambling,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_hdmi_dsc_cap {
    v_1p2: bool,
    native_420: bool,
    all_bpp: bool,
    bpc_supported: u8,
    max_slices: u8,
    clk_per_slice: i32,
    max_lanes: u8,
    max_frl_rate_per_lane: u8,
    total_chunk_kbytes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_hdmi_info {
    scdc: drm_scdc,
    y420_vdb_modes: [u64; 4],
    y420_cmdb_modes: [u64; 4],
    y420_dc_modes: u8,
    max_frl_rate_per_lane: u8,
    max_lanes: u8,
    dsc_cap: drm_hdmi_dsc_cap,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_monitor_range_info {
    min_vfreq: u16,
    max_vfreq: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_luminance_range_info {
    min_luminance: u32,
    max_luminance: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_amd_vsdb_info {
    version: u8,
    replay_mode: bool,
    panel_type: u8,
    luminance_range1: drm_luminance_range_info,
    luminance_range2: drm_luminance_range_info,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_display_info {
    width_mm: u32,
    height_mm: u32,
    bpc: u32,
    subpixel_order: u32,
    panel_orientation: i32,
    color_formats: u32,
    bus_formats: *const u32,
    num_bus_formats: u32,
    bus_flags: u32,
    max_tmds_clock: i32,
    dvi_dual: bool,
    is_hdmi: bool,
    has_audio: bool,
    has_hdmi_infoframe: bool,
    rgb_quant_range_selectable: bool,
    edid_hdmi_rgb444_dc_modes: u8,
    edid_hdmi_ycbcr444_dc_modes: u8,
    cea_rev: u8,
    hdmi: drm_hdmi_info,
    hdr_sink_metadata: hdr_sink_metadata,
    non_desktop: bool,
    monitor_range: drm_monitor_range_info,
    luminance_range: drm_luminance_range_info,
    mso_stream_count: u8,
    mso_pixel_overlap: u8,
    max_dsc_bpp: u32,
    vics: *mut u8,
    vics_len: i32,
    quirks: u32,
    source_physical_address: u16,
    amd_vsdb: drm_amd_vsdb_info,
    panel_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_tv_margins {
    bottom: u32,
    left: u32,
    right: u32,
    top: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_tv_connector_state {
    select_subconnector: u32,
    subconnector: u32,
    margins: drm_connector_tv_margins,
    legacy_mode: u32,
    mode: u32,
    brightness: u32,
    contrast: u32,
    flicker_reduction: u32,
    overscan: u32,
    saturation: u32,
    hue: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_infoframe {
    data: hdmi_infoframe,
    set: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_state {
    broadcast_rgb: u32,
    infoframes: __SlateRecord_drm_connector_h_1088,
    is_limited_range: bool,
    output_bpc: u32,
    output_format: u32,
    tmds_char_rate: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_state {
    connector: *mut drm_connector,
    crtc: *mut drm_crtc,
    best_encoder: *mut drm_encoder,
    link_status: u32,
    state: *mut drm_atomic_commit,
    commit: *mut drm_crtc_commit,
    tv: drm_tv_connector_state,
    self_refresh_aware: bool,
    picture_aspect_ratio: u32,
    content_type: u32,
    hdcp_content_type: u32,
    scaling_mode: u32,
    content_protection: u32,
    colorspace: u32,
    color_format: u32,
    writeback_job: *mut drm_writeback_job,
    max_requested_bpc: u8,
    max_bpc: u8,
    privacy_screen_sw_state: u32,
    hdr_output_metadata: *mut drm_property_blob,
    hdmi: drm_connector_hdmi_state,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_audio_funcs {
    startup: Option<unsafe extern "C" fn(*mut drm_connector) -> i32>,
    prepare: Option<unsafe extern "C" fn(*mut drm_connector, *mut hdmi_codec_daifmt, *mut hdmi_codec_params) -> i32>,
    shutdown: Option<unsafe extern "C" fn(*mut drm_connector)>,
    mute_stream: Option<unsafe extern "C" fn(*mut drm_connector, bool, i32) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_cec_funcs {
    phys_addr_invalidate: Option<unsafe extern "C" fn(*mut drm_connector)>,
    phys_addr_set: Option<unsafe extern "C" fn(*mut drm_connector, u16)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_infoframe_funcs {
    clear_infoframe: Option<unsafe extern "C" fn(*mut drm_connector) -> i32>,
    write_infoframe: Option<unsafe extern "C" fn(*mut drm_connector, *const u8, u64) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_funcs {
    tmds_char_rate_valid: Option<unsafe extern "C" fn(*const drm_connector, *const drm_display_mode, u64) -> i32>,
    read_edid: Option<unsafe extern "C" fn(*mut drm_connector) -> *const drm_edid>,
    avi: drm_connector_infoframe_funcs,
    hdmi: drm_connector_infoframe_funcs,
    audio: drm_connector_infoframe_funcs,
    hdr_drm: drm_connector_infoframe_funcs,
    spd: drm_connector_infoframe_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_funcs {
    dpms: Option<unsafe extern "C" fn(*mut drm_connector, i32) -> i32>,
    reset: Option<unsafe extern "C" fn(*mut drm_connector)>,
    detect: Option<unsafe extern "C" fn(*mut drm_connector, bool) -> u32>,
    force: Option<unsafe extern "C" fn(*mut drm_connector)>,
    fill_modes: Option<unsafe extern "C" fn(*mut drm_connector, u32, u32) -> i32>,
    set_property: Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_property, u64) -> i32>,
    late_register: Option<unsafe extern "C" fn(*mut drm_connector) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_connector)>,
    destroy: Option<unsafe extern "C" fn(*mut drm_connector)>,
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_connector) -> *mut drm_connector_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_connector) -> *mut drm_connector_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_connector_state)>,
    atomic_set_property: Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_connector_state, *mut drm_property, u64) -> i32>,
    atomic_get_property: Option<unsafe extern "C" fn(*mut drm_connector, *const drm_connector_state, *mut drm_property, *mut u64) -> i32>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_connector_state)>,
    oob_hotplug_event: Option<unsafe extern "C" fn(*mut drm_connector, u32)>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_connector, *mut dentry)>,
    color_format: Option<unsafe extern "C" fn(*const drm_connector_state) -> u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_cmdline_mode {
    name: [u8; 32],
    specified: bool,
    refresh_specified: bool,
    bpp_specified: bool,
    pixel_clock: u32,
    xres: i32,
    yres: i32,
    bpp: i32,
    refresh: i32,
    rb: bool,
    interlace: bool,
    cvt: bool,
    margins: bool,
    force: u32,
    rotation_reflection: u32,
    panel_orientation: i32,
    tv_margins: drm_connector_tv_margins,
    tv_mode: u32,
    tv_mode_specified: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi_audio {
    funcs: *const drm_connector_hdmi_audio_funcs,
    codec_pdev: *mut platform_device,
    lock: mutex,
    plugged_cb: Option<unsafe extern "C" fn(*mut device, bool)>,
    plugged_cb_dev: *mut device,
    last_state: bool,
    dai_port: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_hdmi {
    vendor: [u8; 8],
    product: [u8; 16],
    supported_formats: u64,
    funcs: *const drm_connector_hdmi_funcs,
    infoframes: __SlateRecord_drm_connector_h_2062,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_cec {
    mutex: mutex,
    funcs: *const drm_connector_cec_funcs,
    data: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector {
    dev: *mut drm_device,
    kdev: *mut device,
    attr: *mut device_attribute,
    fwnode: *mut fwnode_handle,
    head: list_head,
    global_connector_list_entry: list_head,
    base: drm_mode_object,
    name: *mut u8,
    mutex: mutex,
    index: u32,
    connector_type: i32,
    connector_type_id: i32,
    interlace_allowed: bool,
    doublescan_allowed: bool,
    stereo_allowed: bool,
    ycbcr_420_allowed: bool,
    registration_state: u32,
    modes: list_head,
    status: u32,
    probed_modes: list_head,
    display_info: drm_display_info,
    funcs: *const drm_connector_funcs,
    edid_blob_ptr: *mut drm_property_blob,
    properties: drm_object_properties,
    scaling_mode_property: *mut drm_property,
    vrr_capable_property: *mut drm_property,
    colorspace_property: *mut drm_property,
    color_format_property: *mut drm_property,
    path_blob_ptr: *mut drm_property_blob,
    max_bpc: u32,
    max_bpc_property: *mut drm_property,
    privacy_screen: *mut drm_privacy_screen,
    privacy_screen_notifier: notifier_block,
    privacy_screen_sw_state_property: *mut drm_property,
    privacy_screen_hw_state_property: *mut drm_property,
    broadcast_rgb_property: *mut drm_property,
    polled: u8,
    dpms: i32,
    helper_private: *const drm_connector_helper_funcs,
    cmdline_mode: drm_cmdline_mode,
    force: u32,
    edid_override: *const drm_edid,
    edid_override_mutex: mutex,
    epoch_counter: u64,
    possible_encoders: u32,
    encoder: *mut drm_encoder,
    eld: [u8; 128],
    eld_mutex: mutex,
    latency_present: [bool; 2],
    video_latency: [i32; 2],
    audio_latency: [i32; 2],
    ddc: *mut i2c_adapter,
    null_edid_counter: i32,
    bad_edid_counter: u32,
    edid_corrupt: bool,
    real_edid_checksum: u8,
    debugfs_entry: *mut dentry,
    state: *mut drm_connector_state,
    tile_blob_ptr: *mut drm_property_blob,
    has_tile: bool,
    tile_group: *mut drm_tile_group,
    tile_is_single_monitor: bool,
    num_h_tile: u8,
    num_v_tile: u8,
    tile_h_loc: u8,
    tile_v_loc: u8,
    tile_h_size: u16,
    tile_v_size: u16,
    free_node: llist_node,
    hdmi: drm_connector_hdmi,
    hdmi_audio: drm_connector_hdmi_audio,
    cec: drm_connector_cec,
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drmm_connector_hdmi_init")]
extern "C" fn drmm_connector_hdmi_init(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    vendor: *const u8,
    product: *const u8,
    funcs: *const drm_connector_funcs,
    hdmi_funcs: *const drm_connector_hdmi_funcs,
    connector_type: i32,
    ddc: *mut i2c_adapter,
    supported_formats: u64,
    max_bpc: u32,
) -> i32 {
    let mut ret: i32 = 0;
    if ::slate_support::opaque_is_null(vendor)
        || ::slate_support::opaque_is_null(product) {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { strlen(vendor) }) > (DRM_CONNECTOR_HDMI_VENDOR_LEN as u64)
        || (unsafe { strlen(product) }) > (DRM_CONNECTOR_HDMI_PRODUCT_LEN as u64) {
        return EINVAL.wrapping_neg();
    }
    if !(connector_type == DRM_MODE_CONNECTOR_HDMIA
        || connector_type == DRM_MODE_CONNECTOR_HDMIB) {
        return EINVAL.wrapping_neg();
    }
    if supported_formats == 0
        || supported_formats & BIT!(DRM_OUTPUT_COLOR_FORMAT_RGB444 as i32) == 0 {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*connector).ycbcr_420_allowed as i32 })
        != ((supported_formats & BIT!(DRM_OUTPUT_COLOR_FORMAT_YCBCR420 as i32) != 0)
            as i32) {
        return EINVAL.wrapping_neg();
    }
    if !(max_bpc == 8 || max_bpc == 10 || max_bpc == 12) {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { (*hdmi_funcs).avi.clear_infoframe }) == None
        || (unsafe { (*hdmi_funcs).avi.write_infoframe }) == None
        || (unsafe { (*hdmi_funcs).hdmi.clear_infoframe }) == None
        || (unsafe { (*hdmi_funcs).hdmi.write_infoframe }) == None {
        return EINVAL.wrapping_neg();
    }
    ret = drmm_connector_init(dev, connector, funcs, connector_type, ddc);
    if ret != 0 {
        return ret;
    }
    unsafe {
        (*connector).hdmi.supported_formats = supported_formats;
    }
    let _dest_len: u64 = (__must_be_byte_array!().wrapping_add(__must_be_noncstr!())
            as u64)
        .wrapping_add(ARRAY_SIZE__78!());
    let _src_len: u64 = (__must_be_cstr__2!() as u64)
        .wrapping_add(
            unsafe {
                __slate_intrinsic_e3a60dcca69d9a8e(
                    vendor,
                    const { false },
                    const { false },
                    const { false },
                )
            },
        );
    if !unsafe { __slate_intrinsic_f217c4720f04f6db(_dest_len) }
        || _dest_len == (-1i32 as u64) {
        unsafe { __compiletime_assert_548() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v0: u64;
    let __UNIQUE_ID_x__549: u64 = _src_len;
    let __UNIQUE_ID_y__550: u64 = _dest_len;
    if __types_ok__2!(__UNIQUE_ID_x__549, __UNIQUE_ID_y__550) == 0 {
        unsafe { __compiletime_assert_551() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v0 = if __UNIQUE_ID_x__549 < __UNIQUE_ID_y__550 {
        __UNIQUE_ID_x__549
    } else {
        __UNIQUE_ID_y__550
    };
    unsafe {
        memcpy_and_pad(
            (*connector).hdmi.vendor.as_mut_ptr() as *mut (),
            _dest_len,
            vendor as *const (),
            strnlen(vendor, __v0),
            0i32,
        )
    };
    let _dest_len: u64 = (__must_be_byte_array__2!()
            .wrapping_add(__must_be_noncstr__2!()) as u64)
        .wrapping_add(ARRAY_SIZE__46!());
    let _src_len: u64 = (__must_be_cstr__9!() as u64)
        .wrapping_add(
            unsafe {
                __slate_intrinsic_e3a60dcca69d9a8e(
                    product,
                    const { false },
                    const { false },
                    const { false },
                )
            },
        );
    if !unsafe { __slate_intrinsic_f217c4720f04f6db(_dest_len) }
        || _dest_len == (-1i32 as u64) {
        unsafe { __compiletime_assert_552() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    let mut __v1: u64;
    let __UNIQUE_ID_x__553: u64 = _src_len;
    let __UNIQUE_ID_y__554: u64 = _dest_len;
    if __types_ok__2!(__UNIQUE_ID_x__553, __UNIQUE_ID_y__554) == 0 {
        unsafe { __compiletime_assert_555() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = if __UNIQUE_ID_x__553 < __UNIQUE_ID_y__554 {
        __UNIQUE_ID_x__553
    } else {
        __UNIQUE_ID_y__554
    };
    unsafe {
        memcpy_and_pad(
            (*connector).hdmi.product.as_mut_ptr() as *mut (),
            _dest_len,
            product as *const (),
            strnlen(product, __v1),
            0i32,
        )
    };
    // drm_connector_attach_max_bpc_property() requires the
    // connector to have a state.
    if (unsafe { (*(*connector).funcs).atomic_create_state }) != None {
        let mut state: *mut drm_connector_state = core::ptr::null_mut();
        state = unsafe { (*(*connector).funcs).atomic_create_state.unwrap()(connector) };
        if IS_ERR(state as *const ()) {
            return PTR_ERR(state as *const ()) as i32;
        }
        unsafe {
            (*connector).state = state;
        }
    } else {
        if (unsafe { (*(*connector).funcs).reset }) != None {
            unsafe { (*(*connector).funcs).reset.unwrap()(connector) };
        }
    }
    drm_connector_attach_max_bpc_property(connector, 8i32, max_bpc as i32);
    unsafe {
        (*connector).max_bpc = max_bpc;
    }
    if max_bpc > 8 {
        drm_connector_attach_hdr_output_metadata_property(connector);
    }
    ret = drm_connector_attach_color_format_property(connector, supported_formats);
    if ret != 0 {
        return ret;
    }
    unsafe {
        (*connector).hdmi.funcs = hdmi_funcs;
    }
    0
}

fn drm_connector_lookup(
    dev: *mut drm_device,
    file_priv: *mut drm_file,
    id: u32,
) -> *mut drm_connector {
    let mut mo: *mut drm_mode_object = core::ptr::null_mut();
    mo = unsafe { drm_mode_object_find(dev, file_priv, id, DRM_MODE_OBJECT_CONNECTOR) };
    let __v0: *mut drm_connector = if !::slate_support::opaque_is_null(mo) {
        obj_to_connector!(mo)
    } else {
        core::ptr::null_mut::<drm_connector>()
    };
    __v0
}

fn drm_connector_get(connector: *mut drm_connector) {
    unsafe { drm_mode_object_get(core::ptr::addr_of_mut!((*connector).base)) };
}

fn drm_connector_put(connector: *mut drm_connector) {
    unsafe { drm_mode_object_put(core::ptr::addr_of_mut!((*connector).base)) };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_tile_group {
    refcount: kref,
    dev: *mut drm_device,
    id: i32,
    group_data: [u8; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_connector_list_iter {
    dev: *mut drm_device,
    conn: *mut drm_connector,
}

impl drm_connector_list_iter {
    const ZERO: Self = Self {
        dev: core::ptr::null_mut(),
        conn: core::ptr::null_mut(),
    };
}

// drm_for_each_connector_iter - connector_list iterator macro
// @connector: &struct drm_connector pointer used as cursor
// @iter: &struct drm_connector_list_iter
//
// Note that @connector is only valid within the list body, if you want to use
// @connector after calling drm_connector_list_iter_end() then you need to grab
// your own reference first using drm_connector_get().
// drm_connector_for_each_possible_encoder - iterate connector's possible encoders
// @connector: &struct drm_connector pointer
// @encoder: &struct drm_encoder pointer used as cursor
#[repr(C)]
#[derive(Clone, Copy)]
struct ww_mutex {
    base: mutex,
    ctx: *mut ww_acquire_ctx,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ww_acquire_ctx {
    task: *mut task_struct,
    stamp: u64,
    acquired: u32,
    wounded: u16,
    is_wait_die: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_modeset_acquire_ctx {
    ww_ctx: ww_acquire_ctx,
    contended: *mut drm_modeset_lock,
    stack_depot: u32,
    locked: list_head,
    trylock_only: bool,
    interruptible: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_modeset_lock {
    mutex: ww_mutex,
    head: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_config_funcs {
    fb_create: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file, *const drm_format_info, *const drm_mode_fb_cmd2) -> *mut drm_framebuffer>,
    get_format_info: Option<unsafe extern "C" fn(u32, u64) -> *const drm_format_info>,
    mode_valid: Option<unsafe extern "C" fn(*mut drm_device, *const drm_display_mode) -> i32>,
    atomic_check: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_atomic_commit) -> i32>,
    atomic_commit: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_atomic_commit, bool) -> i32>,
    atomic_state_alloc: Option<unsafe extern "C" fn(*mut drm_device) -> *mut drm_atomic_commit>,
    atomic_state_clear: Option<unsafe extern "C" fn(*mut drm_atomic_commit)>,
    atomic_state_free: Option<unsafe extern "C" fn(*mut drm_atomic_commit)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_config {
    mutex: mutex,
    connection_mutex: drm_modeset_lock,
    acquire_ctx: *mut drm_modeset_acquire_ctx,
    idr_mutex: mutex,
    object_idr: idr,
    tile_idr: idr,
    fb_lock: mutex,
    num_fb: i32,
    fb_list: list_head,
    connector_list_lock: spinlock,
    num_connector: i32,
    connector_ida: ida,
    connector_list: list_head,
    connector_free_list: llist_head,
    connector_free_work: work_struct,
    num_encoder: i32,
    encoder_list: list_head,
    num_total_plane: i32,
    plane_list: list_head,
    panic_lock: raw_spinlock,
    num_colorop: i32,
    colorop_list: list_head,
    num_crtc: i32,
    crtc_list: list_head,
    property_list: list_head,
    privobj_list: list_head,
    min_width: u32,
    min_height: u32,
    max_width: u32,
    max_height: u32,
    funcs: *const drm_mode_config_funcs,
    poll_enabled: bool,
    poll_running: bool,
    delayed_event: bool,
    output_poll_work: delayed_work,
    blob_lock: mutex,
    property_blob_list: list_head,
    edid_property: *mut drm_property,
    dpms_property: *mut drm_property,
    path_property: *mut drm_property,
    tile_property: *mut drm_property,
    panel_type_property: *mut drm_property,
    link_status_property: *mut drm_property,
    plane_type_property: *mut drm_property,
    prop_src_x: *mut drm_property,
    prop_src_y: *mut drm_property,
    prop_src_w: *mut drm_property,
    prop_src_h: *mut drm_property,
    prop_crtc_x: *mut drm_property,
    prop_crtc_y: *mut drm_property,
    prop_crtc_w: *mut drm_property,
    prop_crtc_h: *mut drm_property,
    prop_fb_id: *mut drm_property,
    prop_in_fence_fd: *mut drm_property,
    prop_out_fence_ptr: *mut drm_property,
    prop_crtc_id: *mut drm_property,
    prop_fb_damage_clips: *mut drm_property,
    prop_active: *mut drm_property,
    prop_mode_id: *mut drm_property,
    prop_vrr_enabled: *mut drm_property,
    dvi_i_subconnector_property: *mut drm_property,
    dvi_i_select_subconnector_property: *mut drm_property,
    dp_subconnector_property: *mut drm_property,
    tv_subconnector_property: *mut drm_property,
    tv_select_subconnector_property: *mut drm_property,
    legacy_tv_mode_property: *mut drm_property,
    tv_mode_property: *mut drm_property,
    tv_left_margin_property: *mut drm_property,
    tv_right_margin_property: *mut drm_property,
    tv_top_margin_property: *mut drm_property,
    tv_bottom_margin_property: *mut drm_property,
    tv_brightness_property: *mut drm_property,
    tv_contrast_property: *mut drm_property,
    tv_flicker_reduction_property: *mut drm_property,
    tv_overscan_property: *mut drm_property,
    tv_saturation_property: *mut drm_property,
    tv_hue_property: *mut drm_property,
    scaling_mode_property: *mut drm_property,
    aspect_ratio_property: *mut drm_property,
    content_type_property: *mut drm_property,
    degamma_lut_property: *mut drm_property,
    degamma_lut_size_property: *mut drm_property,
    ctm_property: *mut drm_property,
    gamma_lut_property: *mut drm_property,
    gamma_lut_size_property: *mut drm_property,
    background_color_property: *mut drm_property,
    suggested_x_property: *mut drm_property,
    suggested_y_property: *mut drm_property,
    non_desktop_property: *mut drm_property,
    panel_orientation_property: *mut drm_property,
    writeback_fb_id_property: *mut drm_property,
    writeback_pixel_formats_property: *mut drm_property,
    writeback_out_fence_ptr_property: *mut drm_property,
    hdr_output_metadata_property: *mut drm_property,
    content_protection_property: *mut drm_property,
    hdcp_content_type_property: *mut drm_property,
    preferred_depth: u32,
    prefer_shadow: u32,
    quirk_addfb_prefer_xbgr_30bpp: bool,
    quirk_addfb_prefer_host_byte_order: bool,
    async_page_flip: bool,
    fb_modifiers_not_supported: bool,
    normalize_zpos: bool,
    modifiers_property: *mut drm_property,
    async_modifiers_property: *mut drm_property,
    size_hints_property: *mut drm_property,
    cursor_width: u32,
    cursor_height: u32,
    suspend_state: *mut drm_atomic_commit,
    helper_private: *const drm_mode_config_helper_funcs,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_device {
    if_version: i32,
    r#ref: kref,
    dev: *mut device,
    dma_dev: *mut device,
    managed: __SlateRecord_drm_device_h_113,
    driver: *const drm_driver,
    dev_private: *mut (),
    primary: *mut drm_minor,
    render: *mut drm_minor,
    accel: *mut drm_minor,
    registered: bool,
    master: *mut drm_master,
    driver_features: u32,
    unplugged: bool,
    anon_inode: *mut inode,
    unique: *mut u8,
    master_mutex: mutex,
    open_count: __SlateRecord_types_h_188,
    filelist_mutex: mutex,
    filelist: list_head,
    filelist_internal: list_head,
    clientlist_mutex: mutex,
    clientlist: list_head,
    client_sysrq_list: list_head,
    vblank_disable_immediate: bool,
    vblank: *mut drm_vblank_crtc,
    vblank_time_lock: spinlock,
    vbl_lock: spinlock,
    max_vblank_count: u32,
    vblank_event_list: list_head,
    event_lock: spinlock,
    num_crtcs: u32,
    mode_config: drm_mode_config,
    object_name_lock: mutex,
    object_name_idr: idr,
    vma_offset_manager: *mut drm_vma_offset_manager,
    vram_mm: *mut drm_vram_mm,
    switch_power_state: u32,
    fb_helper: *mut drm_fb_helper,
    debugfs_root: *mut dentry,
    gem_lru_mutex: mutex,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_driver {
    load: Option<unsafe extern "C" fn(*mut drm_device, u64) -> i32>,
    open: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file) -> i32>,
    postclose: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file)>,
    unload: Option<unsafe extern "C" fn(*mut drm_device)>,
    release: Option<unsafe extern "C" fn(*mut drm_device)>,
    master_set: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file, bool)>,
    master_drop: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file)>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_minor)>,
    gem_create_object: Option<unsafe extern "C" fn(*mut drm_device, u64) -> *mut drm_gem_object>,
    prime_handle_to_fd: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file, u32, u32, *mut i32) -> i32>,
    prime_fd_to_handle: Option<unsafe extern "C" fn(*mut drm_device, *mut drm_file, i32, *mut u32) -> i32>,
    gem_prime_import: Option<unsafe extern "C" fn(*mut drm_device, *mut dma_buf) -> *mut drm_gem_object>,
    gem_prime_import_sg_table: Option<unsafe extern "C" fn(*mut drm_device, *mut dma_buf_attachment, *mut sg_table) -> *mut drm_gem_object>,
    dumb_create: Option<unsafe extern "C" fn(*mut drm_file, *mut drm_device, *mut drm_mode_create_dumb) -> i32>,
    dumb_map_offset: Option<unsafe extern "C" fn(*mut drm_file, *mut drm_device, u32, *mut u64) -> i32>,
    fbdev_probe: Option<unsafe extern "C" fn(*mut drm_fb_helper, *mut drm_fb_helper_surface_size) -> i32>,
    show_fdinfo: Option<unsafe extern "C" fn(*mut drm_printer, *mut drm_file)>,
    major: i32,
    minor: i32,
    patchlevel: i32,
    name: *mut u8,
    desc: *mut u8,
    driver_features: u32,
    ioctls: *const drm_ioctl_desc,
    num_ioctls: i32,
    fops: *const file_operations,
}

fn drm_core_check_all_features(dev: *const drm_device, features: u32) -> bool {
    let supported: u32 = unsafe {
        (*(*dev).driver).driver_features & (*dev).driver_features
    };
    features != 0 && supported & features == features
}

fn drm_core_check_feature(dev: *const drm_device, feature: u32) -> bool {
    drm_core_check_all_features(dev, feature)
}

fn drm_drv_uses_atomic_modeset(dev: *mut drm_device) -> bool {
    drm_core_check_feature(dev as *const drm_device, DRIVER_ATOMIC)
        || !::slate_support::opaque_is_null(unsafe { (*dev).mode_config.funcs })
            && (unsafe { (*(*dev).mode_config.funcs).atomic_commit }) != None
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_display_mode {
    clock: i32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    flags: u32,
    crtc_clock: i32,
    crtc_hdisplay: u16,
    crtc_hblank_start: u16,
    crtc_hblank_end: u16,
    crtc_hsync_start: u16,
    crtc_hsync_end: u16,
    crtc_htotal: u16,
    crtc_hskew: u16,
    crtc_vdisplay: u16,
    crtc_vblank_start: u16,
    crtc_vblank_end: u16,
    crtc_vsync_start: u16,
    crtc_vsync_end: u16,
    crtc_vtotal: u16,
    width_mm: u16,
    height_mm: u16,
    r#type: u8,
    expose_to_userspace: bool,
    head: list_head,
    name: [u8; 32],
    status: i32,
    picture_aspect_ratio: u32,
}

fn drm_mode_is_stereo(mode: *const drm_display_mode) -> bool {
    (unsafe { (*mode).flags }) & (DRM_MODE_FLAG_3D_MASK as u32) != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmsg_dump_detail {
    reason: u32,
    description: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kmsg_dumper {
    list: list_head,
    dump: Option<unsafe extern "C" fn(*mut kmsg_dumper, *mut kmsg_dump_detail)>,
    max_reason: u32,
    registered: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_rect {
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane_state {
    plane: *mut drm_plane,
    crtc: *mut drm_crtc,
    fb: *mut drm_framebuffer,
    fence: *mut dma_fence,
    crtc_x: i32,
    crtc_y: i32,
    crtc_w: u32,
    crtc_h: u32,
    src_x: u32,
    src_y: u32,
    src_h: u32,
    src_w: u32,
    hotspot_x: i32,
    hotspot_y: i32,
    alpha: u16,
    pixel_blend_mode: u16,
    rotation: u32,
    zpos: u32,
    normalized_zpos: u32,
    color_encoding: u32,
    color_range: u32,
    fb_damage_clips: *mut drm_property_blob,
    ignore_damage_clips: bool,
    src: drm_rect,
    dst: drm_rect,
    visible: bool,
    scaling_filter: u32,
    color_pipeline: *mut drm_colorop,
    commit: *mut drm_crtc_commit,
    state: *mut drm_atomic_commit,
    __slate_bits_0: __slate_bits::__SlateBits887U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane_funcs {
    update_plane: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_crtc, *mut drm_framebuffer, i32, i32, u32, u32, u32, u32, u32, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    disable_plane: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_modeset_acquire_ctx) -> i32>,
    destroy: Option<unsafe extern "C" fn(*mut drm_plane)>,
    reset: Option<unsafe extern "C" fn(*mut drm_plane)>,
    set_property: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_property, u64) -> i32>,
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_plane) -> *mut drm_plane_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_plane) -> *mut drm_plane_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_plane_state)>,
    atomic_set_property: Option<unsafe extern "C" fn(*mut drm_plane, *mut drm_plane_state, *mut drm_property, u64) -> i32>,
    atomic_get_property: Option<unsafe extern "C" fn(*mut drm_plane, *const drm_plane_state, *mut drm_property, *mut u64) -> i32>,
    late_register: Option<unsafe extern "C" fn(*mut drm_plane) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_plane)>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_plane_state)>,
    format_mod_supported: Option<unsafe extern "C" fn(*mut drm_plane, u32, u64) -> bool>,
    format_mod_supported_async: Option<unsafe extern "C" fn(*mut drm_plane, u32, u64) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_plane {
    dev: *mut drm_device,
    head: list_head,
    name: *mut u8,
    mutex: drm_modeset_lock,
    base: drm_mode_object,
    possible_crtcs: u32,
    format_types: *mut u32,
    format_count: u32,
    format_default: bool,
    modifiers: *mut u64,
    modifier_count: u32,
    crtc: *mut drm_crtc,
    fb: *mut drm_framebuffer,
    old_fb: *mut drm_framebuffer,
    funcs: *const drm_plane_funcs,
    properties: drm_object_properties,
    r#type: u32,
    index: u32,
    helper_private: *const drm_plane_helper_funcs,
    state: *mut drm_plane_state,
    alpha_property: *mut drm_property,
    zpos_property: *mut drm_property,
    rotation_property: *mut drm_property,
    blend_mode_property: *mut drm_property,
    color_encoding_property: *mut drm_property,
    color_range_property: *mut drm_property,
    color_pipeline_property: *mut drm_property,
    scaling_filter_property: *mut drm_property,
    hotspot_x_property: *mut drm_property,
    hotspot_y_property: *mut drm_property,
    kmsg_panic: kmsg_dumper,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_crc_entry {
    has_frame_counter: bool,
    frame: u32,
    crcs: [u32; 10],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_crc {
    lock: spinlock,
    source: *const u8,
    opened: bool,
    overflow: bool,
    entries: *mut drm_crtc_crc_entry,
    head: i32,
    tail: i32,
    values_cnt: u64,
    wq: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_state {
    crtc: *mut drm_crtc,
    enable: bool,
    active: bool,
    __slate_bits_0: __slate_bits::__SlateBits899U0,
    no_vblank: bool,
    plane_mask: u32,
    connector_mask: u32,
    encoder_mask: u32,
    adjusted_mode: drm_display_mode,
    mode: drm_display_mode,
    mode_blob: *mut drm_property_blob,
    degamma_lut: *mut drm_property_blob,
    ctm: *mut drm_property_blob,
    gamma_lut: *mut drm_property_blob,
    background_color: u64,
    target_vblank: u32,
    async_flip: bool,
    vrr_enabled: bool,
    self_refresh_active: bool,
    scaling_filter: u32,
    sharpness_strength: u8,
    event: *mut drm_pending_vblank_event,
    commit: *mut drm_crtc_commit,
    state: *mut drm_atomic_commit,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc_funcs {
    reset: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    cursor_set: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_file, u32, u32, u32) -> i32>,
    cursor_set2: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_file, u32, u32, u32, i32, i32) -> i32>,
    cursor_move: Option<unsafe extern "C" fn(*mut drm_crtc, i32, i32) -> i32>,
    gamma_set: Option<unsafe extern "C" fn(*mut drm_crtc, *mut u16, *mut u16, *mut u16, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    destroy: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    set_config: Option<unsafe extern "C" fn(*mut drm_mode_set, *mut drm_modeset_acquire_ctx) -> i32>,
    page_flip: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_framebuffer, *mut drm_pending_vblank_event, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    page_flip_target: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_framebuffer, *mut drm_pending_vblank_event, u32, u32, *mut drm_modeset_acquire_ctx) -> i32>,
    set_property: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_property, u64) -> i32>,
    atomic_create_state: Option<unsafe extern "C" fn(*mut drm_crtc) -> *mut drm_crtc_state>,
    atomic_duplicate_state: Option<unsafe extern "C" fn(*mut drm_crtc) -> *mut drm_crtc_state>,
    atomic_destroy_state: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_crtc_state)>,
    atomic_set_property: Option<unsafe extern "C" fn(*mut drm_crtc, *mut drm_crtc_state, *mut drm_property, u64) -> i32>,
    atomic_get_property: Option<unsafe extern "C" fn(*mut drm_crtc, *const drm_crtc_state, *mut drm_property, *mut u64) -> i32>,
    late_register: Option<unsafe extern "C" fn(*mut drm_crtc) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    set_crc_source: Option<unsafe extern "C" fn(*mut drm_crtc, *const u8) -> i32>,
    verify_crc_source: Option<unsafe extern "C" fn(*mut drm_crtc, *const u8, *mut u64) -> i32>,
    get_crc_sources: Option<unsafe extern "C" fn(*mut drm_crtc, *mut u64) -> *const *const u8>,
    atomic_print_state: Option<unsafe extern "C" fn(*mut drm_printer, *const drm_crtc_state)>,
    get_vblank_counter: Option<unsafe extern "C" fn(*mut drm_crtc) -> u32>,
    enable_vblank: Option<unsafe extern "C" fn(*mut drm_crtc) -> i32>,
    disable_vblank: Option<unsafe extern "C" fn(*mut drm_crtc)>,
    get_vblank_timestamp: Option<unsafe extern "C" fn(*mut drm_crtc, *mut i32, *mut i64, bool) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_crtc {
    dev: *mut drm_device,
    port: *mut device_node,
    head: list_head,
    name: *mut u8,
    mutex: drm_modeset_lock,
    base: drm_mode_object,
    primary: *mut drm_plane,
    cursor: *mut drm_plane,
    index: u32,
    cursor_x: i32,
    cursor_y: i32,
    enabled: bool,
    mode: drm_display_mode,
    hwmode: drm_display_mode,
    x: i32,
    y: i32,
    funcs: *const drm_crtc_funcs,
    gamma_size: u32,
    gamma_store: *mut u16,
    helper_private: *const drm_crtc_helper_funcs,
    properties: drm_object_properties,
    scaling_filter_property: *mut drm_property,
    sharpness_strength_property: *mut drm_property,
    state: *mut drm_crtc_state,
    commit_list: list_head,
    commit_lock: spinlock,
    debugfs_entry: *mut dentry,
    crc: drm_crtc_crc,
    fence_context: u32,
    fence_lock: spinlock,
    fence_seqno: u64,
    timeline_name: [u8; 32],
    self_refresh_data: *mut drm_self_refresh_data,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_mode_set {
    fb: *mut drm_framebuffer,
    crtc: *mut drm_crtc,
    mode: *mut drm_display_mode,
    x: u32,
    y: u32,
    connectors: *mut *mut drm_connector,
    num_connectors: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_encoder_funcs {
    reset: Option<unsafe extern "C" fn(*mut drm_encoder)>,
    destroy: Option<unsafe extern "C" fn(*mut drm_encoder)>,
    late_register: Option<unsafe extern "C" fn(*mut drm_encoder) -> i32>,
    early_unregister: Option<unsafe extern "C" fn(*mut drm_encoder)>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_encoder, *mut dentry)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_encoder {
    dev: *mut drm_device,
    head: list_head,
    base: drm_mode_object,
    name: *mut u8,
    encoder_type: i32,
    index: u32,
    possible_crtcs: u32,
    possible_clones: u32,
    crtc: *mut drm_crtc,
    bridge_chain: list_head,
    bridge_chain_mutex: mutex,
    funcs: *const drm_encoder_funcs,
    helper_private: *const drm_encoder_helper_funcs,
    debugfs_entry: *mut dentry,
}

fn drm_encoder_index(encoder: *const drm_encoder) -> u32 {
    unsafe { (*encoder).index }
}

fn drm_encoder_mask(encoder: *const drm_encoder) -> u32 {
    (1i32 << drm_encoder_index(encoder)) as u32
}

// drm_for_each_encoder_mask - iterate over encoders specified by bitmask
// @encoder: the loop cursor
// @dev: the DRM device
// @encoder_mask: bitmask of encoder indices
//
// Iterate over all encoders specified by bitmask.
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

#[repr(C)]
#[derive(Clone, Copy)]
struct scatterlist {
    page_link: u64,
    offset: u32,
    length: u32,
    dma_address: u64,
    dma_length: u32,
    dma_flags: u32,
}

// These macros should be used after a dma_map_sg call has been done
// to get bus addresses of each of the SG entries and their lengths.
// You should only work with the number of sg entries dma_map_sg
// returns, or alternatively stop on the first sg_dma_len(sg) which
// is 0.
#[repr(C)]
#[derive(Clone, Copy)]
struct sg_table {
    sgl: *mut scatterlist,
    nents: u32,
    orig_nents: u32,
}

// We overload the LSB of the page pointer to indicate whether it's
// a valid sg entry, or whether it points to the start of a new scatterlist.
// Those low bits are there for everyone! (thanks mason :-)
#[repr(C)]
#[derive(Clone, Copy)]
struct drm_prime_file_private {
    lock: mutex,
    dmabufs: rb_root,
    handles: rb_root,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_minor {
    index: i32,
    r#type: i32,
    kdev: *mut device,
    dev: *mut drm_device,
    debugfs_symlink: *mut dentry,
    debugfs_root: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_pending_event {
    completion: *mut completion,
    completion_release: Option<unsafe extern "C" fn(*mut completion)>,
    event: *mut drm_event,
    fence: *mut dma_fence,
    file_priv: *mut drm_file,
    link: list_head,
    pending_link: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_file {
    authenticated: bool,
    stereo_allowed: bool,
    universal_planes: bool,
    atomic: bool,
    aspect_ratio_allowed: bool,
    writeback_connectors: bool,
    plane_color_pipeline: bool,
    was_master: bool,
    is_master: bool,
    supports_virtualized_cursor_plane: bool,
    master: *mut drm_master,
    master_lookup_lock: spinlock,
    pid: *mut pid,
    client_id: u64,
    magic: u32,
    lhead: list_head,
    minor: *mut drm_minor,
    object_idr: idr,
    table_lock: spinlock,
    syncobj_xa: xarray,
    filp: *mut file,
    driver_priv: *mut (),
    fbs: list_head,
    fbs_lock: mutex,
    blobs: list_head,
    event_wait: wait_queue_head,
    pending_event_list: list_head,
    event_list: list_head,
    event_space: i32,
    event_read_lock: mutex,
    prime: drm_prime_file_private,
    client_name: *const u8,
    client_name_lock: mutex,
    debugfs_client: *mut dentry,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_panel_funcs {
    prepare: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    enable: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    disable: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    unprepare: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    get_modes: Option<unsafe extern "C" fn(*mut drm_panel, *mut drm_connector) -> i32>,
    get_orientation: Option<unsafe extern "C" fn(*mut drm_panel) -> i32>,
    get_timings: Option<unsafe extern "C" fn(*mut drm_panel, u32, *mut display_timing) -> i32>,
    debugfs_init: Option<unsafe extern "C" fn(*mut drm_panel, *mut dentry)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_panel {
    dev: *mut device,
    backlight: *mut backlight_device,
    funcs: *const drm_panel_funcs,
    connector_type: i32,
    list: list_head,
    followers: list_head,
    follower_lock: mutex,
    prepare_prev_first: bool,
    prepared: bool,
    enabled: bool,
    container: *mut (),
    refcount: kref,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_printer {
    printfn: Option<unsafe extern "C" fn(*mut drm_printer, *mut va_format)>,
    puts: Option<unsafe extern "C" fn(*mut drm_printer, *const u8)>,
    arg: *mut (),
    origin: *const (),
    prefix: *const u8,
    line: __SlateRecord_drm_print_h_181,
    category: u32,
}

fn __drm_to_dev(drm: *const drm_device) -> *mut device {
    if !::slate_support::opaque_is_null(drm) {
        unsafe { (*drm).dev }
    } else {
        core::ptr::null_mut::<device>()
    }
}

// Helper for struct drm_device based logging.
// NOTE: this is deprecated in favor of pr_info().
// Helper for struct drm_device based WARNs
fn drm_privacy_screen_put(r#priv: *mut drm_privacy_screen) {}

fn drm_privacy_screen_set_sw_state(
    r#priv: *mut drm_privacy_screen,
    sw_state: u32,
) -> i32 {
    ENODEV.wrapping_neg()
}

fn drm_privacy_screen_get_state(
    r#priv: *mut drm_privacy_screen,
    sw_state_ret: &mut u32,
    hw_state_ret: &mut u32,
) {
    *sw_state_ret = PRIVACY_SCREEN_DISABLED;
    *hw_state_ret = PRIVACY_SCREEN_DISABLED;
}

fn drm_privacy_screen_register_notifier(
    r#priv: *mut drm_privacy_screen,
    nb: *mut notifier_block,
) -> i32 {
    ENODEV.wrapping_neg()
}

fn drm_privacy_screen_unregister_notifier(
    r#priv: *mut drm_privacy_screen,
    nb: *mut notifier_block,
) -> i32 {
    ENODEV.wrapping_neg()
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

fn fwnode_handle_put(fwnode: *mut fwnode_handle) {
    fwnode_call_void_op!(fwnode, put);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kthread_worker {
    flags: u32,
    lock: raw_spinlock,
    work_list: list_head,
    delayed_work_list: list_head,
    task: *mut task_struct,
    current_work: *mut kthread_work,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kthread_work {
    node: list_head,
    func: Option<unsafe extern "C" fn(*mut kthread_work)>,
    worker: *mut kthread_worker,
    canceling: i32,
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_drm_get_connector_type_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_init: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_dynamic_init: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_init_with_ddc: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drmm_connector_init: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drmm_connector_hdmi_init: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_edid_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_encoder: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_has_possible_encoder: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_cec_phys_addr_invalidate: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_cec_phys_addr_set: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_cleanup: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_register: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_dynamic_register: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_unregister: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_get_connector_status_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_list_iter_begin: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {16} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_list_iter_next: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {17} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_list_iter_end: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {18} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_get_subpixel_order_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {19} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_display_info_set_bus_formats: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {20} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_get_tv_mode_from_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {21} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_hdmi_connector_get_broadcast_rgb_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {22} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_hdmi_connector_get_output_format_name: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {23} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_dvi_i_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {24} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_dp_subconnector_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {25} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_content_type_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {26} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_tv_margin_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {27} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_tv_margin_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {28} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_tv_properties_legacy: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {29} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_tv_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {30} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_scaling_mode_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {31} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_vrr_capable_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {32} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_scaling_mode_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {33} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_aspect_ratio_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {34} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_hdmi_colorspace_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {35} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_dp_colorspace_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {36} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_content_type_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {37} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_suggested_offset_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {38} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_path_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {39} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_tile_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {40} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_link_status_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {41} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_max_bpc_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {42} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_hdr_output_metadata_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {43} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_broadcast_rgb_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {44} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_colorspace_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {45} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_color_format_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {46} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_atomic_hdr_metadata_equal: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {47} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_vrr_capable_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {48} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_panel_orientation: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {49} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_panel_orientation_with_quirk: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {50} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_set_orientation_from_panel: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {51} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_create_privacy_screen_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {52} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_privacy_screen_properties: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {53} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_privacy_screen_provider: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {54} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_update_privacy_screen: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {55} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_oob_hotplug_event: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {56} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_get_color_format: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {57} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_put_tile_group: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {58} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_get_tile_group: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {59} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_mode_create_tile_group: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {60} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_drm_connector_attach_panel_type_property: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {61} ; .previous",
    sym drm_get_connector_type_name,
    sym drm_connector_init,
    sym drm_connector_dynamic_init,
    sym drm_connector_init_with_ddc,
    sym drmm_connector_init,
    sym drmm_connector_hdmi_init,
    sym drm_connector_attach_edid_property,
    sym drm_connector_attach_encoder,
    sym drm_connector_has_possible_encoder,
    sym drm_connector_cec_phys_addr_invalidate,
    sym drm_connector_cec_phys_addr_set,
    sym drm_connector_cleanup,
    sym drm_connector_register,
    sym drm_connector_dynamic_register,
    sym drm_connector_unregister,
    sym drm_get_connector_status_name,
    sym drm_connector_list_iter_begin,
    sym drm_connector_list_iter_next,
    sym drm_connector_list_iter_end,
    sym drm_get_subpixel_order_name,
    sym drm_display_info_set_bus_formats,
    sym drm_get_tv_mode_from_name,
    sym drm_hdmi_connector_get_broadcast_rgb_name,
    sym drm_hdmi_connector_get_output_format_name,
    sym drm_mode_create_dvi_i_properties,
    sym drm_connector_attach_dp_subconnector_property,
    sym drm_connector_attach_content_type_property,
    sym drm_connector_attach_tv_margin_properties,
    sym drm_mode_create_tv_margin_properties,
    sym drm_mode_create_tv_properties_legacy,
    sym drm_mode_create_tv_properties,
    sym drm_mode_create_scaling_mode_property,
    sym drm_connector_attach_vrr_capable_property,
    sym drm_connector_attach_scaling_mode_property,
    sym drm_mode_create_aspect_ratio_property,
    sym drm_mode_create_hdmi_colorspace_property,
    sym drm_mode_create_dp_colorspace_property,
    sym drm_mode_create_content_type_property,
    sym drm_mode_create_suggested_offset_properties,
    sym drm_connector_set_path_property,
    sym drm_connector_set_tile_property,
    sym drm_connector_set_link_status_property,
    sym drm_connector_attach_max_bpc_property,
    sym drm_connector_attach_hdr_output_metadata_property,
    sym drm_connector_attach_broadcast_rgb_property,
    sym drm_connector_attach_colorspace_property,
    sym drm_connector_attach_color_format_property,
    sym drm_connector_atomic_hdr_metadata_equal,
    sym drm_connector_set_vrr_capable_property,
    sym drm_connector_set_panel_orientation,
    sym drm_connector_set_panel_orientation_with_quirk,
    sym drm_connector_set_orientation_from_panel,
    sym drm_connector_create_privacy_screen_properties,
    sym drm_connector_attach_privacy_screen_properties,
    sym drm_connector_attach_privacy_screen_provider,
    sym drm_connector_update_privacy_screen,
    sym drm_connector_oob_hotplug_event,
    sym drm_connector_get_color_format,
    sym drm_mode_put_tile_group,
    sym drm_mode_get_tile_group,
    sym drm_mode_create_tile_group,
    sym drm_connector_attach_panel_type_property,
    options(att_syntax),
);

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_ioctl_desc {
    cmd: u32,
    flags: u32,
    func: Option<unsafe extern "C" fn(*mut drm_device, *mut (), *mut drm_file) -> i32>,
    name: *const u8,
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
struct drm_pending_vblank_event {
    base: drm_pending_event,
    pipe: u32,
    sequence: u64,
    event: __SlateRecord_drm_vblank_h_59,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vblank_crtc_config {
    offdelay_ms: i32,
    disable_immediate: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vblank_crtc_timer {
    timer: hrtimer,
    interval_lock: spinlock,
    interval: i64,
    crtc: *mut drm_crtc,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_vblank_crtc {
    dev: *mut drm_device,
    queue: wait_queue_head,
    disable_timer: timer_list,
    seqlock: seqlock,
    count: __SlateRecord_types_h_195,
    time: i64,
    refcount: __SlateRecord_types_h_188,
    last: u32,
    max_vblank_count: u32,
    inmodeset: u32,
    pipe: u32,
    framedur_ns: i32,
    linedur_ns: i32,
    hwmode: drm_display_mode,
    config: drm_vblank_crtc_config,
    enabled: bool,
    worker: *mut kthread_worker,
    pending_work: list_head,
    work_wait_queue: wait_queue_head,
    vblank_timer: drm_vblank_crtc_timer,
}

// DOC: overview
//
// In DRM connectors are the general abstraction for display sinks, and include
// also fixed panels or anything else that can display pixels in some form. As
// opposed to all other KMS objects representing hardware (like CRTC, encoder or
// plane abstractions) connectors can be hotplugged and unplugged at runtime.
// Hence they are reference-counted using drm_connector_get() and
// drm_connector_put().
//
// KMS driver must create, initialize, register and attach at a &struct
// drm_connector for each such sink. The instance is created as other KMS
// objects and initialized by setting the following fields. The connector is
// initialized with a call to drm_connector_init() with a pointer to the
// &struct drm_connector_funcs and a connector type, and then exposed to
// userspace with a call to drm_connector_register().
//
// Connectors must be attached to an encoder to be used. For devices that map
// connectors to encoders 1:1, the connector should be attached at
// initialization time with a call to drm_connector_attach_encoder(). The
// driver must also set the &drm_connector.encoder field to point to the
// attached encoder.
//
// For connectors which are not fixed (like built-in panels) the driver needs to
// support hotplug notifications. The simplest way to do that is by using the
// probe helpers, see drm_kms_helper_poll_init() for connectors which don't have
// hardware support for hotplug interrupts. Connectors with hardware hotplug
// support can instead use e.g. drm_helper_hpd_irq_event().
/// Global connector list for drm_connector_find_by_fwnode().
/// Note drm_connector_[un]register() first take connector->lock and then
/// take the connector_list_lock.
static mut connector_list_lock: mutex = mutex {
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

static mut connector_list: list_head = list_head {
    next: core::ptr::addr_of_mut!(connector_list),
    prev: core::ptr::addr_of_mut!(connector_list),
};

#[repr(C)]
#[derive(Clone, Copy)]
struct drm_conn_prop_enum_list {
    r#type: i32,
    name: *const u8,
    ida: ida,
}

// Connector and encoder types.
static mut drm_connector_enum_list: __SlateAlign16<[drm_conn_prop_enum_list; 21]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t0.r#type = 0i32;
            __t0.name = c"Unknown".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t1.r#type = 1i32;
            __t1.name = c"VGA".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t2.r#type = 2i32;
            __t2.name = c"DVI-I".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t3.r#type = 3i32;
            __t3.name = c"DVI-D".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t4.r#type = 4i32;
            __t4.name = c"DVI-A".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t5.r#type = 5i32;
            __t5.name = c"Composite".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t6.r#type = 6i32;
            __t6.name = c"SVIDEO".as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t7.r#type = 7i32;
            __t7.name = c"LVDS".as_ptr() as *const u8;
            __t7
        },
        {
            let mut __t8: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t8.r#type = 8i32;
            __t8.name = c"Component".as_ptr() as *const u8;
            __t8
        },
        {
            let mut __t9: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t9.r#type = 9i32;
            __t9.name = c"DIN".as_ptr() as *const u8;
            __t9
        },
        {
            let mut __t10: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t10.r#type = 10i32;
            __t10.name = c"DP".as_ptr() as *const u8;
            __t10
        },
        {
            let mut __t11: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t11.r#type = 11i32;
            __t11.name = c"HDMI-A".as_ptr() as *const u8;
            __t11
        },
        {
            let mut __t12: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t12.r#type = 12i32;
            __t12.name = c"HDMI-B".as_ptr() as *const u8;
            __t12
        },
        {
            let mut __t13: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t13.r#type = 13i32;
            __t13.name = c"TV".as_ptr() as *const u8;
            __t13
        },
        {
            let mut __t14: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t14.r#type = 14i32;
            __t14.name = c"eDP".as_ptr() as *const u8;
            __t14
        },
        {
            let mut __t15: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t15.r#type = 15i32;
            __t15.name = c"Virtual".as_ptr() as *const u8;
            __t15
        },
        {
            let mut __t16: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t16.r#type = 16i32;
            __t16.name = c"DSI".as_ptr() as *const u8;
            __t16
        },
        {
            let mut __t17: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t17.r#type = 17i32;
            __t17.name = c"DPI".as_ptr() as *const u8;
            __t17
        },
        {
            let mut __t18: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t18.r#type = 18i32;
            __t18.name = c"Writeback".as_ptr() as *const u8;
            __t18
        },
        {
            let mut __t19: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t19.r#type = 19i32;
            __t19.name = c"SPI".as_ptr() as *const u8;
            __t19
        },
        {
            let mut __t20: drm_conn_prop_enum_list = unsafe { core::mem::zeroed() };
            __t20.r#type = 20i32;
            __t20.name = c"USB".as_ptr() as *const u8;
            __t20
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_connector_ida_init() {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__82!() {
        ida_init(
            unsafe { core::ptr::addr_of_mut!(drm_connector_enum_list.0[i as usize].ida) },
        );
        i = i.wrapping_add(1);
    }
}

#[unsafe(no_mangle)]
extern "C" fn drm_connector_ida_destroy() {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__24!() {
        unsafe {
            ida_destroy(
                core::ptr::addr_of_mut!(drm_connector_enum_list.0[i as usize].ida),
            )
        };
        i = i.wrapping_add(1);
    }
}

/// drm_get_connector_type_name - return a string for connector type
/// @type: The connector type (DRM_MODE_CONNECTOR_*)
///
/// Returns: the name of the connector type, or NULL if the type is not valid.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_get_connector_type_name")]
extern "C" fn drm_get_connector_type_name(r#type: u32) -> *const u8 {
    if (r#type as u64) < ARRAY_SIZE__87!() {
        return unsafe { drm_connector_enum_list.0[r#type as usize].name };
    }
    core::ptr::null::<u8>()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_get_connector_type_name_536: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *const u8>, *mut ()>(
        Some(drm_get_connector_type_name),
    )
};

/// drm_connector_get_cmdline_mode - reads the user's cmdline mode
/// @connector: connector to query
///
/// The kernel supports per-connector configuration of its consoles through
/// use of the video= parameter. This function parses that option and
/// extracts the user's specified mode (or enable/disable status) for a
/// particular connector. This is typically only used during the early fbdev
/// setup.
fn drm_connector_get_cmdline_mode(connector: *mut drm_connector) {
    let mode: *mut drm_cmdline_mode = unsafe {
        core::ptr::addr_of_mut!((*connector).cmdline_mode)
    };
    let mut option: *const u8 = core::ptr::null();
    option = unsafe { video_get_options((*connector).name as *const u8) };
    if ::slate_support::opaque_is_null(option) {
        return;
    }
    if !unsafe {
        drm_mode_parse_command_line_for_connector(
            option,
            connector as *const drm_connector,
            mode,
        )
    } {
        return;
    }
    if (unsafe { (*mode).force }) != 0 {
        unsafe {
            printk__2!(
                c"\x016[drm] forcing %s connector %s\n".as_ptr() as *mut u8,
                (*connector).name,
                drm_get_connector_force_name((*mode).force)
            );
            (*connector).force = (*mode).force;
        }
    }
    if (unsafe { (*mode).panel_orientation }) != DRM_MODE_PANEL_ORIENTATION_UNKNOWN {
        unsafe {
            printk__2!(
                c"\x016[drm] cmdline forces connector %s panel_orientation to %d\n"
                    .as_ptr() as *mut u8,
                (*connector).name,
                (*mode).panel_orientation
            );
        }
        drm_connector_set_panel_orientation(
            connector,
            unsafe { (*mode).panel_orientation },
        );
    }
    unsafe {
        DRM_DEBUG_KMS__8!(
            c"cmdline mode for connector %s %s %dx%d@%dHz%s%s%s\n".as_ptr() as *mut u8,
            (*connector).name,
            (*mode).name.as_mut_ptr(),
            (*mode).xres,
            (*mode).yres,
            if (*mode).refresh_specified { (*mode).refresh } else { 60i32 },
            if (*mode).rb {
                c" reduced blanking".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            if (*mode).margins {
                c" with margins".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            },
            if (*mode).interlace {
                c" interlaced".as_ptr() as *mut u8
            } else {
                c"".as_ptr() as *mut u8
            }
        );
    }
}

#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_free")]
extern "C" fn drm_connector_free(kref: *mut kref) {
    let mut __v0: *mut drm_connector;
    __v0 = unsafe {
        (((kref as *mut ()) as *const u8)
            .wrapping_offset(-(offsetof__13!(drm_connector) as isize)) as *mut ())
            as *mut drm_connector
    };
    let connector: *mut drm_connector = __v0;
    let dev: *mut drm_device = unsafe { (*connector).dev };
    unsafe {
        drm_mode_object_unregister(dev, core::ptr::addr_of_mut!((*connector).base))
    };
    unsafe { (*(*connector).funcs).destroy.unwrap()(connector) };
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_free_work_fn")]
extern "C" fn drm_connector_free_work_fn(work: *mut work_struct) {
    let mut connector: *mut drm_connector = core::ptr::null_mut();
    let mut n: *mut drm_connector = core::ptr::null_mut();
    let mut __v0: *mut drm_device;
    __v0 = unsafe {
        (((work as *mut ()) as *const u8)
            .wrapping_offset(-(offsetof__57!(drm_device) as isize)) as *mut ())
            as *mut drm_device
    };
    let dev: *mut drm_device = __v0;
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*dev).mode_config)
    };
    let mut flags: u64 = 0;
    let mut freed: *mut llist_node = core::ptr::null_mut();
    unsafe {
        spin_lock_irqsave!(
            core::ptr::addr_of_mut!((*config).connector_list_lock),
            flags
        );
    }
    freed = llist_del_all(
        unsafe { core::ptr::addr_of_mut!((*config).connector_free_list) },
    );
    spin_unlock_irqrestore(
        unsafe { core::ptr::addr_of_mut!((*config).connector_list_lock) },
        flags,
    );
    connector = llist_entry!(freed);
    loop {
        let __v3: bool = if member_address_is_nonnull!(connector) {
            n = unsafe { llist_entry!((*connector).free_node.next) };
            true
        } else {
            false
        };
        if !__v3 {
            break;
        }
        unsafe {
            drm_mode_object_unregister(dev, core::ptr::addr_of_mut!((*connector).base))
        };
        unsafe { (*(*connector).funcs).destroy.unwrap()(connector) };
        connector = n;
    }
}

fn drm_connector_init_only(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    funcs: *const drm_connector_funcs,
    connector_type: i32,
    ddc: *mut i2c_adapter,
) -> i32 {
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*dev).mode_config)
    };
    let mut ret: i32 = 0;
    let connector_ida: *mut ida = unsafe {
        core::ptr::addr_of_mut!(drm_connector_enum_list.0[connector_type as usize].ida)
    };
    let __ret_warn_on: i32 = (drm_drv_uses_atomic_modeset(dev)
        && ((unsafe { (*funcs).atomic_destroy_state }) == None
            || (unsafe { (*funcs).atomic_duplicate_state }) == None)) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "537: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 537b - ., 3; .popsection\n# {0}",
                const 537i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_drm_connector_init_only_0,
                sym __slate_asm_string_drm_connector_init_only_1,
                const 236i32,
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
    ret = unsafe {
        __drm_mode_object_add(
            dev,
            core::ptr::addr_of_mut!((*connector).base),
            DRM_MODE_OBJECT_CONNECTOR,
            false,
            Some(drm_connector_free),
        )
    };
    if ret != 0 {
        return ret;
    }
    unsafe {
        (*connector).base.properties = core::ptr::addr_of_mut!((*connector).properties);
        (*connector).dev = dev;
        (*connector).funcs = funcs;
    }
    // connector index is used with 32bit bitmasks
    ret = ida_alloc_max(
        unsafe { core::ptr::addr_of_mut!((*config).connector_ida) },
        31u32,
        GFP_KERNEL!(),
    );
    if ret < 0 {
        unsafe {
            DRM_DEBUG_KMS__3!(
                c"Failed to allocate %s connector index: %d\n".as_ptr() as *mut u8,
                drm_connector_enum_list.0[connector_type as usize].name,
                ret
            );
        }
    } else {
        unsafe {
            (*connector).index = ret as u32;
        }
        ret = 0;
        unsafe {
            (*connector).connector_type = connector_type;
            (*connector).connector_type_id = ida_alloc_min(
                connector_ida,
                1u32,
                GFP_KERNEL!(),
            );
        }
        if (unsafe { (*connector).connector_type_id }) < 0 {
            ret = unsafe { (*connector).connector_type_id };
        } else {
            unsafe {
                (*connector).name = kasprintf(
                    GFP_KERNEL!(),
                    c"%s-%d".as_ptr() as *const u8,
                    drm_connector_enum_list.0[connector_type as usize].name,
                    (*connector).connector_type_id,
                );
            }
            if ::slate_support::opaque_is_null(unsafe { (*connector).name }) {
                ret = ENOMEM.wrapping_neg();
            } else {
                // provide ddc symlink in sysfs
                unsafe {
                    (*connector).ddc = ddc;
                }
                INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*connector).head) });
                INIT_LIST_HEAD(
                    unsafe {
                        core::ptr::addr_of_mut!((*connector).global_connector_list_entry)
                    },
                );
                INIT_LIST_HEAD(
                    unsafe { core::ptr::addr_of_mut!((*connector).probed_modes) },
                );
                INIT_LIST_HEAD(unsafe { core::ptr::addr_of_mut!((*connector).modes) });
                __mutex_init(
                    unsafe { core::ptr::addr_of_mut!((*connector).mutex) },
                    c"&connector->mutex".as_ptr() as *const u8,
                    core::ptr::addr_of_mut!(__key__282),
                );
                __mutex_init(
                    unsafe { core::ptr::addr_of_mut!((*connector).cec.mutex) },
                    c"&connector->cec.mutex".as_ptr() as *const u8,
                    core::ptr::addr_of_mut!(__key__283),
                );
                __mutex_init(
                    unsafe { core::ptr::addr_of_mut!((*connector).eld_mutex) },
                    c"&connector->eld_mutex".as_ptr() as *const u8,
                    core::ptr::addr_of_mut!(__key__284),
                );
                __mutex_init(
                    unsafe { core::ptr::addr_of_mut!((*connector).edid_override_mutex) },
                    c"&connector->edid_override_mutex".as_ptr() as *const u8,
                    core::ptr::addr_of_mut!(__key__285),
                );
                __mutex_init(
                    unsafe {
                        core::ptr::addr_of_mut!((*connector).hdmi.infoframes.lock)
                    },
                    c"&connector->hdmi.infoframes.lock".as_ptr() as *const u8,
                    core::ptr::addr_of_mut!(__key__286),
                );
                __mutex_init(
                    unsafe { core::ptr::addr_of_mut!((*connector).hdmi_audio.lock) },
                    c"&connector->hdmi_audio.lock".as_ptr() as *const u8,
                    core::ptr::addr_of_mut!(__key__287),
                );
                unsafe {
                    (*connector).edid_blob_ptr = core::ptr::null_mut::<drm_property_blob>();
                    (*connector).epoch_counter = 0;
                    (*connector).tile_blob_ptr = core::ptr::null_mut::<drm_property_blob>();
                    (*connector).status = connector_status_unknown;
                    (*connector).display_info.panel_orientation = DRM_MODE_PANEL_ORIENTATION_UNKNOWN;
                }
                drm_connector_get_cmdline_mode(connector);
                if connector_type != DRM_MODE_CONNECTOR_VIRTUAL
                    && connector_type != DRM_MODE_CONNECTOR_WRITEBACK {
                    drm_connector_attach_edid_property(connector);
                }
                unsafe {
                    drm_object_attach_property(
                        core::ptr::addr_of_mut!((*connector).base),
                        (*config).dpms_property,
                        0u64,
                    )
                };
                unsafe {
                    drm_object_attach_property(
                        core::ptr::addr_of_mut!((*connector).base),
                        (*config).link_status_property,
                        0u64,
                    )
                };
                unsafe {
                    drm_object_attach_property(
                        core::ptr::addr_of_mut!((*connector).base),
                        (*config).non_desktop_property,
                        0u64,
                    )
                };
                unsafe {
                    drm_object_attach_property(
                        core::ptr::addr_of_mut!((*connector).base),
                        (*config).tile_property,
                        0u64,
                    )
                };
                if drm_core_check_feature(dev as *const drm_device, DRIVER_ATOMIC) {
                    unsafe {
                        drm_object_attach_property(
                            core::ptr::addr_of_mut!((*connector).base),
                            (*config).prop_crtc_id,
                            0u64,
                        )
                    };
                }
                unsafe {
                    (*connector).debugfs_entry = core::ptr::null_mut::<dentry>();
                }
            }
            if ret != 0 {
                unsafe {
                    ida_free(connector_ida, (*connector).connector_type_id as u32)
                };
            }
        }
        if ret != 0 {
            unsafe {
                ida_free(
                    core::ptr::addr_of_mut!((*config).connector_ida),
                    (*connector).index,
                )
            };
        }
    }
    if ret != 0 {
        unsafe {
            drm_mode_object_unregister(dev, core::ptr::addr_of_mut!((*connector).base))
        };
    }
    ret
}

static mut __key__282: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__283: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__284: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__285: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__286: lock_class_key = unsafe { core::mem::zeroed() };

static mut __key__287: lock_class_key = unsafe { core::mem::zeroed() };

fn drm_connector_add(connector: *mut drm_connector) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*dev).mode_config)
    };
    let mut __v0: i64;
    let __ret_warn_on: i32 = (list_empty(
        unsafe { core::ptr::addr_of_mut!((*connector).head) as *const list_head },
    ) == 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!list_empty(&connector->head))".as_ptr() as *mut u8,
            )
        };
        let mut __v1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v1 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v2: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_drm_connector_add_3,
                sym __slate_asm_string_drm_connector_add_4,
                const 338i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v2 = bug;
        unsafe {
            __v1
                .unwrap()(
                __v2,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!list_empty(&connector->head))".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return;
    }
    spin_lock_irq(unsafe { core::ptr::addr_of_mut!((*config).connector_list_lock) });
    unsafe {
        list_add_tail(
            core::ptr::addr_of_mut!((*connector).head),
            core::ptr::addr_of_mut!((*config).connector_list),
        )
    };
    unsafe {
        (*config).num_connector = (*config).num_connector.wrapping_add(1);
    }
    spin_unlock_irq(unsafe { core::ptr::addr_of_mut!((*config).connector_list_lock) });
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_539: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

fn drm_connector_remove(connector: *mut drm_connector) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    // For dynamic connectors drm_connector_cleanup() can call this function
    // before the connector is registered and added to the list.
    if list_empty(
        unsafe { core::ptr::addr_of_mut!((*connector).head) as *const list_head },
    ) != 0 {
        return;
    }
    spin_lock_irq(
        unsafe { core::ptr::addr_of_mut!((*dev).mode_config.connector_list_lock) },
    );
    list_del_init(unsafe { core::ptr::addr_of_mut!((*connector).head) });
    unsafe {
        (*dev).mode_config.num_connector = (*dev).mode_config.num_connector
            .wrapping_sub(1);
    }
    spin_unlock_irq(
        unsafe { core::ptr::addr_of_mut!((*dev).mode_config.connector_list_lock) },
    );
}

fn drm_connector_init_and_add(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    funcs: *const drm_connector_funcs,
    connector_type: i32,
    ddc: *mut i2c_adapter,
) -> i32 {
    let mut ret: i32 = 0;
    ret = drm_connector_init_only(dev, connector, funcs, connector_type, ddc);
    if ret != 0 {
        return ret;
    }
    drm_connector_add(connector);
    0
}

/// drm_connector_init - Init a preallocated connector
/// @dev: DRM device
/// @connector: the connector to init
/// @funcs: callbacks for this connector
/// @connector_type: user visible type of the connector
///
/// Initialises a preallocated connector. Connectors should be
/// subclassed as part of driver connector objects.
///
/// At driver unload time the driver's &drm_connector_funcs.destroy hook
/// should call drm_connector_cleanup() and free the connector structure.
/// The connector structure should not be allocated with devm_kzalloc().
///
/// Note: consider using drmm_connector_init() instead of
/// drm_connector_init() to let the DRM managed resource infrastructure
/// take care of cleanup and deallocation.
///
/// Returns:
/// Zero on success, error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_init")]
extern "C" fn drm_connector_init(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    funcs: *const drm_connector_funcs,
    connector_type: i32,
) -> i32 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !(!::slate_support::opaque_is_null(funcs)
        && (unsafe { (*funcs).destroy }) != None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!(funcs && funcs->destroy))".as_ptr() as *mut u8,
            )
        };
        let mut __v1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v1 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v2: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_drm_connector_init_3,
                sym __slate_asm_string_drm_connector_init_4,
                const 407i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v2 = bug;
        unsafe {
            __v1
                .unwrap()(
                __v2,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!(funcs && funcs->destroy))".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    drm_connector_init_and_add(
        dev,
        connector,
        funcs,
        connector_type,
        core::ptr::null_mut::<i2c_adapter>(),
    )
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_540: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_init_541: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_connector, *const drm_connector_funcs, i32) -> i32>, *mut ()>(
        Some(drm_connector_init),
    )
};

/// drm_connector_dynamic_init - Init a preallocated dynamic connector
/// @dev: DRM device
/// @connector: the connector to init
/// @funcs: callbacks for this connector
/// @connector_type: user visible type of the connector
/// @ddc: pointer to the associated ddc adapter
///
/// Initialises a preallocated dynamic connector. Connectors should be
/// subclassed as part of driver connector objects. The connector
/// structure should not be allocated with devm_kzalloc().
///
/// Drivers should call this for dynamic connectors which can be hotplugged
/// after drm_dev_register() has been called already, e.g. DP MST connectors.
/// For all other - static - connectors, drivers should call one of the
/// drm_connector_init*()/drmm_connector_init*() functions.
///
/// After calling this function the drivers must call
/// drm_connector_dynamic_register().
///
/// To remove the connector the driver must call drm_connector_unregister()
/// followed by drm_connector_put(). Putting the last reference will call the
/// driver's &drm_connector_funcs.destroy hook, which in turn must call
/// drm_connector_cleanup() and free the connector structure.
///
/// Returns:
/// Zero on success, error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_dynamic_init")]
extern "C" fn drm_connector_dynamic_init(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    funcs: *const drm_connector_funcs,
    connector_type: i32,
    ddc: *mut i2c_adapter,
) -> i32 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !(!::slate_support::opaque_is_null(funcs)
        && (unsafe { (*funcs).destroy }) != None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!(funcs && funcs->destroy))".as_ptr() as *mut u8,
            )
        };
        let mut __v1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v1 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v2: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_drm_connector_dynamic_init_3,
                sym __slate_asm_string_drm_connector_dynamic_init_4,
                const 448i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v2 = bug;
        unsafe {
            __v1
                .unwrap()(
                __v2,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!(funcs && funcs->destroy))".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    drm_connector_init_only(dev, connector, funcs, connector_type, ddc)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_542: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_dynamic_init_543: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_connector, *const drm_connector_funcs, i32, *mut i2c_adapter) -> i32>, *mut ()>(
        Some(drm_connector_dynamic_init),
    )
};

/// drm_connector_init_with_ddc - Init a preallocated connector
/// @dev: DRM device
/// @connector: the connector to init
/// @funcs: callbacks for this connector
/// @connector_type: user visible type of the connector
/// @ddc: pointer to the associated ddc adapter
///
/// Initialises a preallocated connector. Connectors should be
/// subclassed as part of driver connector objects.
///
/// At driver unload time the driver's &drm_connector_funcs.destroy hook
/// should call drm_connector_cleanup() and free the connector structure.
/// The connector structure should not be allocated with devm_kzalloc().
///
/// Ensures that the ddc field of the connector is correctly set.
///
/// Note: consider using drmm_connector_init() instead of
/// drm_connector_init_with_ddc() to let the DRM managed resource
/// infrastructure take care of cleanup and deallocation.
///
/// Returns:
/// Zero on success, error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_init_with_ddc")]
extern "C" fn drm_connector_init_with_ddc(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    funcs: *const drm_connector_funcs,
    connector_type: i32,
    ddc: *mut i2c_adapter,
) -> i32 {
    let mut __v0: i64;
    let __ret_warn_on: i32 = !(!::slate_support::opaque_is_null(funcs)
        && (unsafe { (*funcs).destroy }) != None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!(funcs && funcs->destroy))".as_ptr() as *mut u8,
            )
        };
        let mut __v1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v1 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v2: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_drm_connector_init_with_ddc_3,
                sym __slate_asm_string_drm_connector_init_with_ddc_4,
                const 485i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v2 = bug;
        unsafe {
            __v1
                .unwrap()(
                __v2,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(!(funcs && funcs->destroy))".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    drm_connector_init_and_add(dev, connector, funcs, connector_type, ddc)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_544: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_init_with_ddc_545: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_connector, *const drm_connector_funcs, i32, *mut i2c_adapter) -> i32>, *mut ()>(
        Some(drm_connector_init_with_ddc),
    )
};

#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_cleanup_action")]
extern "C" fn drm_connector_cleanup_action(dev: *mut drm_device, ptr: *mut ()) {
    let connector: *mut drm_connector = ptr as *mut drm_connector;
    drm_connector_cleanup(connector);
}

/// drmm_connector_init - Init a preallocated connector
/// @dev: DRM device
/// @connector: the connector to init
/// @funcs: callbacks for this connector
/// @connector_type: user visible type of the connector
/// @ddc: optional pointer to the associated ddc adapter
///
/// Initialises a preallocated connector. Connectors should be
/// subclassed as part of driver connector objects.
///
/// Cleanup is automatically handled with a call to
/// drm_connector_cleanup() in a DRM-managed action.
///
/// The connector structure should be allocated with drmm_kzalloc().
///
/// The @drm_connector_funcs.destroy hook must be NULL.
///
/// Returns:
/// Zero on success, error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drmm_connector_init")]
extern "C" fn drmm_connector_init(
    dev: *mut drm_device,
    connector: *mut drm_connector,
    funcs: *const drm_connector_funcs,
    connector_type: i32,
    ddc: *mut i2c_adapter,
) -> i32 {
    let mut ret: i32 = 0;
    let mut __v0: i64;
    let __ret_warn_on: i32 = (!::slate_support::opaque_is_null(funcs)
        && (unsafe { (*funcs).destroy }) != None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = BUGFLAG_TAINT!(9i32) | 1i32 << 0i32 | 1i32 << 4i32;
        unsafe {
            __WARN_validate_printf(
                c"%s %s: [drm] %s".as_ptr() as *const u8,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(funcs && funcs->destroy)".as_ptr() as *mut u8,
            )
        };
        let mut __v1: Option<unsafe extern "C" fn(*mut bug_entry, ...)>;
        __v1 = unsafe {
            core::mem::transmute::<*const (), Option<unsafe extern "C" fn(*mut bug_entry, ...)>>(
                __SCT__WARN_trap as *const (),
            )
        };
        let mut __v2: *mut bug_entry;
        let mut bug: *mut bug_entry = core::ptr::null_mut();
        unsafe {
            core::arch::asm!(
                "lea (2f)(%rip), {0:r}\n1:\n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {1} - .\t# bug_entry::format\n\t.long {2} - .\t# bug_entry::file\n\t.word {3}\t# bug_entry::line\n\t.word {4}\t# bug_entry::flags\n\t.org 2b + {5}\n.popsection\n",
                lateout(reg) bug,
                sym __slate_asm_string_drmm_connector_init_3,
                sym __slate_asm_string_drmm_connector_init_4,
                const 529i32,
                const 2321i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        __v2 = bug;
        unsafe {
            __v1
                .unwrap()(
                __v2,
                dev_driver_string(
                    __drm_to_dev(dev as *const drm_device) as *const device,
                ),
                dev_name(__drm_to_dev(dev as *const drm_device) as *const device),
                c"drm_WARN_ON(funcs && funcs->destroy)".as_ptr() as *mut u8,
            )
        };
        unsafe {
            core::arch::asm!("", options(att_syntax));
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    ret = drm_connector_init_and_add(dev, connector, funcs, connector_type, ddc);
    if ret != 0 {
        return ret;
    }
    ret = drmm_add_action_or_reset__5!(
        dev,
        Some(drm_connector_cleanup_action),
        connector
    );
    if ret != 0 {
        return ret;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable___SCK__WARN_trap_546: *mut () = core::ptr::addr_of_mut!(__SCK__WARN_trap)
    as *mut ();

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drmm_connector_init_547: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_connector, *const drm_connector_funcs, i32, *mut i2c_adapter) -> i32>, *mut ()>(
        Some(drmm_connector_init),
    )
};

// drmm_connector_hdmi_init - Init a preallocated HDMI connector
// @dev: DRM device
// @connector: A pointer to the HDMI connector to init
// @vendor: HDMI Controller Vendor name
// @product: HDMI Controller Product name
// @funcs: callbacks for this connector
// @hdmi_funcs: HDMI-related callbacks for this connector
// @connector_type: user visible type of the connector
// @ddc: optional pointer to the associated ddc adapter
// @supported_formats: Bitmask of @drm_output_color_format listing supported output formats
// @max_bpc: Maximum bits per char the HDMI connector supports
//
// Initialises a preallocated HDMI connector. Connectors can be
// subclassed as part of driver connector objects.
//
// Cleanup is automatically handled with a call to
// drm_connector_cleanup() in a DRM-managed action.
//
// The connector structure should be allocated with drmm_kzalloc().
//
// The @drm_connector_funcs.destroy hook must be NULL.
//
// Returns:
// Zero on success, error code on failure.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drmm_connector_hdmi_init_556: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_connector, *const u8, *const u8, *const drm_connector_funcs, *const drm_connector_hdmi_funcs, i32, *mut i2c_adapter, u64, u32) -> i32>, *mut ()>(
        Some(drmm_connector_hdmi_init),
    )
};

/// drm_connector_attach_edid_property - attach edid property.
/// @connector: the connector
///
/// Some connector types like DRM_MODE_CONNECTOR_VIRTUAL do not get a
/// edid property attached by default.  This function can be used to
/// explicitly enable the edid property in these cases.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_edid_property")]
extern "C" fn drm_connector_attach_edid_property(connector: *mut drm_connector) {
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*(*connector).dev).mode_config)
    };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*config).edid_property,
            0u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_edid_property_557: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_attach_edid_property),
    )
};

/// drm_connector_attach_encoder - attach a connector to an encoder
/// @connector: connector to attach
/// @encoder: encoder to attach @connector to
///
/// This function links up a connector to an encoder. Note that the routing
/// restrictions between encoders and crtcs are exposed to userspace through the
/// possible_clones and possible_crtcs bitmasks.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_encoder")]
extern "C" fn drm_connector_attach_encoder(
    connector: *mut drm_connector,
    encoder: *mut drm_encoder,
) -> i32 {
    // In the past, drivers have attempted to model the static association
    // of connector to encoder in simple connector/encoder devices using a
    // direct assignment of connector->encoder = encoder. This connection
    // is a logical one and the responsibility of the core, so drivers are
    // expected not to mess with this.
    //
    // Note that the error return should've been enough here, but a large
    // majority of drivers ignores the return value, so add in a big WARN
    // to get people's attention.
    let mut __v0: i64;
    let __ret_warn_on: i32 = !::slate_support::opaque_is_null(
        unsafe { (*connector).encoder },
    ) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "558: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 558b - ., 3; .popsection\n# {0}",
                const 558i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_drm_connector_attach_encoder_1,
                sym __slate_asm_string_drm_connector_attach_encoder_2,
                const 693i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "559: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 559b - ., 4; .popsection\n# {0}",
                const 559i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    let __v3: u32 = drm_encoder_mask(encoder as *const drm_encoder);
    unsafe {
        (*connector).possible_encoders |= __v3;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_encoder_560: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_encoder) -> i32>, *mut ()>(
        Some(drm_connector_attach_encoder),
    )
};

/// drm_connector_has_possible_encoder - check if the connector and encoder are
/// associated with each other
/// @connector: the connector
/// @encoder: the encoder
///
/// Returns:
/// True if @encoder is one of the possible encoders for @connector.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_has_possible_encoder")]
extern "C" fn drm_connector_has_possible_encoder(
    connector: *mut drm_connector,
    encoder: *mut drm_encoder,
) -> bool {
    (unsafe { (*connector).possible_encoders })
        & drm_encoder_mask(encoder as *const drm_encoder) != 0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_has_possible_encoder_561: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_encoder) -> bool>, *mut ()>(
        Some(drm_connector_has_possible_encoder),
    )
};

fn drm_mode_remove(connector: *mut drm_connector, mode: *mut drm_display_mode) {
    list_del(unsafe { core::ptr::addr_of_mut!((*mode).head) });
    unsafe { drm_mode_destroy((*connector).dev, mode) };
}

/// drm_connector_cec_phys_addr_invalidate - invalidate CEC physical address
/// @connector: connector undergoing CEC operation
///
/// Invalidated CEC physical address set for this DRM connector.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_cec_phys_addr_invalidate")]
extern "C" fn drm_connector_cec_phys_addr_invalidate(connector: *mut drm_connector) {
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*connector).cec.mutex)) };
    if !::slate_support::opaque_is_null(unsafe { (*connector).cec.funcs })
        && (unsafe { (*(*connector).cec.funcs).phys_addr_invalidate }) != None {
        unsafe { (*(*connector).cec.funcs).phys_addr_invalidate.unwrap()(connector) };
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*connector).cec.mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_cec_phys_addr_invalidate_562: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_cec_phys_addr_invalidate),
    )
};

/// drm_connector_cec_phys_addr_set - propagate CEC physical address
/// @connector: connector undergoing CEC operation
///
/// Propagate CEC physical address from the display_info to this DRM connector.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_cec_phys_addr_set")]
extern "C" fn drm_connector_cec_phys_addr_set(connector: *mut drm_connector) {
    let mut addr: u16 = 0;
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*connector).cec.mutex)) };
    addr = unsafe { (*connector).display_info.source_physical_address };
    if !::slate_support::opaque_is_null(unsafe { (*connector).cec.funcs })
        && (unsafe { (*(*connector).cec.funcs).phys_addr_set }) != None {
        unsafe { (*(*connector).cec.funcs).phys_addr_set.unwrap()(connector, addr) };
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*connector).cec.mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_cec_phys_addr_set_563: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_cec_phys_addr_set),
    )
};

/// drm_connector_cleanup - cleans up an initialised connector
/// @connector: connector to cleanup
///
/// Cleans up the connector but doesn't free the object.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_cleanup")]
extern "C" fn drm_connector_cleanup(connector: *mut drm_connector) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut mode: *mut drm_display_mode = core::ptr::null_mut();
    let mut t: *mut drm_display_mode = core::ptr::null_mut();
    // The connector should have been removed from userspace long before
    // it is finally destroyed.
    let mut __v0: i64;
    let __ret_warn_on: i32 = ((unsafe { (*connector).registration_state })
        == DRM_CONNECTOR_REGISTERED) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "564: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 564b - ., 3; .popsection\n# {0}",
                const 564i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_drm_connector_cleanup_1,
                sym __slate_asm_string_drm_connector_cleanup_2,
                const 780i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "565: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 565b - ., 4; .popsection\n# {0}",
                const 565i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        drm_connector_unregister(connector);
    }
    unsafe { platform_device_unregister((*connector).hdmi_audio.codec_pdev) };
    if !::slate_support::opaque_is_null(unsafe { (*connector).privacy_screen }) {
        drm_privacy_screen_put(unsafe { (*connector).privacy_screen });
        unsafe {
            (*connector).privacy_screen = core::ptr::null_mut::<drm_privacy_screen>();
        }
    }
    if !::slate_support::opaque_is_null(unsafe { (*connector).tile_group }) {
        drm_mode_put_tile_group(dev, unsafe { (*connector).tile_group });
        unsafe {
            (*connector).tile_group = core::ptr::null_mut::<drm_tile_group>();
        }
    }
    mode = unsafe {
        list_first_entry__4!(core::ptr::addr_of_mut!((*connector).probed_modes))
    };
    t = list_next_entry!(mode, head);
    while (unsafe {
        list_entry_is_head!(
            mode,
            core::ptr::addr_of_mut!((*connector).probed_modes),
            head
        )
    }) == 0 {
        drm_mode_remove(connector, mode);
        mode = t;
        t = list_next_entry!(t, head);
    }
    mode = unsafe { list_first_entry__4!(core::ptr::addr_of_mut!((*connector).modes)) };
    t = list_next_entry!(mode, head);
    while (unsafe {
        list_entry_is_head!(mode, core::ptr::addr_of_mut!((*connector).modes), head)
    }) == 0 {
        drm_mode_remove(connector, mode);
        mode = t;
        t = list_next_entry!(t, head);
    }
    unsafe {
        ida_free(
            core::ptr::addr_of_mut!(drm_connector_enum_list.0[(*connector).connector_type
                as usize].ida),
            (*connector).connector_type_id as u32,
        )
    };
    unsafe {
        ida_free(
            core::ptr::addr_of_mut!((*dev).mode_config.connector_ida),
            (*connector).index,
        )
    };
    unsafe { kfree((*connector).display_info.bus_formats as *const ()) };
    unsafe { kfree((*connector).display_info.vics as *const ()) };
    unsafe {
        drm_mode_object_unregister(dev, core::ptr::addr_of_mut!((*connector).base))
    };
    unsafe { kfree((*connector).name as *const ()) };
    unsafe {
        (*connector).name = core::ptr::null_mut::<u8>();
    }
    fwnode_handle_put(unsafe { (*connector).fwnode });
    unsafe {
        (*connector).fwnode = core::ptr::null_mut::<fwnode_handle>();
    }
    drm_connector_remove(connector);
    let __ret_warn_on: i32 = (!::slate_support::opaque_is_null(
        unsafe { (*connector).state },
    ) && (unsafe { (*(*connector).funcs).atomic_destroy_state }) == None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "566: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 566b - ., 3; .popsection\n# {0}",
                const 566i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_drm_connector_cleanup_11,
                sym __slate_asm_string_drm_connector_cleanup_12,
                const 816i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "567: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 567b - ., 4; .popsection\n# {0}",
                const 567i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    if !::slate_support::opaque_is_null(unsafe { (*connector).state })
        && (unsafe { (*(*connector).funcs).atomic_destroy_state }) != None {
        unsafe {
            (*(*connector).funcs).atomic_destroy_state
                .unwrap()(connector, (*connector).state)
        };
    }
    mutex_destroy(unsafe { core::ptr::addr_of_mut!((*connector).hdmi_audio.lock) });
    mutex_destroy(unsafe { core::ptr::addr_of_mut!((*connector).hdmi.infoframes.lock) });
    mutex_destroy(unsafe { core::ptr::addr_of_mut!((*connector).mutex) });
    unsafe {
        memset(connector as *mut (), 0i32, core::mem::size_of::<drm_connector>() as u64)
    };
    if unsafe { (*dev).registered } {
        unsafe { drm_sysfs_hotplug_event(dev) };
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_cleanup_568: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_cleanup),
    )
};

/// drm_connector_register - register a connector
/// @connector: the connector to register
///
/// Register userspace interfaces for a connector. Drivers shouldn't call this
/// function. Static connectors will be registered automatically by DRM core
/// from drm_dev_register(), dynamic connectors (MST) should be registered by
/// drivers calling drm_connector_dynamic_register().
///
/// When the connector is no longer available, callers must call
/// drm_connector_unregister().
///
/// Note: Existing uses of this function in drivers should be a nop already and
/// are scheduled to be removed.
///
/// Returns:
/// Zero on success, error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_register")]
extern "C" fn drm_connector_register(connector: *mut drm_connector) -> i32 {
    let mut ret: i32 = 0;
    if !unsafe { (*(*connector).dev).registered } {
        return 0;
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*connector).mutex)) };
    '__slate_break_0: {
        if (unsafe { (*connector).registration_state }) == DRM_CONNECTOR_INITIALIZING {
            ret = unsafe { drm_sysfs_connector_add(connector) };
            if ret == 0 {
                unsafe { drm_debugfs_connector_add(connector) };
                '__slate_break_1: {
                    if (unsafe { (*(*connector).funcs).late_register }) != None {
                        ret = unsafe {
                            (*(*connector).funcs).late_register.unwrap()(connector)
                        };
                        if ret != 0 {
                            break '__slate_break_1;
                        }
                    }
                    ret = unsafe { drm_sysfs_connector_add_late(connector) };
                    if ret == 0 {
                        unsafe {
                            drm_mode_object_register(
                                (*connector).dev,
                                core::ptr::addr_of_mut!((*connector).base),
                            )
                        };
                        unsafe {
                            (*connector).registration_state = DRM_CONNECTOR_REGISTERED;
                        }
                        // Let userspace know we have a new connector
                        unsafe { drm_sysfs_connector_hotplug_event(connector) };
                        if !::slate_support::opaque_is_null(
                            unsafe { (*connector).privacy_screen },
                        ) {
                            unsafe {
                                drm_privacy_screen_register_notifier(
                                    (*connector).privacy_screen,
                                    core::ptr::addr_of_mut!((*connector).privacy_screen_notifier),
                                )
                            };
                        }
                        unsafe {
                            mutex_lock(core::ptr::addr_of_mut!(connector_list_lock))
                        };
                        list_add_tail(
                            unsafe {
                                core::ptr::addr_of_mut!((*connector).global_connector_list_entry)
                            },
                            core::ptr::addr_of_mut!(connector_list),
                        );
                        unsafe {
                            mutex_unlock(core::ptr::addr_of_mut!(connector_list_lock))
                        };
                        break '__slate_break_0;
                    }
                    if (unsafe { (*(*connector).funcs).early_unregister }) != None {
                        unsafe {
                            (*(*connector).funcs).early_unregister.unwrap()(connector)
                        };
                    }
                }
                unsafe { drm_debugfs_connector_remove(connector) };
                unsafe { drm_sysfs_connector_remove(connector) };
            }
        }
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*connector).mutex)) };
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_register_569: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_register),
    )
};

/// drm_connector_dynamic_register - register a dynamic connector
/// @connector: the connector to register
///
/// Register userspace interfaces for a connector. Only call this for connectors
/// initialized by calling drm_connector_dynamic_init(). All other connectors
/// will be registered automatically when calling drm_dev_register().
///
/// When the connector is no longer available the driver must call
/// drm_connector_unregister().
///
/// Returns:
/// Zero on success, error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_dynamic_register")]
extern "C" fn drm_connector_dynamic_register(connector: *mut drm_connector) -> i32 {
    // Was the connector inited already?
    let mut __v0: i64;
    let __ret_warn_on: i32 = !(!::slate_support::opaque_is_null(
        unsafe { (*connector).funcs },
    ) && (unsafe { (*(*connector).funcs).destroy }) != None) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "570: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 570b - ., 3; .popsection\n# {0}",
                const 570i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_drm_connector_dynamic_register_1,
                sym __slate_asm_string_drm_connector_dynamic_register_2,
                const 922i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "571: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 571b - ., 4; .popsection\n# {0}",
                const 571i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    drm_connector_add(connector);
    drm_connector_register(connector)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_dynamic_register_572: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_dynamic_register),
    )
};

/// drm_connector_unregister - unregister a connector
/// @connector: the connector to unregister
///
/// Unregister userspace interfaces for a connector. Drivers should call this
/// for dynamic connectors (MST) only, which were registered explicitly by
/// calling drm_connector_dynamic_register(). All other - static - connectors
/// will be unregistered automatically by DRM core and drivers shouldn't call
/// this function for those.
///
/// Note: Existing uses of this function in drivers for static connectors
/// should be a nop already and are scheduled to be removed.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_unregister")]
extern "C" fn drm_connector_unregister(connector: *mut drm_connector) {
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*connector).mutex)) };
    if (unsafe { (*connector).registration_state }) != DRM_CONNECTOR_REGISTERED {
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*connector).mutex)) };
        return;
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(connector_list_lock)) };
    list_del_init(
        unsafe { core::ptr::addr_of_mut!((*connector).global_connector_list_entry) },
    );
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(connector_list_lock)) };
    if !::slate_support::opaque_is_null(unsafe { (*connector).privacy_screen }) {
        unsafe {
            drm_privacy_screen_unregister_notifier(
                (*connector).privacy_screen,
                core::ptr::addr_of_mut!((*connector).privacy_screen_notifier),
            )
        };
    }
    unsafe { drm_sysfs_connector_remove_early(connector) };
    if (unsafe { (*(*connector).funcs).early_unregister }) != None {
        unsafe { (*(*connector).funcs).early_unregister.unwrap()(connector) };
    }
    unsafe { drm_debugfs_connector_remove(connector) };
    unsafe { drm_sysfs_connector_remove(connector) };
    unsafe {
        (*connector).registration_state = DRM_CONNECTOR_UNREGISTERED;
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*connector).mutex)) };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_unregister_573: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_unregister),
    )
};

#[unsafe(no_mangle)]
extern "C" fn drm_connector_unregister_all(dev: *mut drm_device) {
    let mut connector: *mut drm_connector = core::ptr::null_mut();
    let mut conn_iter: drm_connector_list_iter = drm_connector_list_iter::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(conn_iter) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    drm_connector_list_iter_begin(dev, core::ptr::addr_of_mut!(conn_iter));
    loop {
        let __v0: *mut drm_connector = drm_connector_list_iter_next(
            core::ptr::addr_of_mut!(conn_iter),
        );
        connector = __v0;
        if ::slate_support::opaque_is_null(__v0) {
            break;
        }
        drm_connector_unregister(connector);
    }
    drm_connector_list_iter_end(core::ptr::addr_of_mut!(conn_iter));
}

#[unsafe(no_mangle)]
extern "C" fn drm_connector_register_all(dev: *mut drm_device) -> i32 {
    let mut connector: *mut drm_connector = core::ptr::null_mut();
    let mut conn_iter: drm_connector_list_iter = drm_connector_list_iter::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(conn_iter) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut ret: i32 = 0;
    drm_connector_list_iter_begin(dev, core::ptr::addr_of_mut!(conn_iter));
    loop {
        let __v1: *mut drm_connector = drm_connector_list_iter_next(
            core::ptr::addr_of_mut!(conn_iter),
        );
        connector = __v1;
        if ::slate_support::opaque_is_null(__v1) {
            break;
        }
        ret = drm_connector_register(connector);
        if ret != 0 {
            break;
        }
    }
    drm_connector_list_iter_end(core::ptr::addr_of_mut!(conn_iter));
    if ret != 0 {
        drm_connector_unregister_all(dev);
    }
    ret
}

/// drm_get_connector_status_name - return a string for connector status
/// @status: connector status to compute name of
///
/// In contrast to the other drm_get_*_name functions this one here returns a
/// const pointer and hence is threadsafe.
///
/// Returns: connector status string
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_get_connector_status_name")]
extern "C" fn drm_get_connector_status_name(status: u32) -> *const u8 {
    if status == connector_status_connected {
        return c"connected".as_ptr() as *const u8;
    } else {
        if status == connector_status_disconnected {
            return c"disconnected".as_ptr() as *const u8;
        } else {
            return c"unknown".as_ptr() as *const u8;
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_get_connector_status_name_574: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *const u8>, *mut ()>(
        Some(drm_get_connector_status_name),
    )
};

/// drm_get_connector_force_name - return a string for connector force
/// @force: connector force to get name of
///
/// Returns: const pointer to name.
#[unsafe(no_mangle)]
extern "C" fn drm_get_connector_force_name(force: u32) -> *const u8 {
    match force {
        DRM_FORCE_UNSPECIFIED => {
            return c"unspecified".as_ptr() as *const u8;
        }
        DRM_FORCE_OFF => {
            return c"off".as_ptr() as *const u8;
        }
        DRM_FORCE_ON => {
            return c"on".as_ptr() as *const u8;
        }
        DRM_FORCE_ON_DIGITAL => {
            return c"digital".as_ptr() as *const u8;
        }
        _ => {
            return c"unknown".as_ptr() as *const u8;
        }
    }
    unsafe { core::mem::zeroed() }
}

/// drm_connector_list_iter_begin - initialize a connector_list iterator
/// @dev: DRM device
/// @iter: connector_list iterator
///
/// Sets @iter up to walk the &drm_mode_config.connector_list of @dev. @iter
/// must always be cleaned up again by calling drm_connector_list_iter_end().
/// Iteration itself happens using drm_connector_list_iter_next() or
/// drm_for_each_connector_iter().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_list_iter_begin")]
extern "C" fn drm_connector_list_iter_begin(
    dev: *mut drm_device,
    iter: *mut drm_connector_list_iter,
) {
    unsafe {
        (*iter).dev = dev;
        (*iter).conn = core::ptr::null_mut::<drm_connector>();
    }
    lock_acquire_shared_recursive!();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_list_iter_begin_575: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_connector_list_iter)>, *mut ()>(
        Some(drm_connector_list_iter_begin),
    )
};

/// Extra-safe connector put function that works in any context. Should only be
/// used from the connector_iter functions, where we never really expect to
/// actually release the connector when dropping our final reference.
fn __drm_connector_put_safe(conn: *mut drm_connector) {
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*(*conn).dev).mode_config)
    };
    unsafe {
        lockdep_assert_held!(core::ptr::addr_of_mut!((*config).connector_list_lock));
    }
    if !refcount_dec_and_test(
        unsafe { core::ptr::addr_of_mut!((*conn).base.refcount.refcount) },
    ) {
        return;
    }
    unsafe {
        llist_add(
            core::ptr::addr_of_mut!((*conn).free_node),
            core::ptr::addr_of_mut!((*config).connector_free_list),
        )
    };
    schedule_work(unsafe { core::ptr::addr_of_mut!((*config).connector_free_work) });
}

/// drm_connector_list_iter_next - return next connector
/// @iter: connector_list iterator
///
/// Returns: the next connector for @iter, or NULL when the list walk has
/// completed.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_list_iter_next")]
extern "C" fn drm_connector_list_iter_next(
    iter: *mut drm_connector_list_iter,
) -> *mut drm_connector {
    let old_conn: *mut drm_connector = unsafe { (*iter).conn };
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*(*iter).dev).mode_config)
    };
    let mut lhead: *mut list_head = core::ptr::null_mut();
    let mut flags: u64 = 0;
    unsafe {
        spin_lock_irqsave!(
            core::ptr::addr_of_mut!((*config).connector_list_lock),
            flags
        );
    }
    lhead = unsafe {
        if !::slate_support::opaque_is_null(old_conn) {
            core::ptr::addr_of_mut!((*old_conn).head)
        } else {
            core::ptr::addr_of_mut!((*config).connector_list)
        }
    };
    loop {
        if unsafe {
            (*lhead).next == core::ptr::addr_of_mut!((*config).connector_list)
        } {
            unsafe {
                (*iter).conn = core::ptr::null_mut::<drm_connector>();
            }
            break;
        }
        lhead = unsafe { (*lhead).next };
        unsafe {
            (*iter).conn = list_entry__7!(lhead, drm_connector);
        }
        // loop until it's not a zombie connector
        if kref_get_unless_zero(
            unsafe { core::ptr::addr_of_mut!((*(*iter).conn).base.refcount) },
        ) != 0 {
            break;
        }
    }
    if !::slate_support::opaque_is_null(old_conn) {
        __drm_connector_put_safe(old_conn);
    }
    spin_unlock_irqrestore(
        unsafe { core::ptr::addr_of_mut!((*config).connector_list_lock) },
        flags,
    );
    unsafe { (*iter).conn }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_list_iter_next_576: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector_list_iter) -> *mut drm_connector>, *mut ()>(
        Some(drm_connector_list_iter_next),
    )
};

/// drm_connector_list_iter_end - tear down a connector_list iterator
/// @iter: connector_list iterator
///
/// Tears down @iter and releases any resources (like &drm_connector references)
/// acquired while walking the list. This must always be called, both when the
/// iteration completes fully or when it was aborted without walking the entire
/// list.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_list_iter_end")]
extern "C" fn drm_connector_list_iter_end(iter: *mut drm_connector_list_iter) {
    let config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*(*iter).dev).mode_config)
    };
    let mut flags: u64 = 0;
    unsafe {
        (*iter).dev = core::ptr::null_mut::<drm_device>();
    }
    if !::slate_support::opaque_is_null(unsafe { (*iter).conn }) {
        unsafe {
            spin_lock_irqsave!(
                core::ptr::addr_of_mut!((*config).connector_list_lock),
                flags
            );
        }
        __drm_connector_put_safe(unsafe { (*iter).conn });
        spin_unlock_irqrestore(
            unsafe { core::ptr::addr_of_mut!((*config).connector_list_lock) },
            flags,
        );
    }
    lock_release!();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_list_iter_end_577: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector_list_iter)>, *mut ()>(
        Some(drm_connector_list_iter_end),
    )
};

static drm_subpixel_enum_list: __SlateAlign16<[drm_prop_enum_list; 6]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: SubPixelUnknown as i32,
            name: c"Unknown".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: SubPixelHorizontalRGB as i32,
            name: c"Horizontal RGB".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: SubPixelHorizontalBGR as i32,
            name: c"Horizontal BGR".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: SubPixelVerticalRGB as i32,
            name: c"Vertical RGB".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: SubPixelVerticalBGR as i32,
            name: c"Vertical BGR".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: SubPixelNone as i32,
            name: c"None".as_ptr() as *const u8,
        },
    ],
);

/// drm_get_subpixel_order_name - return a string for a given subpixel enum
/// @order: enum of subpixel_order
///
/// Note you could abuse this and return something out of bounds, but that
/// would be a caller error.  No unscrubbed user data should make it here.
///
/// Returns: string describing an enumerated subpixel property
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_get_subpixel_order_name")]
extern "C" fn drm_get_subpixel_order_name(order: u32) -> *const u8 {
    drm_subpixel_enum_list.0[order as usize].name
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_get_subpixel_order_name_578: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *const u8>, *mut ()>(
        Some(drm_get_subpixel_order_name),
    )
};

static drm_dpms_enum_list: __SlateAlign16<[drm_prop_enum_list; 4]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: 0i32,
            name: c"On".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 1i32,
            name: c"Standby".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 2i32,
            name: c"Suspend".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 3i32,
            name: c"Off".as_ptr() as *const u8,
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_dpms_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__42!() {
        if drm_dpms_enum_list.0[i as usize].r#type == val {
            return drm_dpms_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

static drm_link_status_enum_list: __SlateAlign16<[drm_prop_enum_list; 2]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: 0i32,
            name: c"Good".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 1i32,
            name: c"Bad".as_ptr() as *const u8,
        },
    ],
);

static drm_panel_type_enum_list: __SlateAlign16<[drm_prop_enum_list; 3]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: 0i32,
            name: c"unknown".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 1i32,
            name: c"OLED".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 2i32,
            name: c"LCD".as_ptr() as *const u8,
        },
    ],
);

/// drm_display_info_set_bus_formats - set the supported bus formats
/// @info: display info to store bus formats in
/// @formats: array containing the supported bus formats
/// @num_formats: the number of entries in the fmts array
///
/// Store the supported bus formats in display info structure.
/// See MEDIA_BUS_FMT_* definitions in include/uapi/linux/media-bus-format.h for
/// a full list of available formats.
///
/// Returns:
/// 0 on success or a negative error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_display_info_set_bus_formats")]
extern "C" fn drm_display_info_set_bus_formats(
    info: *mut drm_display_info,
    formats: *const u32,
    num_formats: u32,
) -> i32 {
    let mut fmts: *mut u32 = core::ptr::null_mut::<u32>();
    if ::slate_support::opaque_is_null(formats) && num_formats != 0 {
        return EINVAL.wrapping_neg();
    }
    if !::slate_support::opaque_is_null(formats) && num_formats != 0 {
        let mut __v0: *mut ();
        let mut __v1: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = unsafe {
                kmemdup_noprof(
                    formats as *const (),
                    (core::mem::size_of::<u32>() as u64)
                        .wrapping_mul(num_formats as u64),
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
                    formats as *const (),
                    (core::mem::size_of::<u32>() as u64)
                        .wrapping_mul(num_formats as u64),
                    ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                        | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                )
            };
        }
        __v1 = _res;
        __v0 = __v1;
        fmts = __v0 as *mut u32;
        if ::slate_support::opaque_is_null(fmts) {
            return ENOMEM.wrapping_neg();
        }
    }
    unsafe { kfree((*info).bus_formats as *const ()) };
    unsafe {
        (*info).bus_formats = fmts as *const u32;
        (*info).num_bus_formats = num_formats;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_display_info_set_bus_formats_579: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_display_info, *const u32, u32) -> i32>, *mut ()>(
        Some(drm_display_info_set_bus_formats),
    )
};

// Optional connector properties.
static drm_scaling_mode_enum_list: __SlateAlign16<[drm_prop_enum_list; 4]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t0.r#type = 0i32;
            __t0.name = c"None".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t1.r#type = 1i32;
            __t1.name = c"Full".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t2.r#type = 2i32;
            __t2.name = c"Center".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t3.r#type = 3i32;
            __t3.name = c"Full aspect".as_ptr() as *const u8;
            __t3
        },
    ],
);

static drm_aspect_ratio_enum_list: __SlateAlign16<[drm_prop_enum_list; 3]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: 0i32,
            name: c"Automatic".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 1i32,
            name: c"4:3".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 2i32,
            name: c"16:9".as_ptr() as *const u8,
        },
    ],
);

static drm_content_type_enum_list: __SlateAlign16<[drm_prop_enum_list; 5]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: 0i32,
            name: c"No Data".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 1i32,
            name: c"Graphics".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 2i32,
            name: c"Photo".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 3i32,
            name: c"Cinema".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: 4i32,
            name: c"Game".as_ptr() as *const u8,
        },
    ],
);

static drm_panel_orientation_enum_list: __SlateAlign16<[drm_prop_enum_list; 4]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_MODE_PANEL_ORIENTATION_NORMAL,
            name: c"Normal".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_PANEL_ORIENTATION_BOTTOM_UP,
            name: c"Upside Down".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_PANEL_ORIENTATION_LEFT_UP,
            name: c"Left Side Up".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_PANEL_ORIENTATION_RIGHT_UP,
            name: c"Right Side Up".as_ptr() as *const u8,
        },
    ],
);

/// DVI-I and TV-out
/// DVI-I
/// DVI-I
static drm_dvi_i_select_enum_list: __SlateAlign16<[drm_prop_enum_list; 3]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Automatic as i32,
            name: c"Automatic".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_DVID as i32,
            name: c"DVI-D".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_DVIA as i32,
            name: c"DVI-A".as_ptr() as *const u8,
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_dvi_i_select_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__55!() {
        if drm_dvi_i_select_enum_list.0[i as usize].r#type == val {
            return drm_dvi_i_select_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

/// DVI-I, TV-out and DP
/// DVI-I
/// DVI-I
static drm_dvi_i_subconnector_enum_list: __SlateAlign16<[drm_prop_enum_list; 3]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Unknown as i32,
            name: c"Unknown".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_DVID as i32,
            name: c"DVI-D".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_DVIA as i32,
            name: c"DVI-A".as_ptr() as *const u8,
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_dvi_i_subconnector_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__35!() {
        if drm_dvi_i_subconnector_enum_list.0[i as usize].r#type == val {
            return drm_dvi_i_subconnector_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

static drm_tv_mode_enum_list: __SlateAlign16<[drm_prop_enum_list; 8]> = __SlateAlign16(
    [
        {
            let mut __t0: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t0.r#type = DRM_MODE_TV_MODE_NTSC as i32;
            __t0.name = c"NTSC".as_ptr() as *const u8;
            __t0
        },
        {
            let mut __t1: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t1.r#type = DRM_MODE_TV_MODE_NTSC_443 as i32;
            __t1.name = c"NTSC-443".as_ptr() as *const u8;
            __t1
        },
        {
            let mut __t2: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t2.r#type = DRM_MODE_TV_MODE_NTSC_J as i32;
            __t2.name = c"NTSC-J".as_ptr() as *const u8;
            __t2
        },
        {
            let mut __t3: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t3.r#type = DRM_MODE_TV_MODE_PAL as i32;
            __t3.name = c"PAL".as_ptr() as *const u8;
            __t3
        },
        {
            let mut __t4: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t4.r#type = DRM_MODE_TV_MODE_PAL_M as i32;
            __t4.name = c"PAL-M".as_ptr() as *const u8;
            __t4
        },
        {
            let mut __t5: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t5.r#type = DRM_MODE_TV_MODE_PAL_N as i32;
            __t5.name = c"PAL-N".as_ptr() as *const u8;
            __t5
        },
        {
            let mut __t6: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t6.r#type = DRM_MODE_TV_MODE_SECAM as i32;
            __t6.name = c"SECAM".as_ptr() as *const u8;
            __t6
        },
        {
            let mut __t7: drm_prop_enum_list = unsafe { core::mem::zeroed() };
            __t7.r#type = DRM_MODE_TV_MODE_MONOCHROME as i32;
            __t7.name = c"Mono".as_ptr() as *const u8;
            __t7
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_tv_mode_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__44!() {
        if drm_tv_mode_enum_list.0[i as usize].r#type == val {
            return drm_tv_mode_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

/// drm_get_tv_mode_from_name - Translates a TV mode name into its enum value
/// @name: TV Mode name we want to convert
/// @len: Length of @name
///
/// Translates @name into an enum drm_connector_tv_mode.
///
/// Returns: the enum value on success, a negative errno otherwise.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_get_tv_mode_from_name")]
extern "C" fn drm_get_tv_mode_from_name(name: *const u8, len: u64) -> i32 {
    let mut i: u32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__9!() {
        let item: *const drm_prop_enum_list = (core::ptr::addr_of!(drm_tv_mode_enum_list.0)
                as *const drm_prop_enum_list)
            .wrapping_offset(i as isize);
        if (unsafe { strlen((*item).name) }) == len
            && (unsafe { strncmp((*item).name, name, len) }) == 0 {
            return unsafe { (*item).r#type };
        }
        i = i.wrapping_add(1);
    }
    EINVAL.wrapping_neg()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_get_tv_mode_from_name_580: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const u8, u64) -> i32>, *mut ()>(
        Some(drm_get_tv_mode_from_name),
    )
};

/// DVI-I and TV-out
/// TV-out
/// TV-out
/// TV-out
/// TV-out
static drm_tv_select_enum_list: __SlateAlign16<[drm_prop_enum_list; 5]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Automatic as i32,
            name: c"Automatic".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Composite as i32,
            name: c"Composite".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_SVIDEO as i32,
            name: c"SVIDEO".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Component as i32,
            name: c"Component".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_SCART as i32,
            name: c"SCART".as_ptr() as *const u8,
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_tv_select_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__45!() {
        if drm_tv_select_enum_list.0[i as usize].r#type == val {
            return drm_tv_select_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

/// DVI-I, TV-out and DP
/// TV-out
/// TV-out
/// TV-out
/// TV-out
static drm_tv_subconnector_enum_list: __SlateAlign16<[drm_prop_enum_list; 5]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Unknown as i32,
            name: c"Unknown".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Composite as i32,
            name: c"Composite".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_SVIDEO as i32,
            name: c"SVIDEO".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Component as i32,
            name: c"Component".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_SCART as i32,
            name: c"SCART".as_ptr() as *const u8,
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_tv_subconnector_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__10!() {
        if drm_tv_subconnector_enum_list.0[i as usize].r#type == val {
            return drm_tv_subconnector_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

/// DVI-I, TV-out and DP
/// DP
/// DP
/// DP
/// DP
/// DP
/// DP
static drm_dp_subconnector_enum_list: __SlateAlign16<[drm_prop_enum_list; 7]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Unknown as i32,
            name: c"Unknown".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_VGA as i32,
            name: c"VGA".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_DVID as i32,
            name: c"DVI-D".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_HDMIA as i32,
            name: c"HDMI".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_DisplayPort as i32,
            name: c"DP".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Wireless as i32,
            name: c"Wireless".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_MODE_SUBCONNECTOR_Native as i32,
            name: c"Native".as_ptr() as *const u8,
        },
    ],
);

#[unsafe(no_mangle)]
extern "C" fn drm_get_dp_subconnector_name(val: i32) -> *const u8 {
    let mut i: i32 = 0;
    i = 0;
    while (i as u64) < ARRAY_SIZE__29!() {
        if drm_dp_subconnector_enum_list.0[i as usize].r#type == val {
            return drm_dp_subconnector_enum_list.0[i as usize].name;
        }
        i = i.wrapping_add(1);
    }
    c"(unknown)".as_ptr() as *const u8
}

/// For Default case, driver will set the colorspace
/// Standard Definition Colorimetry based on CEA 861
/// Standard Definition Colorimetry based on IEC 61966-2-4
/// High Definition Colorimetry based on IEC 61966-2-4
/// Colorimetry based on IEC 61966-2-1/Amendment 1
/// Colorimetry based on IEC 61966-2-5 [33]
/// Colorimetry based on IEC 61966-2-5
/// Colorimetry based on ITU-R BT.2020
/// Colorimetry based on ITU-R BT.2020
/// Colorimetry based on ITU-R BT.2020
/// Added as part of Additional Colorimetry Extension in 861.G
/// Colorimetry based on scRGB (IEC 61966-2-2)
static colorspace_names: __SlateAlign16<[*const u8; 16]> = __SlateAlign16(
    [
        c"Default".as_ptr() as *const u8,
        c"SMPTE_170M_YCC".as_ptr() as *const u8,
        c"BT709_YCC".as_ptr() as *const u8,
        c"XVYCC_601".as_ptr() as *const u8,
        c"XVYCC_709".as_ptr() as *const u8,
        c"SYCC_601".as_ptr() as *const u8,
        c"opYCC_601".as_ptr() as *const u8,
        c"opRGB".as_ptr() as *const u8,
        c"BT2020_CYCC".as_ptr() as *const u8,
        c"BT2020_RGB".as_ptr() as *const u8,
        c"BT2020_YCC".as_ptr() as *const u8,
        c"DCI-P3_RGB_D65".as_ptr() as *const u8,
        c"DCI-P3_RGB_Theater".as_ptr() as *const u8,
        c"RGB_WIDE_FIXED".as_ptr() as *const u8,
        c"RGB_WIDE_FLOAT".as_ptr() as *const u8,
        c"BT601_YCC".as_ptr() as *const u8,
    ],
);

/// drm_get_colorspace_name - return a string for color encoding
/// @colorspace: color space to compute name of
///
/// In contrast to the other drm_get_*_name functions this one here returns a
/// const pointer and hence is threadsafe.
#[unsafe(no_mangle)]
extern "C" fn drm_get_colorspace_name(colorspace: u32) -> *const u8 {
    if (colorspace as u64) < ARRAY_SIZE__2!()
        && !::slate_support::opaque_is_null(colorspace_names.0[colorspace as usize]) {
        return colorspace_names.0[colorspace as usize];
    } else {
        return c"(null)".as_ptr() as *const u8;
    }
}

static hdmi_colorspaces: u32 = (1u64 << (DRM_MODE_COLORIMETRY_SMPTE_170M_YCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT709_YCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_XVYCC_601 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_XVYCC_709 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_SYCC_601 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_OPYCC_601 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_OPRGB as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT2020_CYCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT2020_RGB as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT2020_YCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_DCI_P3_RGB_D65 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_DCI_P3_RGB_THEATER as i32)) as u32;

static hdmi_colorformats: u32 = (1u64 << (DRM_OUTPUT_COLOR_FORMAT_RGB444 as i32)
    | 1u64 << (DRM_OUTPUT_COLOR_FORMAT_YCBCR444 as i32)
    | 1u64 << (DRM_OUTPUT_COLOR_FORMAT_YCBCR422 as i32)
    | 1u64 << (DRM_OUTPUT_COLOR_FORMAT_YCBCR420 as i32)) as u32;

static dp_colorformats: u32 = (1u64 << (DRM_OUTPUT_COLOR_FORMAT_RGB444 as i32)
    | 1u64 << (DRM_OUTPUT_COLOR_FORMAT_YCBCR444 as i32)
    | 1u64 << (DRM_OUTPUT_COLOR_FORMAT_YCBCR422 as i32)
    | 1u64 << (DRM_OUTPUT_COLOR_FORMAT_YCBCR420 as i32)) as u32;

/// As per DP 1.4a spec, 2.2.5.7.5 VSC SDP Payload for Pixel Encoding/Colorimetry
/// Format Table 2-120
static dp_colorspaces: u32 = (1u64 << (DRM_MODE_COLORIMETRY_RGB_WIDE_FIXED as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_RGB_WIDE_FLOAT as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_OPRGB as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_DCI_P3_RGB_D65 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT2020_RGB as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT601_YCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT709_YCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_XVYCC_601 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_XVYCC_709 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_SYCC_601 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_OPYCC_601 as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT2020_CYCC as i32)
    | 1u64 << (DRM_MODE_COLORIMETRY_BT2020_YCC as i32)) as u32;

static broadcast_rgb_names: __SlateAlign16<[drm_prop_enum_list; 3]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: DRM_HDMI_BROADCAST_RGB_AUTO as i32,
            name: c"Automatic".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_HDMI_BROADCAST_RGB_FULL as i32,
            name: c"Full".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: DRM_HDMI_BROADCAST_RGB_LIMITED as i32,
            name: c"Limited 16:235".as_ptr() as *const u8,
        },
    ],
);

/// drm_hdmi_connector_get_broadcast_rgb_name - Return a string for HDMI connector RGB broadcast selection
/// @broadcast_rgb: Broadcast RGB selection to compute name of
///
/// Returns: the name of the Broadcast RGB selection, or NULL if the type
/// is not valid.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_hdmi_connector_get_broadcast_rgb_name")]
extern "C" fn drm_hdmi_connector_get_broadcast_rgb_name(
    broadcast_rgb: u32,
) -> *const u8 {
    if (broadcast_rgb as u64) >= ARRAY_SIZE__13!() {
        return core::ptr::null::<u8>();
    }
    broadcast_rgb_names.0[broadcast_rgb as usize].name
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_hdmi_connector_get_broadcast_rgb_name_581: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *const u8>, *mut ()>(
        Some(drm_hdmi_connector_get_broadcast_rgb_name),
    )
};

static output_format_str: __SlateAlign16<[*const u8; 4]> = __SlateAlign16(
    [
        c"RGB".as_ptr() as *const u8,
        c"YUV 4:4:4".as_ptr() as *const u8,
        c"YUV 4:2:2".as_ptr() as *const u8,
        c"YUV 4:2:0".as_ptr() as *const u8,
    ],
);

/// drm_hdmi_connector_get_output_format_name() - Return a string for HDMI connector output format
/// @fmt: Output format to compute name of
///
/// Returns: the name of the output format, or NULL if the type is not
/// valid.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_hdmi_connector_get_output_format_name")]
extern "C" fn drm_hdmi_connector_get_output_format_name(fmt: u32) -> *const u8 {
    if (fmt as u64) >= ARRAY_SIZE__21!() {
        return core::ptr::null::<u8>();
    }
    output_format_str.0[fmt as usize]
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_hdmi_connector_get_output_format_name_582: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(u32) -> *const u8>, *mut ()>(
        Some(drm_hdmi_connector_get_output_format_name),
    )
};

// DOC: standard connector properties
//
// DRM connectors have a few standardized properties:
//
// EDID:
// 	Blob property which contains the current EDID read from the sink. This
// 	is useful to parse sink identification information like vendor, model
// 	and serial. Drivers should update this property by calling
// 	drm_connector_update_edid_property(), usually after having parsed
// 	the EDID using drm_add_edid_modes(). Userspace cannot change this
// 	property.
//
// 	User-space should not parse the EDID to obtain information exposed via
// 	other KMS properties (because the kernel might apply limits, quirks or
// 	fixups to the EDID). For instance, user-space should not try to parse
// 	mode lists from the EDID.
// DPMS:
// 	Legacy property for setting the power state of the connector. For atomic
// 	drivers this is only provided for backwards compatibility with existing
// 	drivers, it remaps to controlling the "ACTIVE" property on the CRTC the
// 	connector is linked to. Drivers should never set this property directly,
// 	it is handled by the DRM core by calling the &drm_connector_funcs.dpms
// 	callback. For atomic drivers the remapping to the "ACTIVE" property is
// 	implemented in the DRM core.
//
// 	On atomic drivers any DPMS setproperty ioctl where the value does not
// 	change is completely skipped, otherwise a full atomic commit will occur.
// 	On legacy drivers the exact behavior is driver specific.
//
// 	Note that this property cannot be set through the MODE_ATOMIC ioctl,
// 	userspace must use "ACTIVE" on the CRTC instead.
//
// 	WARNING:
//
// 	For userspace also running on legacy drivers the "DPMS" semantics are a
// 	lot more complicated. First, userspace cannot rely on the "DPMS" value
// 	returned by the GETCONNECTOR actually reflecting reality, because many
// 	drivers fail to update it. For atomic drivers this is taken care of in
// 	drm_atomic_helper_update_legacy_modeset_state().
//
// 	The second issue is that the DPMS state is only well-defined when the
// 	connector is connected to a CRTC. In atomic the DRM core enforces that
// 	"ACTIVE" is off in such a case, no such checks exists for "DPMS".
//
// 	Finally, when enabling an output using the legacy SETCONFIG ioctl then
// 	"DPMS" is forced to ON. But see above, that might not be reflected in
// 	the software value on legacy drivers.
//
// 	Summarizing: Only set "DPMS" when the connector is known to be enabled,
// 	assume that a successful SETCONFIG call also sets "DPMS" to on, and
// 	never read back the value of "DPMS" because it can be incorrect.
// panel_type:
// 	Immutable enum property to indicate the type of connected panel.
// 	Possible values are "unknown" (default), "OLED", and "LCD".
// PATH:
// 	Connector path property to identify how this sink is physically
// 	connected. Used by DP MST. This should be set by calling
// 	drm_connector_set_path_property(), in the case of DP MST with the
// 	path property the MST manager created. Userspace cannot change this
// 	property.
//
// 	In the case of DP MST, the property has the format
// 	``mst:<parent>-<ports>`` where ``<parent>`` is the KMS object ID of the
// 	parent connector and ``<ports>`` is a hyphen-separated list of DP MST
// 	port numbers. Note, KMS object IDs are not guaranteed to be stable
// 	across reboots.
// TILE:
// 	Connector tile group property to indicate how a set of DRM connector
// 	compose together into one logical screen. This is used by both high-res
// 	external screens (often only using a single cable, but exposing multiple
// 	DP MST sinks), or high-res integrated panels (like dual-link DSI) which
// 	are not gen-locked. Note that for tiled panels which are genlocked, like
// 	dual-link LVDS or dual-link DSI, the driver should try to not expose the
// 	tiling and virtualise both &drm_crtc and &drm_plane if needed. Drivers
// 	should update this value using drm_connector_set_tile_property().
// 	Userspace cannot change this property.
// link-status:
//      Connector link-status property to indicate the status of link. The
//      default value of link-status is "GOOD". If something fails during or
//      after modeset, the kernel driver may set this to "BAD" and issue a
//      hotplug uevent. Drivers should update this value using
//      drm_connector_set_link_status_property().
//
//      When user-space receives the hotplug uevent and detects a "BAD"
//      link-status, the sink doesn't receive pixels anymore (e.g. the screen
//      becomes completely black). The list of available modes may have
//      changed. User-space is expected to pick a new mode if the current one
//      has disappeared and perform a new modeset with link-status set to
//      "GOOD" to re-enable the connector.
//
//      If multiple connectors share the same CRTC and one of them gets a "BAD"
//      link-status, the other are unaffected (ie. the sinks still continue to
//      receive pixels).
//
//      When user-space performs an atomic commit on a connector with a "BAD"
//      link-status without resetting the property to "GOOD", the sink may
//      still not receive pixels. When user-space performs an atomic commit
//      which resets the link-status property to "GOOD" without the
//      ALLOW_MODESET flag set, it might fail because a modeset is required.
//
//      User-space can only change link-status to "GOOD", changing it to "BAD"
//      is a no-op.
//
//      For backwards compatibility with non-atomic userspace the kernel
//      tries to automatically set the link-status back to "GOOD" in the
//      SETCRTC IOCTL. This might fail if the mode is no longer valid, similar
//      to how it might fail if a different screen has been connected in the
//      interim.
// non_desktop:
// 	Indicates the output should be ignored for purposes of displaying a
// 	standard desktop environment or console. This is most likely because
// 	the output device is not rectilinear.
// Content Protection:
// 	This property is used by userspace to request the kernel protect future
// 	content communicated over the link. When requested, kernel will apply
// 	the appropriate means of protection (most often HDCP), and use the
// 	property to tell userspace the protection is active.
//
// 	Drivers can set this up by calling
// 	drm_connector_attach_content_protection_property() on initialization.
//
// 	The value of this property can be one of the following:
//
// 	DRM_MODE_CONTENT_PROTECTION_UNDESIRED = 0
// 		The link is not protected, content is transmitted in the clear.
// 	DRM_MODE_CONTENT_PROTECTION_DESIRED = 1
// 		Userspace has requested content protection, but the link is not
// 		currently protected. When in this state, kernel should enable
// 		Content Protection as soon as possible.
// 	DRM_MODE_CONTENT_PROTECTION_ENABLED = 2
// 		Userspace has requested content protection, and the link is
// 		protected. Only the driver can set the property to this value.
// 		If userspace attempts to set to ENABLED, kernel will return
// 		-EINVAL.
//
// 	A few guidelines:
//
// 	- DESIRED state should be preserved until userspace de-asserts it by
// 	  setting the property to UNDESIRED. This means ENABLED should only
// 	  transition to UNDESIRED when the user explicitly requests it.
// 	- If the state is DESIRED, kernel should attempt to re-authenticate the
// 	  link whenever possible. This includes across disable/enable, dpms,
// 	  hotplug, downstream device changes, link status failures, etc..
// 	- Kernel sends uevent with the connector id and property id through
// 	  @drm_hdcp_update_content_protection, upon below kernel triggered
// 	  scenarios:
//
// 		- DESIRED -> ENABLED (authentication success)
// 		- ENABLED -> DESIRED (termination of authentication)
// 	- Please note no uevents for userspace triggered property state changes,
// 	  which can't fail such as
//
// 		- DESIRED/ENABLED -> UNDESIRED
// 		- UNDESIRED -> DESIRED
// 	- Userspace is responsible for polling the property or listen to uevents
// 	  to determine when the value transitions from ENABLED to DESIRED.
// 	  This signifies the link is no longer protected and userspace should
// 	  take appropriate action (whatever that might be).
//
// HDCP Content Type:
// 	This Enum property is used by the userspace to declare the content type
// 	of the display stream, to kernel. Here display stream stands for any
// 	display content that userspace intended to display through HDCP
// 	encryption.
//
// 	Content Type of a stream is decided by the owner of the stream, as
// 	"HDCP Type0" or "HDCP Type1".
//
// 	The value of the property can be one of the below:
// 	  - "HDCP Type0": DRM_MODE_HDCP_CONTENT_TYPE0 = 0
// 	  - "HDCP Type1": DRM_MODE_HDCP_CONTENT_TYPE1 = 1
//
// 	When kernel starts the HDCP authentication (see "Content Protection"
// 	for details), it uses the content type in "HDCP Content Type"
// 	for performing the HDCP authentication with the display sink.
//
// 	Please note in HDCP spec versions, a link can be authenticated with
// 	HDCP 2.2 for Content Type 0/Content Type 1. Where as a link can be
// 	authenticated with HDCP1.4 only for Content Type 0(though it is implicit
// 	in nature. As there is no reference for Content Type in HDCP1.4).
//
// 	HDCP2.2 authentication protocol itself takes the "Content Type" as a
// 	parameter, which is a input for the DP HDCP2.2 encryption algo.
//
// 	In case of Type 0 content protection request, kernel driver can choose
// 	either of HDCP spec versions 1.4 and 2.2. When HDCP2.2 is used for
// 	"HDCP Type 0", a HDCP 2.2 capable repeater in the downstream can send
// 	that content to a HDCP 1.4 authenticated HDCP sink (Type0 link).
// 	But if the content is classified as "HDCP Type 1", above mentioned
// 	HDCP 2.2 repeater wont send the content to the HDCP sink as it can't
// 	authenticate the HDCP1.4 capable sink for "HDCP Type 1".
//
// 	Please note userspace can be ignorant of the HDCP versions used by the
// 	kernel driver to achieve the "HDCP Content Type".
//
// 	At current scenario, classifying a content as Type 1 ensures that the
// 	content will be displayed only through the HDCP2.2 encrypted link.
//
// 	Note that the HDCP Content Type property is introduced at HDCP 2.2, and
// 	defaults to type 0. It is only exposed by drivers supporting HDCP 2.2
// 	(hence supporting Type 0 and Type 1). Based on how next versions of
// 	HDCP specs are defined content Type could be used for higher versions
// 	too.
//
// 	If content type is changed when "Content Protection" is not UNDESIRED,
// 	then kernel will disable the HDCP and re-enable with new type in the
// 	same atomic commit. And when "Content Protection" is ENABLED, it means
// 	that link is HDCP authenticated and encrypted, for the transmission of
// 	the Type of stream mentioned at "HDCP Content Type".
//
// HDR_OUTPUT_METADATA:
// 	Connector property to enable userspace to send HDR Metadata to
// 	driver. This metadata is based on the composition and blending
// 	policies decided by user, taking into account the hardware and
// 	sink capabilities. The driver gets this metadata and creates a
// 	Dynamic Range and Mastering Infoframe (DRM) in case of HDMI,
// 	SDP packet (Non-audio INFOFRAME SDP v1.3) for DP. This is then
// 	sent to sink. This notifies the sink of the upcoming frame's Color
// 	Encoding and Luminance parameters.
//
// 	Userspace first need to detect the HDR capabilities of sink by
// 	reading and parsing the EDID. Details of HDR metadata for HDMI
// 	are added in CTA 861.G spec. For DP , its defined in VESA DP
// 	Standard v1.4. It needs to then get the metadata information
// 	of the video/game/app content which are encoded in HDR (basically
// 	using HDR transfer functions). With this information it needs to
// 	decide on a blending policy and compose the relevant
// 	layers/overlays into a common format. Once this blending is done,
// 	userspace will be aware of the metadata of the composed frame to
// 	be send to sink. It then uses this property to communicate this
// 	metadata to driver which then make a Infoframe packet and sends
// 	to sink based on the type of encoder connected.
//
// 	Userspace will be responsible to do Tone mapping operation in case:
// 		- Some layers are HDR and others are SDR
// 		- HDR layers luminance is not same as sink
//
// 	It will even need to do colorspace conversion and get all layers
// 	to one common colorspace for blending. It can use either GL, Media
// 	or display engine to get this done based on the capabilities of the
// 	associated hardware.
//
// 	Driver expects metadata to be put in &struct hdr_output_metadata
// 	structure from userspace. This is received as blob and stored in
// 	&drm_connector_state.hdr_output_metadata. It parses EDID and saves the
// 	sink metadata in &struct hdr_sink_metadata, as
// 	&drm_connector.display_info.hdr_sink_metadata.  Driver uses
// 	drm_hdmi_infoframe_set_hdr_metadata() helper to set the HDR metadata,
// 	hdmi_drm_infoframe_pack() to pack the infoframe as per spec, in case of
// 	HDMI encoder.
//
// max bpc:
// 	This range property is used by userspace to limit the bit depth. When
// 	used the driver would limit the bpc in accordance with the valid range
// 	supported by the hardware and sink. Drivers to use the function
// 	drm_connector_attach_max_bpc_property() to create and attach the
// 	property to the connector during initialization.
//
// Connectors also have one standardized atomic property:
//
// CRTC_ID:
// 	Mode object ID of the &drm_crtc this connector should be connected to.
//
// Connectors for LCD panels may also have one standardized property:
//
// panel orientation:
// 	On some devices the LCD panel is mounted in the casing in such a way
// 	that the up/top side of the panel does not match with the top side of
// 	the device. Userspace can use this property to check for this.
// 	Note that input coordinates from touchscreens (input devices with
// 	INPUT_PROP_DIRECT) will still map 1:1 to the actual LCD panel
// 	coordinates, so if userspace rotates the picture to adjust for
// 	the orientation it must also apply the same transformation to the
// 	touchscreen input coordinates. This property is initialized by calling
// 	drm_connector_set_panel_orientation() or
// 	drm_connector_set_panel_orientation_with_quirk()
//
// scaling mode:
// 	This property defines how a non-native mode is upscaled to the native
// 	mode of an LCD panel:
//
// 	None:
// 		No upscaling happens, scaling is left to the panel. Not all
// 		drivers expose this mode.
// 	Full:
// 		The output is upscaled to the full resolution of the panel,
// 		ignoring the aspect ratio.
// 	Center:
// 		No upscaling happens, the output is centered within the native
// 		resolution the panel.
// 	Full aspect:
// 		The output is upscaled to maximize either the width or height
// 		while retaining the aspect ratio.
//
// 	This property should be set up by calling
// 	drm_connector_attach_scaling_mode_property(). Note that drivers
// 	can also expose this property to external outputs, in which case they
// 	must support "None", which should be the default (since external screens
// 	have a built-in scaler).
//
// subconnector:
// 	This property is used by DVI-I, TVout and DisplayPort to indicate different
// 	connector subtypes. Enum values more or less match with those from main
// 	connector types.
// 	For DVI-I and TVout there is also a matching property "select subconnector"
// 	allowing to switch between signal types.
// 	DP subconnector corresponds to a downstream port.
//
// privacy-screen sw-state, privacy-screen hw-state:
// 	These 2 optional properties can be used to query the state of the
// 	electronic privacy screen that is available on some displays; and in
// 	some cases also control the state. If a driver implements these
// 	properties then both properties must be present.
//
// 	"privacy-screen hw-state" is read-only and reflects the actual state
// 	of the privacy-screen, possible values: "Enabled", "Disabled,
// 	"Enabled-locked", "Disabled-locked". The locked states indicate
// 	that the state cannot be changed through the DRM API. E.g. there
// 	might be devices where the firmware-setup options, or a hardware
// 	slider-switch, offer always on / off modes.
//
// 	"privacy-screen sw-state" can be set to change the privacy-screen state
// 	when not locked. In this case the driver must update the hw-state
// 	property to reflect the new state on completion of the commit of the
// 	sw-state property. Setting the sw-state property when the hw-state is
// 	locked must be interpreted by the driver as a request to change the
// 	state to the set state when the hw-state becomes unlocked. E.g. if
// 	"privacy-screen hw-state" is "Enabled-locked" and the sw-state
// 	gets set to "Disabled" followed by the user unlocking the state by
// 	changing the slider-switch position, then the driver must set the
// 	state to "Disabled" upon receiving the unlock event.
//
// 	In some cases the privacy-screen's actual state might change outside of
// 	control of the DRM code. E.g. there might be a firmware handled hotkey
// 	which toggles the actual state, or the actual state might be changed
// 	through another userspace API such as writing /proc/acpi/ibm/lcdshadow.
// 	In this case the driver must update both the hw-state and the sw-state
// 	to reflect the new value, overwriting any pending state requests in the
// 	sw-state. Any pending sw-state requests are thus discarded.
//
// 	Note that the ability for the state to change outside of control of
// 	the DRM master process means that userspace must not cache the value
// 	of the sw-state. Caching the sw-state value and including it in later
// 	atomic commits may lead to overriding a state change done through e.g.
// 	a firmware handled hotkey. Therefor userspace must not include the
// 	privacy-screen sw-state in an atomic commit unless it wants to change
// 	its value.
//
// left margin, right margin, top margin, bottom margin:
// 	Add margins to the connector's viewport. This is typically used to
// 	mitigate overscan on TVs.
//
// 	The value is the size in pixels of the black border which will be
// 	added. The attached CRTC's content will be scaled to fill the whole
// 	area inside the margin.
//
// 	The margins configuration might be sent to the sink, e.g. via HDMI AVI
// 	InfoFrames.
//
// 	Drivers can set up these properties by calling
// 	drm_mode_create_tv_margin_properties().
#[unsafe(no_mangle)]
extern "C" fn drm_connector_create_standard_properties(dev: *mut drm_device) -> i32 {
    let mut prop: *mut drm_property = core::ptr::null_mut();
    prop = unsafe {
        drm_property_create(
            dev,
            (DRM_MODE_PROP_BLOB | DRM_MODE_PROP_IMMUTABLE) as u32,
            c"EDID".as_ptr() as *const u8,
            0i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.edid_property = prop;
    }
    prop = unsafe {
        drm_property_create_enum(
            dev,
            0u32,
            c"DPMS".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_dpms_enum_list.0) as *const drm_prop_enum_list,
            ARRAY_SIZE__88!() as i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.dpms_property = prop;
    }
    prop = unsafe {
        drm_property_create(
            dev,
            (DRM_MODE_PROP_BLOB | DRM_MODE_PROP_IMMUTABLE) as u32,
            c"PATH".as_ptr() as *const u8,
            0i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.path_property = prop;
    }
    prop = unsafe {
        drm_property_create(
            dev,
            (DRM_MODE_PROP_BLOB | DRM_MODE_PROP_IMMUTABLE) as u32,
            c"TILE".as_ptr() as *const u8,
            0i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.tile_property = prop;
    }
    prop = unsafe {
        drm_property_create_enum(
            dev,
            0u32,
            c"link-status".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_link_status_enum_list.0)
                as *const drm_prop_enum_list,
            ARRAY_SIZE__22!() as i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.link_status_property = prop;
    }
    prop = unsafe {
        drm_property_create_enum(
            dev,
            DRM_MODE_PROP_IMMUTABLE as u32,
            c"panel_type".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_panel_type_enum_list.0) as *const drm_prop_enum_list,
            ARRAY_SIZE!() as i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.panel_type_property = prop;
    }
    prop = unsafe {
        drm_property_create_bool(
            dev,
            DRM_MODE_PROP_IMMUTABLE as u32,
            c"non-desktop".as_ptr() as *const u8,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.non_desktop_property = prop;
    }
    prop = unsafe {
        drm_property_create(
            dev,
            DRM_MODE_PROP_BLOB as u32,
            c"HDR_OUTPUT_METADATA".as_ptr() as *const u8,
            0i32,
        )
    };
    if ::slate_support::opaque_is_null(prop) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.hdr_output_metadata_property = prop;
    }
    0
}

/// drm_mode_create_dvi_i_properties - create DVI-I specific connector properties
/// @dev: DRM device
///
/// Called by a driver the first time a DVI-I connector is made.
///
/// Returns: %0
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_dvi_i_properties")]
extern "C" fn drm_mode_create_dvi_i_properties(dev: *mut drm_device) -> i32 {
    let mut dvi_i_selector: *mut drm_property = core::ptr::null_mut();
    let mut dvi_i_subconnector: *mut drm_property = core::ptr::null_mut();
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.dvi_i_select_subconnector_property },
    ) {
        return 0;
    }
    dvi_i_selector = unsafe {
        drm_property_create_enum(
            dev,
            0u32,
            c"select subconnector".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_dvi_i_select_enum_list.0)
                as *const drm_prop_enum_list,
            ARRAY_SIZE__70!() as i32,
        )
    };
    unsafe {
        (*dev).mode_config.dvi_i_select_subconnector_property = dvi_i_selector;
    }
    dvi_i_subconnector = unsafe {
        drm_property_create_enum(
            dev,
            DRM_MODE_PROP_IMMUTABLE as u32,
            c"subconnector".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_dvi_i_subconnector_enum_list.0)
                as *const drm_prop_enum_list,
            ARRAY_SIZE__77!() as i32,
        )
    };
    unsafe {
        (*dev).mode_config.dvi_i_subconnector_property = dvi_i_subconnector;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_dvi_i_properties_583: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device) -> i32>, *mut ()>(
        Some(drm_mode_create_dvi_i_properties),
    )
};

/// drm_connector_attach_dp_subconnector_property - create subconnector property for DP
/// @connector: drm_connector to attach property
///
/// Called by a driver when DP connector is created.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_dp_subconnector_property")]
extern "C" fn drm_connector_attach_dp_subconnector_property(
    connector: *mut drm_connector,
) {
    let mode_config: *mut drm_mode_config = unsafe {
        core::ptr::addr_of_mut!((*(*connector).dev).mode_config)
    };
    if ::slate_support::opaque_is_null(
        unsafe { (*mode_config).dp_subconnector_property },
    ) {
        unsafe {
            (*mode_config).dp_subconnector_property = drm_property_create_enum(
                (*connector).dev,
                DRM_MODE_PROP_IMMUTABLE as u32,
                c"subconnector".as_ptr() as *const u8,
                core::ptr::addr_of!(drm_dp_subconnector_enum_list.0)
                    as *const drm_prop_enum_list,
                ARRAY_SIZE__80!() as i32,
            );
        }
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*mode_config).dp_subconnector_property,
            DRM_MODE_SUBCONNECTOR_Unknown as u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_dp_subconnector_property_584: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_attach_dp_subconnector_property),
    )
};

// DOC: HDMI connector properties
//
// Broadcast RGB (HDMI specific)
//      Indicates the Quantization Range (Full vs Limited) used. The color
//      processing pipeline will be adjusted to match the value of the
//      property, and the Infoframes will be generated and sent accordingly.
//
//      This property is only relevant if the HDMI output format is RGB. If
//      it's one of the YCbCr variant, it will be ignored.
//
//      The CRTC attached to the connector must be configured by user-space to
//      always produce full-range pixels.
//
//      The value of this property can be one of the following:
//
//      Automatic:
//              The quantization range is selected automatically based on the
//              mode according to the HDMI specifications (HDMI 1.4b - Section
//              6.6 - Video Quantization Ranges).
//
//      Full:
//              Full quantization range is forced.
//
//      Limited 16:235:
//              Limited quantization range is forced. Unlike the name suggests,
//              this works for any number of bits-per-component.
//
//      Property values other than Automatic can result in colors being off (if
//      limited is selected but the display expects full), or a black screen
//      (if full is selected but the display expects limited).
//
//      Drivers can set up this property by calling
//      drm_connector_attach_broadcast_rgb_property().
//
// content type (HDMI specific):
// 	Indicates content type setting to be used in HDMI infoframes to indicate
// 	content type for the external device, so that it adjusts its display
// 	settings accordingly.
//
// 	The value of this property can be one of the following:
//
// 	No Data:
// 		Content type is unknown
// 	Graphics:
// 		Content type is graphics
// 	Photo:
// 		Content type is photo
// 	Cinema:
// 		Content type is cinema
// 	Game:
// 		Content type is game
//
// 	The meaning of each content type is defined in CTA-861-G table 15.
//
// 	Drivers can set up this property by calling
// 	drm_connector_attach_content_type_property(). Decoding to
// 	infoframe values is done through drm_hdmi_avi_infoframe_content_type().
// TODO: Document the properties:
//   - brightness
//   - contrast
//   - flicker reduction
//   - hue
//   - mode
//   - overscan
//   - saturation
//   - select subconnector
//
// DOC: Analog TV Connector Properties
//
// TV Mode:
// 	Indicates the TV Mode used on an analog TV connector. The value
// 	of this property can be one of the following:
//
// 	NTSC:
// 		TV Mode is CCIR System M (aka 525-lines) together with
// 		the NTSC Color Encoding.
//
// 	NTSC-443:
//
// 		TV Mode is CCIR System M (aka 525-lines) together with
// 		the NTSC Color Encoding, but with a color subcarrier
// 		frequency of 4.43MHz
//
// 	NTSC-J:
//
// 		TV Mode is CCIR System M (aka 525-lines) together with
// 		the NTSC Color Encoding, but with a black level equal to
// 		the blanking level.
//
// 	PAL:
//
// 		TV Mode is CCIR System B (aka 625-lines) together with
// 		the PAL Color Encoding.
//
// 	PAL-M:
//
// 		TV Mode is CCIR System M (aka 525-lines) together with
// 		the PAL Color Encoding.
//
// 	PAL-N:
//
// 		TV Mode is CCIR System N together with the PAL Color
// 		Encoding, a color subcarrier frequency of 3.58MHz, the
// 		SECAM color space, and narrower channels than other PAL
// 		variants.
//
// 	SECAM:
//
// 		TV Mode is CCIR System B (aka 625-lines) together with
// 		the SECAM Color Encoding.
//
// 	Mono:
//
// 		Use timings appropriate to the DRM mode, including
// 		equalizing pulses for a 525-line or 625-line mode,
// 		with no pedestal or color encoding.
//
// 	Drivers can set up this property by calling
// 	drm_mode_create_tv_properties().
/// drm_connector_attach_content_type_property - attach content-type property
/// @connector: connector to attach content type property on.
///
/// Called by a driver the first time a HDMI connector is made.
///
/// Returns: %0
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_content_type_property")]
extern "C" fn drm_connector_attach_content_type_property(
    connector: *mut drm_connector,
) -> i32 {
    if drm_mode_create_content_type_property(unsafe { (*connector).dev }) == 0 {
        unsafe {
            drm_object_attach_property(
                core::ptr::addr_of_mut!((*connector).base),
                (*(*connector).dev).mode_config.content_type_property,
                DRM_MODE_CONTENT_TYPE_NO_DATA as u64,
            )
        };
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_content_type_property_585: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_attach_content_type_property),
    )
};

/// drm_connector_attach_tv_margin_properties - attach TV connector margin
/// 	properties
/// @connector: DRM connector
///
/// Called by a driver when it needs to attach TV margin props to a connector.
/// Typically used on SDTV and HDMI connectors.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_tv_margin_properties")]
extern "C" fn drm_connector_attach_tv_margin_properties(connector: *mut drm_connector) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*dev).mode_config.tv_left_margin_property,
            0u64,
        )
    };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*dev).mode_config.tv_right_margin_property,
            0u64,
        )
    };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*dev).mode_config.tv_top_margin_property,
            0u64,
        )
    };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*dev).mode_config.tv_bottom_margin_property,
            0u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_tv_margin_properties_586: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_attach_tv_margin_properties),
    )
};

/// drm_mode_create_tv_margin_properties - create TV connector margin properties
/// @dev: DRM device
///
/// Called by a driver's HDMI connector initialization routine, this function
/// creates the TV margin properties for a given device. No need to call this
/// function for an SDTV connector, it's already called from
/// drm_mode_create_tv_properties_legacy().
///
/// Returns:
/// 0 on success or a negative error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_tv_margin_properties")]
extern "C" fn drm_mode_create_tv_margin_properties(dev: *mut drm_device) -> i32 {
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.tv_left_margin_property },
    ) {
        return 0;
    }
    unsafe {
        (*dev).mode_config.tv_left_margin_property = drm_property_create_range(
            dev,
            0u32,
            c"left margin".as_ptr() as *const u8,
            0u64,
            100u64,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.tv_left_margin_property },
    ) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.tv_right_margin_property = drm_property_create_range(
            dev,
            0u32,
            c"right margin".as_ptr() as *const u8,
            0u64,
            100u64,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.tv_right_margin_property },
    ) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.tv_top_margin_property = drm_property_create_range(
            dev,
            0u32,
            c"top margin".as_ptr() as *const u8,
            0u64,
            100u64,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.tv_top_margin_property },
    ) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.tv_bottom_margin_property = drm_property_create_range(
            dev,
            0u32,
            c"bottom margin".as_ptr() as *const u8,
            0u64,
            100u64,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.tv_bottom_margin_property },
    ) {
        return ENOMEM.wrapping_neg();
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_tv_margin_properties_587: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device) -> i32>, *mut ()>(
        Some(drm_mode_create_tv_margin_properties),
    )
};

/// drm_mode_create_tv_properties_legacy - create TV specific connector properties
/// @dev: DRM device
/// @num_modes: number of different TV formats (modes) supported
/// @modes: array of pointers to strings containing name of each format
///
/// Called by a driver's TV initialization routine, this function creates
/// the TV specific connector properties for a given device.  Caller is
/// responsible for allocating a list of format names and passing them to
/// this routine.
///
/// NOTE: This functions registers the deprecated "mode" connector
/// property to select the analog TV mode (ie, NTSC, PAL, etc.). New
/// drivers must use drm_mode_create_tv_properties() instead.
///
/// Returns:
/// 0 on success or a negative error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_tv_properties_legacy")]
extern "C" fn drm_mode_create_tv_properties_legacy(
    dev: *mut drm_device,
    num_modes: u32,
    modes: *const *const u8,
) -> i32 {
    let mut tv_selector: *mut drm_property = core::ptr::null_mut();
    let mut tv_subconnector: *mut drm_property = core::ptr::null_mut();
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.tv_select_subconnector_property },
    ) {
        return 0;
    }
    // Basic connector properties
    tv_selector = unsafe {
        drm_property_create_enum(
            dev,
            0u32,
            c"select subconnector".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_tv_select_enum_list.0) as *const drm_prop_enum_list,
            ARRAY_SIZE__61!() as i32,
        )
    };
    '__slate_break_0: {
        if !::slate_support::opaque_is_null(tv_selector) {
            unsafe {
                (*dev).mode_config.tv_select_subconnector_property = tv_selector;
            }
            tv_subconnector = unsafe {
                drm_property_create_enum(
                    dev,
                    DRM_MODE_PROP_IMMUTABLE as u32,
                    c"subconnector".as_ptr() as *const u8,
                    core::ptr::addr_of!(drm_tv_subconnector_enum_list.0)
                        as *const drm_prop_enum_list,
                    ARRAY_SIZE__91!() as i32,
                )
            };
            if !::slate_support::opaque_is_null(tv_subconnector) {
                unsafe {
                    (*dev).mode_config.tv_subconnector_property = tv_subconnector;
                }
                // Other, TV specific properties: margins & TV modes.
                if drm_mode_create_tv_margin_properties(dev) == 0 {
                    if num_modes != 0 {
                        unsafe {
                            (*dev).mode_config.legacy_tv_mode_property = drm_property_create(
                                dev,
                                DRM_MODE_PROP_ENUM as u32,
                                c"mode".as_ptr() as *const u8,
                                num_modes as i32,
                            );
                        }
                        if ::slate_support::opaque_is_null(
                            unsafe { (*dev).mode_config.legacy_tv_mode_property },
                        ) {
                            break '__slate_break_0;
                        }
                        for i in 0..num_modes {
                            unsafe {
                                drm_property_add_enum(
                                    (*dev).mode_config.legacy_tv_mode_property,
                                    i as u64,
                                    *modes.wrapping_offset(i as isize),
                                )
                            };
                        }
                    }
                    unsafe {
                        (*dev).mode_config.tv_brightness_property = drm_property_create_range(
                            dev,
                            0u32,
                            c"brightness".as_ptr() as *const u8,
                            0u64,
                            100u64,
                        );
                    }
                    if !::slate_support::opaque_is_null(
                        unsafe { (*dev).mode_config.tv_brightness_property },
                    ) {
                        unsafe {
                            (*dev).mode_config.tv_contrast_property = drm_property_create_range(
                                dev,
                                0u32,
                                c"contrast".as_ptr() as *const u8,
                                0u64,
                                100u64,
                            );
                        }
                        if !::slate_support::opaque_is_null(
                            unsafe { (*dev).mode_config.tv_contrast_property },
                        ) {
                            unsafe {
                                (*dev).mode_config.tv_flicker_reduction_property = drm_property_create_range(
                                    dev,
                                    0u32,
                                    c"flicker reduction".as_ptr() as *const u8,
                                    0u64,
                                    100u64,
                                );
                            }
                            if !::slate_support::opaque_is_null(
                                unsafe { (*dev).mode_config.tv_flicker_reduction_property },
                            ) {
                                unsafe {
                                    (*dev).mode_config.tv_overscan_property = drm_property_create_range(
                                        dev,
                                        0u32,
                                        c"overscan".as_ptr() as *const u8,
                                        0u64,
                                        100u64,
                                    );
                                }
                                if !::slate_support::opaque_is_null(
                                    unsafe { (*dev).mode_config.tv_overscan_property },
                                ) {
                                    unsafe {
                                        (*dev).mode_config.tv_saturation_property = drm_property_create_range(
                                            dev,
                                            0u32,
                                            c"saturation".as_ptr() as *const u8,
                                            0u64,
                                            100u64,
                                        );
                                    }
                                    if !::slate_support::opaque_is_null(
                                        unsafe { (*dev).mode_config.tv_saturation_property },
                                    ) {
                                        unsafe {
                                            (*dev).mode_config.tv_hue_property = drm_property_create_range(
                                                dev,
                                                0u32,
                                                c"hue".as_ptr() as *const u8,
                                                0u64,
                                                100u64,
                                            );
                                        }
                                        if !::slate_support::opaque_is_null(
                                            unsafe { (*dev).mode_config.tv_hue_property },
                                        ) {
                                            return 0;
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
    ENOMEM.wrapping_neg()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_tv_properties_legacy_588: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, u32, *const *const u8) -> i32>, *mut ()>(
        Some(drm_mode_create_tv_properties_legacy),
    )
};

/// drm_mode_create_tv_properties - create TV specific connector properties
/// @dev: DRM device
/// @supported_tv_modes: Bitmask of TV modes supported (See DRM_MODE_TV_MODE_*)
///
/// Called by a driver's TV initialization routine, this function creates
/// the TV specific connector properties for a given device.
///
/// Returns:
/// 0 on success or a negative error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_tv_properties")]
extern "C" fn drm_mode_create_tv_properties(
    dev: *mut drm_device,
    supported_tv_modes: u32,
) -> i32 {
    let mut tv_mode_list: __SlateAlign16<[drm_prop_enum_list; 8]> = __SlateAlign16(
        [drm_prop_enum_list::ZERO; 8],
    );
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tv_mode_list.0) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 128usize) };
    }
    let mut tv_mode: *mut drm_property = core::ptr::null_mut();
    let mut len: u32 = 0;
    if !::slate_support::opaque_is_null(unsafe { (*dev).mode_config.tv_mode_property }) {
        return 0;
    }
    for i in 0..DRM_MODE_TV_MODE_MAX {
        if (supported_tv_modes as u64) & BIT!(i) == 0 {
            continue;
        }
        tv_mode_list.0[len as usize].r#type = i as i32;
        tv_mode_list.0[len as usize].name = drm_get_tv_mode_name(i as i32);
        len = len.wrapping_add(1);
    }
    tv_mode = unsafe {
        drm_property_create_enum(
            dev,
            0u32,
            c"TV mode".as_ptr() as *const u8,
            tv_mode_list.0.as_mut_ptr() as *const drm_prop_enum_list,
            len as i32,
        )
    };
    if ::slate_support::opaque_is_null(tv_mode) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        (*dev).mode_config.tv_mode_property = tv_mode;
    }
    drm_mode_create_tv_properties_legacy(dev, 0u32, core::ptr::null::<*const u8>())
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_tv_properties_589: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, u32) -> i32>, *mut ()>(
        Some(drm_mode_create_tv_properties),
    )
};

/// drm_mode_create_scaling_mode_property - create scaling mode property
/// @dev: DRM device
///
/// Called by a driver the first time it's needed, must be attached to desired
/// connectors.
///
/// Atomic drivers should use drm_connector_attach_scaling_mode_property()
/// instead to correctly assign &drm_connector_state.scaling_mode
/// in the atomic state.
///
/// Returns: %0
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_scaling_mode_property")]
extern "C" fn drm_mode_create_scaling_mode_property(dev: *mut drm_device) -> i32 {
    let mut scaling_mode: *mut drm_property = core::ptr::null_mut();
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.scaling_mode_property },
    ) {
        return 0;
    }
    scaling_mode = unsafe {
        drm_property_create_enum(
            dev,
            0u32,
            c"scaling mode".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_scaling_mode_enum_list.0)
                as *const drm_prop_enum_list,
            ARRAY_SIZE__79!() as i32,
        )
    };
    unsafe {
        (*dev).mode_config.scaling_mode_property = scaling_mode;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_scaling_mode_property_590: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device) -> i32>, *mut ()>(
        Some(drm_mode_create_scaling_mode_property),
    )
};

// DOC: Variable refresh properties
//
// Variable refresh rate capable displays can dynamically adjust their
// refresh rate by extending the duration of their vertical front porch
// until page flip or timeout occurs. This can reduce or remove stuttering
// and latency in scenarios where the page flip does not align with the
// vblank interval.
//
// An example scenario would be an application flipping at a constant rate
// of 48Hz on a 60Hz display. The page flip will frequently miss the vblank
// interval and the same contents will be displayed twice. This can be
// observed as stuttering for content with motion.
//
// If variable refresh rate was active on a display that supported a
// variable refresh range from 35Hz to 60Hz no stuttering would be observable
// for the example scenario. The minimum supported variable refresh rate of
// 35Hz is below the page flip frequency and the vertical front porch can
// be extended until the page flip occurs. The vblank interval will be
// directly aligned to the page flip rate.
//
// Not all userspace content is suitable for use with variable refresh rate.
// Large and frequent changes in vertical front porch duration may worsen
// perceived stuttering for input sensitive applications.
//
// Panel brightness will also vary with vertical front porch duration. Some
// panels may have noticeable differences in brightness between the minimum
// vertical front porch duration and the maximum vertical front porch duration.
// Large and frequent changes in vertical front porch duration may produce
// observable flickering for such panels.
//
// Userspace control for variable refresh rate is supported via properties
// on the &drm_connector and &drm_crtc objects.
//
// "vrr_capable":
// 	Optional &drm_connector boolean property that drivers should attach
// 	with drm_connector_attach_vrr_capable_property() on connectors that
// 	could support variable refresh rates. Drivers should update the
// 	property value by calling drm_connector_set_vrr_capable_property().
//
// 	Absence of the property should indicate absence of support.
//
// "VRR_ENABLED":
// 	Default &drm_crtc boolean property that notifies the driver that the
// 	content on the CRTC is suitable for variable refresh rate presentation.
// 	The driver will take this property as a hint to enable variable
// 	refresh rate support if the receiver supports it, ie. if the
// 	"vrr_capable" property is true on the &drm_connector object. The
// 	vertical front porch duration will be extended until page-flip or
// 	timeout when enabled.
//
// 	The minimum vertical front porch duration is defined as the vertical
// 	front porch duration for the current mode.
//
// 	The maximum vertical front porch duration is greater than or equal to
// 	the minimum vertical front porch duration. The duration is derived
// 	from the minimum supported variable refresh rate for the connector.
//
// 	The driver may place further restrictions within these minimum
// 	and maximum bounds.
/// drm_connector_attach_vrr_capable_property - creates the
/// vrr_capable property
/// @connector: connector to create the vrr_capable property on.
///
/// This is used by atomic drivers to add support for querying
/// variable refresh rate capability for a connector.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_vrr_capable_property")]
extern "C" fn drm_connector_attach_vrr_capable_property(
    connector: *mut drm_connector,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut prop: *mut drm_property = core::ptr::null_mut();
    if ::slate_support::opaque_is_null(unsafe { (*connector).vrr_capable_property }) {
        prop = unsafe {
            drm_property_create_bool(
                dev,
                DRM_MODE_PROP_IMMUTABLE as u32,
                c"vrr_capable".as_ptr() as *const u8,
            )
        };
        if ::slate_support::opaque_is_null(prop) {
            return ENOMEM.wrapping_neg();
        }
        unsafe {
            (*connector).vrr_capable_property = prop;
        }
        unsafe {
            drm_object_attach_property(
                core::ptr::addr_of_mut!((*connector).base),
                prop,
                0u64,
            )
        };
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_vrr_capable_property_591: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_attach_vrr_capable_property),
    )
};

/// drm_connector_attach_scaling_mode_property - attach atomic scaling mode property
/// @connector: connector to attach scaling mode property on.
/// @scaling_mode_mask: or'ed mask of BIT(%DRM_MODE_SCALE_\*).
///
/// This is used to add support for scaling mode to atomic drivers.
/// The scaling mode will be set to &drm_connector_state.scaling_mode
/// and can be used from &drm_connector_helper_funcs->atomic_check for validation.
///
/// This is the atomic version of drm_mode_create_scaling_mode_property().
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_scaling_mode_property")]
extern "C" fn drm_connector_attach_scaling_mode_property(
    connector: *mut drm_connector,
    scaling_mode_mask: u32,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut scaling_mode_property: *mut drm_property = core::ptr::null_mut();
    let mut i: i32 = 0;
    let valid_scaling_mode_mask: u32 = (1u32 << ARRAY_SIZE__36!()).wrapping_sub(1);
    let mut __v0: i64;
    let __v1: u32 = if unsafe { __slate_intrinsic_1c5364fcd9da51fe(scaling_mode_mask) } {
        __const_hweight32!(scaling_mode_mask)
    } else {
        __arch_hweight32(scaling_mode_mask)
    };
    let __ret_warn_on: i32 = (__v1 < 2
        || scaling_mode_mask & !valid_scaling_mode_mask != 0) as i32;
    if unlikely!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "592: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 592b - ., 3; .popsection\n# {0}",
                const 592i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_drm_connector_attach_scaling_mode_property_2,
                sym __slate_asm_string_drm_connector_attach_scaling_mode_property_3,
                const 2471i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "593: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 593b - ., 4; .popsection\n# {0}",
                const 593i32,
                options(nostack, att_syntax),
            );
        }
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return EINVAL.wrapping_neg();
    }
    let __v4: u32 = if unsafe { __slate_intrinsic_1c5364fcd9da51fe(scaling_mode_mask) } {
        __const_hweight32!(scaling_mode_mask)
    } else {
        __arch_hweight32(scaling_mode_mask)
    };
    scaling_mode_property = unsafe {
        drm_property_create(
            dev,
            DRM_MODE_PROP_ENUM as u32,
            c"scaling mode".as_ptr() as *const u8,
            __v4 as i32,
        )
    };
    if ::slate_support::opaque_is_null(scaling_mode_property) {
        return ENOMEM.wrapping_neg();
    }
    i = 0;
    while (i as u64) < ARRAY_SIZE__56!() {
        let mut ret: i32 = 0;
        if BIT!(i) & (scaling_mode_mask as u64) != 0 {
            ret = unsafe {
                drm_property_add_enum(
                    scaling_mode_property,
                    drm_scaling_mode_enum_list.0[i as usize].r#type as u64,
                    drm_scaling_mode_enum_list.0[i as usize].name,
                )
            };
            if ret != 0 {
                unsafe { drm_property_destroy(dev, scaling_mode_property) };
                return ret;
            }
        }
        i = i.wrapping_add(1);
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            scaling_mode_property,
            0u64,
        )
    };
    unsafe {
        (*connector).scaling_mode_property = scaling_mode_property;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_scaling_mode_property_594: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, u32) -> i32>, *mut ()>(
        Some(drm_connector_attach_scaling_mode_property),
    )
};

/// drm_mode_create_aspect_ratio_property - create aspect ratio property
/// @dev: DRM device
///
/// Called by a driver the first time it's needed, must be attached to desired
/// connectors.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_aspect_ratio_property")]
extern "C" fn drm_mode_create_aspect_ratio_property(dev: *mut drm_device) -> i32 {
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.aspect_ratio_property },
    ) {
        return 0;
    }
    unsafe {
        (*dev).mode_config.aspect_ratio_property = drm_property_create_enum(
            dev,
            0u32,
            c"aspect ratio".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_aspect_ratio_enum_list.0)
                as *const drm_prop_enum_list,
            ARRAY_SIZE__58!() as i32,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.aspect_ratio_property },
    ) {
        return ENOMEM.wrapping_neg();
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_aspect_ratio_property_595: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device) -> i32>, *mut ()>(
        Some(drm_mode_create_aspect_ratio_property),
    )
};

// DOC: standard connector properties
//
// Colorspace:
// 	This property is used to inform the driver about the color encoding
// 	user space configured the pixel operation properties to produce.
// 	The variants set the colorimetry, transfer characteristics, and which
// 	YCbCr conversion should be used when necessary.
// 	The transfer characteristics from HDR_OUTPUT_METADATA takes precedence
// 	over this property.
// 	User space always configures the pixel operation properties to produce
// 	full quantization range data (see the Broadcast RGB property).
//
// 	Drivers inform the sink about what colorimetry, transfer
// 	characteristics, YCbCr conversion, and quantization range to expect
// 	(this can depend on the output mode, output format and other
// 	properties). Drivers also convert the user space provided data to what
// 	the sink expects.
//
// 	User space has to check if the sink supports all of the possible
// 	colorimetries that the driver is allowed to pick by parsing the EDID.
//
// 	For historical reasons this property exposes a number of variants which
// 	result in undefined behavior.
//
// 	Default:
// 		The behavior is driver-specific.
//
// 	BT2020_RGB:
//
// 	BT2020_YCC:
// 		User space configures the pixel operation properties to produce
// 		RGB content with Rec. ITU-R BT.2020 colorimetry, Rec.
// 		ITU-R BT.2020 (Table 4, RGB) transfer characteristics and full
// 		quantization range.
// 		User space can use the HDR_OUTPUT_METADATA property to set the
// 		transfer characteristics to PQ (Rec. ITU-R BT.2100 Table 4) or
// 		HLG (Rec. ITU-R BT.2100 Table 5) in which case, user space
// 		configures pixel operation properties to produce content with
// 		the respective transfer characteristics.
// 		User space has to make sure the sink supports Rec.
// 		ITU-R BT.2020 R'G'B' and Rec. ITU-R BT.2020 Y'C'BC'R
// 		colorimetry.
// 		Drivers can configure the sink to use an RGB format, tell the
// 		sink to expect Rec. ITU-R BT.2020 R'G'B' colorimetry and convert
// 		to the appropriate quantization range.
// 		Drivers can configure the sink to use a YCbCr format, tell the
// 		sink to expect Rec. ITU-R BT.2020 Y'C'BC'R colorimetry, convert
// 		to YCbCr using the Rec. ITU-R BT.2020 non-constant luminance
// 		conversion matrix and convert to the appropriate quantization
// 		range.
// 		The variants BT2020_RGB and BT2020_YCC are equivalent and the
// 		driver chooses between RGB and YCbCr based on the color format
// 		property.
//
// 	SMPTE_170M_YCC:
// 	BT709_YCC:
// 	XVYCC_601:
// 	XVYCC_709:
// 	SYCC_601:
// 	opYCC_601:
// 	opRGB:
// 	BT2020_CYCC:
// 	DCI-P3_RGB_D65:
// 	DCI-P3_RGB_Theater:
// 	RGB_WIDE_FIXED:
// 	RGB_WIDE_FLOAT:
//
// 	BT601_YCC:
// 		The behavior is undefined.
//
// Because between HDMI and DP have different colorspaces,
// drm_mode_create_hdmi_colorspace_property() is used for HDMI connector and
// drm_mode_create_dp_colorspace_property() is used for DP connector.
fn drm_mode_create_colorspace_property(
    connector: *mut drm_connector,
    supported_colorspaces: u32,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let colorspaces: u32 = ((supported_colorspaces as u64)
        | BIT!(DRM_MODE_COLORIMETRY_DEFAULT as i32)) as u32;
    let mut enum_list: __SlateAlign16<[drm_prop_enum_list; 16]> = __SlateAlign16(
        [drm_prop_enum_list::ZERO; 16],
    );
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(enum_list.0) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 256usize) };
    }
    let mut len: i32 = 0;
    if !::slate_support::opaque_is_null(unsafe { (*connector).colorspace_property }) {
        return 0;
    }
    if supported_colorspaces == 0 {
        unsafe {
            dev_printk_index_wrap!(
                __drm_to_dev(dev as *const drm_device),
                c"[drm] *ERROR* No supported colorspaces provded on [CONNECTOR:%d:%s]\n"
                    .as_ptr() as *mut u8,
                (*connector).base.id,
                (*connector).name
            );
        }
        return EINVAL.wrapping_neg();
    }
    if (supported_colorspaces as u64)
        & BIT!(DRM_MODE_COLORIMETRY_COUNT as i32).wrapping_neg() != 0 {
        unsafe {
            dev_printk_index_wrap!(
                __drm_to_dev(dev as *const drm_device),
                c"[drm] *ERROR* Unknown colorspace provded on [CONNECTOR:%d:%s]\n"
                    .as_ptr() as *mut u8,
                (*connector).base.id,
                (*connector).name
            );
        }
        return EINVAL.wrapping_neg();
    }
    len = 0;
    for i in 0..DRM_MODE_COLORIMETRY_COUNT as i32 {
        if (colorspaces as u64) & BIT!(i) == 0 {
            continue;
        }
        enum_list.0[len as usize].r#type = i;
        enum_list.0[len as usize].name = colorspace_names.0[i as usize];
        len = len.wrapping_add(1);
    }
    unsafe {
        (*connector).colorspace_property = drm_property_create_enum(
            dev,
            DRM_MODE_PROP_ENUM as u32,
            c"Colorspace".as_ptr() as *const u8,
            enum_list.0.as_mut_ptr() as *const drm_prop_enum_list,
            len,
        );
    }
    if ::slate_support::opaque_is_null(unsafe { (*connector).colorspace_property }) {
        return ENOMEM.wrapping_neg();
    }
    0
}

/// drm_mode_create_hdmi_colorspace_property - create hdmi colorspace property
/// @connector: connector to create the Colorspace property on.
/// @supported_colorspaces: bitmap of supported color spaces
///
/// Called by a driver the first time it's needed, must be attached to desired
/// HDMI connectors.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_hdmi_colorspace_property")]
extern "C" fn drm_mode_create_hdmi_colorspace_property(
    connector: *mut drm_connector,
    supported_colorspaces: u32,
) -> i32 {
    let colorspaces: u32 = if supported_colorspaces != 0 {
        supported_colorspaces & unsafe { hdmi_colorspaces }
    } else {
        unsafe { hdmi_colorspaces }
    };
    drm_mode_create_colorspace_property(connector, colorspaces)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_hdmi_colorspace_property_596: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, u32) -> i32>, *mut ()>(
        Some(drm_mode_create_hdmi_colorspace_property),
    )
};

/// drm_mode_create_dp_colorspace_property - create dp colorspace property
/// @connector: connector to create the Colorspace property on.
/// @supported_colorspaces: bitmap of supported color spaces
///
/// Called by a driver the first time it's needed, must be attached to desired
/// DP connectors.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_dp_colorspace_property")]
extern "C" fn drm_mode_create_dp_colorspace_property(
    connector: *mut drm_connector,
    supported_colorspaces: u32,
) -> i32 {
    let colorspaces: u32 = if supported_colorspaces != 0 {
        supported_colorspaces & unsafe { dp_colorspaces }
    } else {
        unsafe { dp_colorspaces }
    };
    drm_mode_create_colorspace_property(connector, colorspaces)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_dp_colorspace_property_597: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, u32) -> i32>, *mut ()>(
        Some(drm_mode_create_dp_colorspace_property),
    )
};

/// drm_mode_create_content_type_property - create content type property
/// @dev: DRM device
///
/// Called by a driver the first time it's needed, must be attached to desired
/// connectors.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_content_type_property")]
extern "C" fn drm_mode_create_content_type_property(dev: *mut drm_device) -> i32 {
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.content_type_property },
    ) {
        return 0;
    }
    unsafe {
        (*dev).mode_config.content_type_property = drm_property_create_enum(
            dev,
            0u32,
            c"content type".as_ptr() as *const u8,
            core::ptr::addr_of!(drm_content_type_enum_list.0)
                as *const drm_prop_enum_list,
            ARRAY_SIZE__50!() as i32,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.content_type_property },
    ) {
        return ENOMEM.wrapping_neg();
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_content_type_property_598: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device) -> i32>, *mut ()>(
        Some(drm_mode_create_content_type_property),
    )
};

/// drm_mode_create_suggested_offset_properties - create suggests offset properties
/// @dev: DRM device
///
/// Create the suggested x/y offset property for connectors.
///
/// Returns:
/// 0 on success or a negative error code on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_suggested_offset_properties")]
extern "C" fn drm_mode_create_suggested_offset_properties(dev: *mut drm_device) -> i32 {
    if !::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.suggested_x_property },
    )
        && !::slate_support::opaque_is_null(
            unsafe { (*dev).mode_config.suggested_y_property },
        ) {
        return 0;
    }
    unsafe {
        (*dev).mode_config.suggested_x_property = drm_property_create_range(
            dev,
            DRM_MODE_PROP_IMMUTABLE as u32,
            c"suggested X".as_ptr() as *const u8,
            0u64,
            0xffffffffu64,
        );
        (*dev).mode_config.suggested_y_property = drm_property_create_range(
            dev,
            DRM_MODE_PROP_IMMUTABLE as u32,
            c"suggested Y".as_ptr() as *const u8,
            0u64,
            0xffffffffu64,
        );
    }
    if ::slate_support::opaque_is_null(
        unsafe { (*dev).mode_config.suggested_x_property },
    )
        || ::slate_support::opaque_is_null(
            unsafe { (*dev).mode_config.suggested_y_property },
        ) {
        return ENOMEM.wrapping_neg();
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_suggested_offset_properties_599: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device) -> i32>, *mut ()>(
        Some(drm_mode_create_suggested_offset_properties),
    )
};

/// drm_connector_set_path_property - set tile property on connector
/// @connector: connector to set property on.
/// @path: path to use for property; must not be NULL.
///
/// This creates a property to expose to userspace to specify a
/// connector path. This is mainly used for DisplayPort MST where
/// connectors have a topology and we want to allow userspace to give
/// them more meaningful names.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_path_property")]
extern "C" fn drm_connector_set_path_property(
    connector: *mut drm_connector,
    path: *const u8,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut ret: i32 = 0;
    ret = unsafe {
        drm_property_replace_global_blob(
            dev,
            core::ptr::addr_of_mut!((*connector).path_blob_ptr),
            strlen(path).wrapping_add(1),
            path as *const (),
            core::ptr::addr_of_mut!((*connector).base),
            (*dev).mode_config.path_property,
        )
    };
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_path_property_600: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, *const u8) -> i32>, *mut ()>(
        Some(drm_connector_set_path_property),
    )
};

/// drm_connector_set_tile_property - set tile property on connector
/// @connector: connector to set property on.
///
/// This looks up the tile information for a connector, and creates a
/// property for userspace to parse if it exists. The property is of
/// the form of 8 integers using ':' as a separator.
/// This is used for dual port tiled displays with DisplayPort SST
/// or DisplayPort MST connectors.
///
/// Returns:
/// Zero on success, errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_tile_property")]
extern "C" fn drm_connector_set_tile_property(connector: *mut drm_connector) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut tile: __SlateAlign16<[u8; 256]> = __SlateAlign16([0u8; 256]);
    let mut ret: i32 = 0;
    if !unsafe { (*connector).has_tile } {
        ret = unsafe {
            drm_property_replace_global_blob(
                dev,
                core::ptr::addr_of_mut!((*connector).tile_blob_ptr),
                0u64,
                core::ptr::null::<()>(),
                core::ptr::addr_of_mut!((*connector).base),
                (*dev).mode_config.tile_property,
            )
        };
        return ret;
    }
    unsafe {
        snprintf(
            tile.0.as_mut_ptr(),
            256u64,
            c"%d:%d:%d:%d:%d:%d:%d:%d".as_ptr() as *const u8,
            (*(*connector).tile_group).id,
            (*connector).tile_is_single_monitor as i32,
            (*connector).num_h_tile as i32,
            (*connector).num_v_tile as i32,
            (*connector).tile_h_loc as i32,
            (*connector).tile_v_loc as i32,
            (*connector).tile_h_size as i32,
            (*connector).tile_v_size as i32,
        )
    };
    ret = unsafe {
        drm_property_replace_global_blob(
            dev,
            core::ptr::addr_of_mut!((*connector).tile_blob_ptr),
            strlen(tile.0.as_mut_ptr() as *const u8).wrapping_add(1),
            tile.0.as_mut_ptr() as *const (),
            core::ptr::addr_of_mut!((*connector).base),
            (*dev).mode_config.tile_property,
        )
    };
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_tile_property_601: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_set_tile_property),
    )
};

/// drm_connector_set_link_status_property - Set link status property of a connector
/// @connector: drm connector
/// @link_status: new value of link status property (0: Good, 1: Bad)
///
/// In usual working scenario, this link status property will always be set to
/// "GOOD". If something fails during or after a mode set, the kernel driver
/// may set this link status property to "BAD". The caller then needs to send a
/// hotplug uevent for userspace to re-check the valid modes through
/// GET_CONNECTOR_IOCTL and retry modeset.
///
/// Note: Drivers cannot rely on userspace to support this property and
/// issue a modeset. As such, they may choose to handle issues (like
/// re-training a link) without userspace's intervention.
///
/// The reason for adding this property is to handle link training failures, but
/// it is not limited to DP or link training. For example, if we implement
/// asynchronous setcrtc, this property can be used to report any failures in that.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_link_status_property")]
extern "C" fn drm_connector_set_link_status_property(
    connector: *mut drm_connector,
    link_status: u64,
) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    unsafe {
        drm_modeset_lock(
            core::ptr::addr_of_mut!((*dev).mode_config.connection_mutex),
            core::ptr::null_mut::<drm_modeset_acquire_ctx>(),
        )
    };
    unsafe {
        (*(*connector).state).link_status = link_status as u32;
    }
    unsafe {
        drm_modeset_unlock(core::ptr::addr_of_mut!((*dev).mode_config.connection_mutex))
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_link_status_property_602: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, u64)>, *mut ()>(
        Some(drm_connector_set_link_status_property),
    )
};

/// drm_connector_attach_max_bpc_property - attach "max bpc" property
/// @connector: connector to attach max bpc property on.
/// @min: The minimum bit depth supported by the connector.
/// @max: The maximum bit depth supported by the connector.
///
/// This is used to add support for limiting the bit depth on a connector.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_max_bpc_property")]
extern "C" fn drm_connector_attach_max_bpc_property(
    connector: *mut drm_connector,
    min: i32,
    max: i32,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut prop: *mut drm_property = core::ptr::null_mut();
    prop = unsafe { (*connector).max_bpc_property };
    if ::slate_support::opaque_is_null(prop) {
        prop = unsafe {
            drm_property_create_range(
                dev,
                0u32,
                c"max bpc".as_ptr() as *const u8,
                min as u64,
                max as u64,
            )
        };
        if ::slate_support::opaque_is_null(prop) {
            return ENOMEM.wrapping_neg();
        }
        unsafe {
            (*connector).max_bpc_property = prop;
        }
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            prop,
            max as u64,
        )
    };
    unsafe {
        (*(*connector).state).max_requested_bpc = max as u8;
        (*(*connector).state).max_bpc = max as u8;
    }
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_max_bpc_property_603: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, i32, i32) -> i32>, *mut ()>(
        Some(drm_connector_attach_max_bpc_property),
    )
};

/// drm_connector_attach_hdr_output_metadata_property - attach "HDR_OUTPUT_METADATA" property
/// @connector: connector to attach the property on.
///
/// This is used to allow the userspace to send HDR Metadata to the
/// driver.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_hdr_output_metadata_property")]
extern "C" fn drm_connector_attach_hdr_output_metadata_property(
    connector: *mut drm_connector,
) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let prop: *mut drm_property = unsafe {
        (*dev).mode_config.hdr_output_metadata_property
    };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            prop,
            0u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_hdr_output_metadata_property_604: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_attach_hdr_output_metadata_property),
    )
};

/// drm_connector_attach_broadcast_rgb_property - attach "Broadcast RGB" property
/// @connector: connector to attach the property on.
///
/// This is used to add support for forcing the RGB range on a connector
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_broadcast_rgb_property")]
extern "C" fn drm_connector_attach_broadcast_rgb_property(
    connector: *mut drm_connector,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut prop: *mut drm_property = core::ptr::null_mut();
    prop = unsafe { (*connector).broadcast_rgb_property };
    if ::slate_support::opaque_is_null(prop) {
        prop = unsafe {
            drm_property_create_enum(
                dev,
                DRM_MODE_PROP_ENUM as u32,
                c"Broadcast RGB".as_ptr() as *const u8,
                core::ptr::addr_of!(broadcast_rgb_names.0) as *const drm_prop_enum_list,
                ARRAY_SIZE__90!() as i32,
            )
        };
        if ::slate_support::opaque_is_null(prop) {
            return EINVAL.wrapping_neg();
        }
        unsafe {
            (*connector).broadcast_rgb_property = prop;
        }
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            prop,
            DRM_HDMI_BROADCAST_RGB_AUTO as u64,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_broadcast_rgb_property_605: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_attach_broadcast_rgb_property),
    )
};

/// drm_connector_attach_colorspace_property - attach "Colorspace" property
/// @connector: connector to attach the property on.
///
/// This is used to allow the userspace to signal the output colorspace
/// to the driver.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_colorspace_property")]
extern "C" fn drm_connector_attach_colorspace_property(
    connector: *mut drm_connector,
) -> i32 {
    let prop: *mut drm_property = unsafe { (*connector).colorspace_property };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            prop,
            DRM_MODE_COLORIMETRY_DEFAULT as u64,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_colorspace_property_606: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector) -> i32>, *mut ()>(
        Some(drm_connector_attach_colorspace_property),
    )
};

// DOC: Color format
//
// The connector "color format" property allows userspace to request a specific
// color model on the output of the connector. Not all values listed by the
// property are guaranteed to work for every sink; rather, it is an optimistic
// listing of color formats that the source could output depending on
// circumstances.
//
// Whether it actually can output a certain color format is determined during
// the atomic check phase. Consequently, a userspace application that sets the
// color format to a value other than "AUTO" should check whether its atomic
// commit succeeded.
//
// Possible values for "color format":
//
// "AUTO":
// 	The driver or display protocol helpers should pick a suitable color
// 	format. All implementations of a specific display protocol will behave
// 	the same way with "AUTO", but different display protocols do not
// 	necessarily have the same "AUTO" semantics.
//
// 	For HDMI connectors, "AUTO" picks RGB, but falls back to YUV 4:2:0 if
// 	the bandwidth required for full-scale RGB is not available, or the mode
// 	is YUV 4:2:0-only, as long as the mode, source, and sink all support
// 	YUV 4:2:0.
// "RGB":
// 	RGB output format. The quantization range (limited/full) depends on the
// 	value of the "Broadcast RGB" property if it is present on the connector.
// "YUV 4:4:4":
// 	YUV 4:4:4 (a.k.a. YCbCr 4:4:4) output format. Chroma is not subsampled.
// 	The quantization range defaults to limited.
// "YUV 4:2:2":
// 	YUV 4:2:2 (a.k.a. YCbCr 4:2:2) output format. Chroma has half the
// 	horizontal resolution of Luma. The quantization range defaults to
// 	limited.
// "YUV 4:2:0":
// 	YUV 4:2:0 (a.k.a. YCbCr 4:2:0) output format. Chroma has half the
// 	horizontal and vertical resolution of Luma. The quantization range
// 	defaults to limited.
//
// A sink may only support some color formats in specific modes and at specific
// bit depths. The atomic modesetting API should be used to set a working
// configuration in one go, as an unsupported combination of parameters is
// rejected.
/// drm_connector_attach_color_format_property - create and attach color format property
/// @connector: connector to create the color format property on
/// @supported_color_formats: bitmask of bit-shifted &enum drm_output_color_format
///                           values the connector supports
///
/// Called by a driver to create a color format property. The property is
/// attached to the connector automatically on success.
///
/// @supported_color_formats should only include color formats the connector
/// type can actually support.
///
/// Returns:
/// 0 on success, negative errno on error
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_color_format_property")]
extern "C" fn drm_connector_attach_color_format_property(
    connector: *mut drm_connector,
    mut supported_color_formats: u64,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let mut enum_list: __SlateAlign16<[drm_prop_enum_list; 5]> = __SlateAlign16(
        [drm_prop_enum_list::ZERO; 5],
    );
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(enum_list.0) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 80usize) };
    }
    let mut i: u32 = 0;
    let mut fmt: u64 = 0;
    if !::slate_support::opaque_is_null(unsafe { (*connector).color_format_property }) {
        return 0;
    }
    if supported_color_formats == 0 {
        unsafe {
            dev_printk_index_wrap!(
                __drm_to_dev(dev as *const drm_device),
                c"[drm] *ERROR* No supported color formats provided on [CONNECTOR:%d:%s]\n"
                    .as_ptr() as *mut u8,
                (*connector).base.id,
                (*connector).name
            );
        }
        return EINVAL.wrapping_neg();
    }
    if supported_color_formats
        & !GENMASK__6!((DRM_OUTPUT_COLOR_FORMAT_COUNT as i32).wrapping_sub(1), 0i32)
        != 0 {
        unsafe {
            dev_printk_index_wrap!(
                __drm_to_dev(dev as *const drm_device),
                c"[drm] *ERROR* Unknown color formats provided on [CONNECTOR:%d:%s]\n"
                    .as_ptr() as *mut u8,
                (*connector).base.id,
                (*connector).name
            );
        }
        return EINVAL.wrapping_neg();
    }
    match unsafe { (*connector).connector_type } {
        11 | 12 => {
            if supported_color_formats & (!unsafe { hdmi_colorformats } as u64) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        __drm_to_dev(dev as *const drm_device),
                        c"[drm] *ERROR* Color formats not allowed for HDMI on [CONNECTOR:%d:%s]\n"
                            .as_ptr() as *mut u8,
                        (*connector).base.id,
                        (*connector).name
                    );
                }
                return EINVAL.wrapping_neg();
            }
        }
        10 | 14 => {
            if supported_color_formats & (!unsafe { dp_colorformats } as u64) != 0 {
                unsafe {
                    dev_printk_index_wrap!(
                        __drm_to_dev(dev as *const drm_device),
                        c"[drm] *ERROR* Color formats not allowed for DP on [CONNECTOR:%d:%s]\n"
                            .as_ptr() as *mut u8,
                        (*connector).base.id,
                        (*connector).name
                    );
                }
                return EINVAL.wrapping_neg();
            }
        }
        _ => {}
    }
    enum_list.0[0].name = c"AUTO".as_ptr() as *const u8;
    enum_list.0[0].r#type = DRM_CONNECTOR_COLOR_FORMAT_AUTO as i32;
    fmt = 0;
    loop {
        fmt = find_next_bit(
            core::ptr::addr_of_mut!(supported_color_formats) as *const u64,
            DRM_OUTPUT_COLOR_FORMAT_COUNT as u64,
            fmt,
        );
        if fmt >= (DRM_OUTPUT_COLOR_FORMAT_COUNT as u64) {
            break;
        }
        '__slate_continue_6: {
            match fmt {
                0 => {
                    let __v1: u32 = i.wrapping_add(1);
                    i = __v1;
                    enum_list.0[__v1 as usize].r#type = DRM_CONNECTOR_COLOR_FORMAT_RGB444
                        as i32;
                }
                1 => {
                    let __v3: u32 = i.wrapping_add(1);
                    i = __v3;
                    enum_list.0[__v3 as usize].r#type = DRM_CONNECTOR_COLOR_FORMAT_YCBCR444
                        as i32;
                }
                2 => {
                    let __v4: u32 = i.wrapping_add(1);
                    i = __v4;
                    enum_list.0[__v4 as usize].r#type = DRM_CONNECTOR_COLOR_FORMAT_YCBCR422
                        as i32;
                }
                3 => {
                    let __v5: u32 = i.wrapping_add(1);
                    i = __v5;
                    enum_list.0[__v5 as usize].r#type = DRM_CONNECTOR_COLOR_FORMAT_YCBCR420
                        as i32;
                }
                _ => {
                    unsafe {
                        dev_printk_index_wrap__3!(
                            __drm_to_dev(dev as *const drm_device),
                            c"[drm] Unknown supported format %ld on [CONNECTOR:%d:%s]\n"
                                .as_ptr() as *mut u8,
                            fmt,
                            (*connector).base.id,
                            (*connector).name
                        );
                    }
                    break '__slate_continue_6;
                }
            }
            enum_list.0[i as usize].name = drm_hdmi_connector_get_output_format_name(
                fmt as u32,
            );
        }
        fmt = fmt.wrapping_add(1);
    }
    unsafe {
        (*connector).color_format_property = drm_property_create_enum(
            dev,
            DRM_MODE_PROP_ENUM as u32,
            c"color format".as_ptr() as *const u8,
            enum_list.0.as_mut_ptr() as *const drm_prop_enum_list,
            i.wrapping_add(1) as i32,
        );
    }
    if ::slate_support::opaque_is_null(unsafe { (*connector).color_format_property }) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*connector).color_format_property,
            DRM_CONNECTOR_COLOR_FORMAT_AUTO as u64,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_color_format_property_607: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, u64) -> i32>, *mut ()>(
        Some(drm_connector_attach_color_format_property),
    )
};

/// drm_connector_atomic_hdr_metadata_equal - checks if the hdr metadata changed
/// @old_state: old connector state to compare
/// @new_state: new connector state to compare
///
/// This is used by HDR-enabled drivers to test whether the HDR metadata
/// have changed between two different connector state (and thus probably
/// requires a full blown mode change).
///
/// Returns:
/// True if the metadata are equal, False otherwise
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_atomic_hdr_metadata_equal")]
extern "C" fn drm_connector_atomic_hdr_metadata_equal(
    old_state: *mut drm_connector_state,
    new_state: *mut drm_connector_state,
) -> bool {
    let old_blob: *mut drm_property_blob = unsafe { (*old_state).hdr_output_metadata };
    let new_blob: *mut drm_property_blob = unsafe { (*new_state).hdr_output_metadata };
    if ::slate_support::opaque_is_null(old_blob)
        || ::slate_support::opaque_is_null(new_blob) {
        return old_blob == new_blob;
    }
    if unsafe { (*old_blob).length != (*new_blob).length } {
        return false;
    }
    (unsafe {
        memcmp(
            (*old_blob).data as *const (),
            (*new_blob).data as *const (),
            (*old_blob).length,
        )
    }) == 0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_atomic_hdr_metadata_equal_608: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector_state, *mut drm_connector_state) -> bool>, *mut ()>(
        Some(drm_connector_atomic_hdr_metadata_equal),
    )
};

/// drm_connector_set_vrr_capable_property - sets the variable refresh rate
/// capable property for a connector
/// @connector: drm connector
/// @capable: True if the connector is variable refresh rate capable
///
/// Should be used by atomic drivers to update the indicated support for
/// variable refresh rate over a connector.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_vrr_capable_property")]
extern "C" fn drm_connector_set_vrr_capable_property(
    connector: *mut drm_connector,
    capable: bool,
) {
    if ::slate_support::opaque_is_null(unsafe { (*connector).vrr_capable_property }) {
        return;
    }
    unsafe {
        drm_object_property_set_value(
            core::ptr::addr_of_mut!((*connector).base),
            (*connector).vrr_capable_property,
            capable as u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_vrr_capable_property_609: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, bool)>, *mut ()>(
        Some(drm_connector_set_vrr_capable_property),
    )
};

/// drm_connector_set_panel_orientation - sets the connector's panel_orientation
/// @connector: connector for which to set the panel-orientation property.
/// @panel_orientation: drm_panel_orientation value to set
///
/// This function sets the connector's panel_orientation and attaches
/// a "panel orientation" property to the connector.
///
/// Calling this function on a connector where the panel_orientation has
/// already been set is a no-op (e.g. the orientation has been overridden with
/// a kernel commandline option).
///
/// It is allowed to call this function with a panel_orientation of
/// DRM_MODE_PANEL_ORIENTATION_UNKNOWN, in which case it is a no-op.
///
/// The function shouldn't be called in panel after drm is registered (i.e.
/// drm_dev_register() is called in drm).
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_panel_orientation")]
extern "C" fn drm_connector_set_panel_orientation(
    connector: *mut drm_connector,
    panel_orientation: i32,
) -> i32 {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let info: *mut drm_display_info = unsafe {
        core::ptr::addr_of_mut!((*connector).display_info)
    };
    let mut prop: *mut drm_property = core::ptr::null_mut();
    // Already set?
    if (unsafe { (*info).panel_orientation }) != DRM_MODE_PANEL_ORIENTATION_UNKNOWN {
        return 0;
    }
    // Don't attach the property if the orientation is unknown
    if panel_orientation == DRM_MODE_PANEL_ORIENTATION_UNKNOWN {
        return 0;
    }
    unsafe {
        (*info).panel_orientation = panel_orientation;
    }
    prop = unsafe { (*dev).mode_config.panel_orientation_property };
    if ::slate_support::opaque_is_null(prop) {
        prop = unsafe {
            drm_property_create_enum(
                dev,
                DRM_MODE_PROP_IMMUTABLE as u32,
                c"panel orientation".as_ptr() as *const u8,
                core::ptr::addr_of!(drm_panel_orientation_enum_list.0)
                    as *const drm_prop_enum_list,
                ARRAY_SIZE__52!() as i32,
            )
        };
        if ::slate_support::opaque_is_null(prop) {
            return ENOMEM.wrapping_neg();
        }
        unsafe {
            (*dev).mode_config.panel_orientation_property = prop;
        }
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            prop,
            (*info).panel_orientation as u64,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_panel_orientation_610: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, i32) -> i32>, *mut ()>(
        Some(drm_connector_set_panel_orientation),
    )
};

/// drm_connector_set_panel_orientation_with_quirk - set the
/// 	connector's panel_orientation after checking for quirks
/// @connector: connector for which to init the panel-orientation property.
/// @panel_orientation: drm_panel_orientation value to set
/// @width: width in pixels of the panel, used for panel quirk detection
/// @height: height in pixels of the panel, used for panel quirk detection
///
/// Like drm_connector_set_panel_orientation(), but with a check for platform
/// specific (e.g. DMI based) quirks overriding the passed in panel_orientation.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_panel_orientation_with_quirk")]
extern "C" fn drm_connector_set_panel_orientation_with_quirk(
    connector: *mut drm_connector,
    mut panel_orientation: i32,
    width: i32,
    height: i32,
) -> i32 {
    let mut orientation_quirk: i32 = 0;
    orientation_quirk = unsafe { drm_get_panel_orientation_quirk(width, height) };
    if orientation_quirk != DRM_MODE_PANEL_ORIENTATION_UNKNOWN {
        panel_orientation = orientation_quirk;
    }
    drm_connector_set_panel_orientation(connector, panel_orientation)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_panel_orientation_with_quirk_611: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, i32, i32, i32) -> i32>, *mut ()>(
        Some(drm_connector_set_panel_orientation_with_quirk),
    )
};

/// drm_connector_set_orientation_from_panel -
/// 	set the connector's panel_orientation from panel's callback.
/// @connector: connector for which to init the panel-orientation property.
/// @panel: panel that can provide orientation information.
///
/// Drm drivers should call this function before drm_dev_register().
/// Orientation is obtained from panel's .get_orientation() callback.
///
/// Returns:
/// Zero on success, negative errno on failure.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_set_orientation_from_panel")]
extern "C" fn drm_connector_set_orientation_from_panel(
    connector: *mut drm_connector,
    panel: *mut drm_panel,
) -> i32 {
    let orientation: i32 = if !::slate_support::opaque_is_null(panel)
        && !::slate_support::opaque_is_null(unsafe { (*panel).funcs })
        && (unsafe { (*(*panel).funcs).get_orientation }) != None {
        unsafe { (*(*panel).funcs).get_orientation.unwrap()(panel) }
    } else {
        DRM_MODE_PANEL_ORIENTATION_UNKNOWN
    };
    drm_connector_set_panel_orientation(connector, orientation)
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_set_orientation_from_panel_612: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_panel) -> i32>, *mut ()>(
        Some(drm_connector_set_orientation_from_panel),
    )
};

static privacy_screen_enum: __SlateAlign16<[drm_prop_enum_list; 4]> = __SlateAlign16(
    [
        drm_prop_enum_list {
            r#type: PRIVACY_SCREEN_DISABLED as i32,
            name: c"Disabled".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: PRIVACY_SCREEN_ENABLED as i32,
            name: c"Enabled".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: PRIVACY_SCREEN_DISABLED_LOCKED as i32,
            name: c"Disabled-locked".as_ptr() as *const u8,
        },
        drm_prop_enum_list {
            r#type: PRIVACY_SCREEN_ENABLED_LOCKED as i32,
            name: c"Enabled-locked".as_ptr() as *const u8,
        },
    ],
);

/// drm_connector_create_privacy_screen_properties - create the drm connecter's
///    privacy-screen properties.
/// @connector: connector for which to create the privacy-screen properties
///
/// This function creates the "privacy-screen sw-state" and "privacy-screen
/// hw-state" properties for the connector. They are not attached.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_create_privacy_screen_properties")]
extern "C" fn drm_connector_create_privacy_screen_properties(
    connector: *mut drm_connector,
) {
    if !::slate_support::opaque_is_null(
        unsafe { (*connector).privacy_screen_sw_state_property },
    ) {
        return;
    }
    // Note sw-state only supports the first 2 values of the enum
    unsafe {
        (*connector).privacy_screen_sw_state_property = drm_property_create_enum(
            (*connector).dev,
            DRM_MODE_PROP_ENUM as u32,
            c"privacy-screen sw-state".as_ptr() as *const u8,
            core::ptr::addr_of!(privacy_screen_enum.0) as *const drm_prop_enum_list,
            2i32,
        );
        (*connector).privacy_screen_hw_state_property = drm_property_create_enum(
            (*connector).dev,
            (DRM_MODE_PROP_IMMUTABLE | DRM_MODE_PROP_ENUM) as u32,
            c"privacy-screen hw-state".as_ptr() as *const u8,
            core::ptr::addr_of!(privacy_screen_enum.0) as *const drm_prop_enum_list,
            ARRAY_SIZE__37!() as i32,
        );
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_create_privacy_screen_properties_613: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_create_privacy_screen_properties),
    )
};

/// drm_connector_attach_privacy_screen_properties - attach the drm connecter's
///    privacy-screen properties.
/// @connector: connector on which to attach the privacy-screen properties
///
/// This function attaches the "privacy-screen sw-state" and "privacy-screen
/// hw-state" properties to the connector. The initial state of both is set
/// to "Disabled".
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_privacy_screen_properties")]
extern "C" fn drm_connector_attach_privacy_screen_properties(
    connector: *mut drm_connector,
) {
    if ::slate_support::opaque_is_null(
        unsafe { (*connector).privacy_screen_sw_state_property },
    ) {
        return;
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*connector).privacy_screen_sw_state_property,
            PRIVACY_SCREEN_DISABLED as u64,
        )
    };
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            (*connector).privacy_screen_hw_state_property,
            PRIVACY_SCREEN_DISABLED as u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_privacy_screen_properties_614: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_attach_privacy_screen_properties),
    )
};

fn drm_connector_update_privacy_screen_properties(
    connector: *mut drm_connector,
    set_sw_state: bool,
) {
    let mut sw_state: u32 = 0;
    let mut hw_state: u32 = 0;
    drm_privacy_screen_get_state(
        unsafe { (*connector).privacy_screen },
        &mut sw_state,
        &mut hw_state,
    );
    if set_sw_state {
        unsafe {
            (*(*connector).state).privacy_screen_sw_state = sw_state;
        }
    }
    unsafe {
        drm_object_property_set_value(
            core::ptr::addr_of_mut!((*connector).base),
            (*connector).privacy_screen_hw_state_property,
            hw_state as u64,
        )
    };
}

#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_privacy_screen_notifier")]
extern "C" fn drm_connector_privacy_screen_notifier(
    nb: *mut notifier_block,
    action: u64,
    data: *mut (),
) -> i32 {
    let connector: *mut drm_connector = container_of__35!(nb, drm_connector);
    let dev: *mut drm_device = unsafe { (*connector).dev };
    unsafe {
        drm_modeset_lock(
            core::ptr::addr_of_mut!((*dev).mode_config.connection_mutex),
            core::ptr::null_mut::<drm_modeset_acquire_ctx>(),
        )
    };
    drm_connector_update_privacy_screen_properties(connector, true);
    unsafe {
        drm_modeset_unlock(core::ptr::addr_of_mut!((*dev).mode_config.connection_mutex))
    };
    unsafe {
        drm_sysfs_connector_property_event(
            connector,
            (*connector).privacy_screen_sw_state_property,
        )
    };
    unsafe {
        drm_sysfs_connector_property_event(
            connector,
            (*connector).privacy_screen_hw_state_property,
        )
    };
    NOTIFY_DONE
}

/// drm_connector_attach_privacy_screen_provider - attach a privacy-screen to
///    the connector
/// @connector: connector to attach the privacy-screen to
/// @priv: drm_privacy_screen to attach
///
/// Create and attach the standard privacy-screen properties and register
/// a generic notifier for generating sysfs-connector-status-events
/// on external changes to the privacy-screen status.
/// This function takes ownership of the passed in drm_privacy_screen and will
/// call drm_privacy_screen_put() on it when the connector is destroyed.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_privacy_screen_provider")]
extern "C" fn drm_connector_attach_privacy_screen_provider(
    connector: *mut drm_connector,
    r#priv: *mut drm_privacy_screen,
) {
    unsafe {
        (*connector).privacy_screen = r#priv;
        (*connector).privacy_screen_notifier.notifier_call = Some(
            drm_connector_privacy_screen_notifier,
        );
    }
    drm_connector_create_privacy_screen_properties(connector);
    drm_connector_update_privacy_screen_properties(connector, true);
    drm_connector_attach_privacy_screen_properties(connector);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_privacy_screen_provider_615: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector, *mut drm_privacy_screen)>, *mut ()>(
        Some(drm_connector_attach_privacy_screen_provider),
    )
};

/// drm_connector_update_privacy_screen - update connector's privacy-screen sw-state
/// @connector_state: connector-state to update the privacy-screen for
///
/// This function calls drm_privacy_screen_set_sw_state() on the connector's
/// privacy-screen.
///
/// If the connector has no privacy-screen, then this is a no-op.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_update_privacy_screen")]
extern "C" fn drm_connector_update_privacy_screen(
    connector_state: *const drm_connector_state,
) {
    let connector: *mut drm_connector = unsafe { (*connector_state).connector };
    let mut ret: i32 = 0;
    if ::slate_support::opaque_is_null(unsafe { (*connector).privacy_screen }) {
        return;
    }
    ret = unsafe {
        drm_privacy_screen_set_sw_state(
            (*connector).privacy_screen,
            (*connector_state).privacy_screen_sw_state,
        )
    };
    if ret != 0 {
        dev_printk_index_wrap__2!(
            __drm_to_dev(unsafe { (*connector).dev as *const drm_device }),
            c"[drm] *ERROR* Error updating privacy-screen sw_state\n".as_ptr() as *mut u8
        );
        return;
    }
    // The hw_state property value may have changed, update it.
    drm_connector_update_privacy_screen_properties(connector, false);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_update_privacy_screen_616: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const drm_connector_state)>, *mut ()>(
        Some(drm_connector_update_privacy_screen),
    )
};

#[unsafe(no_mangle)]
extern "C" fn drm_connector_set_obj_prop(
    obj: *mut drm_mode_object,
    property: *mut drm_property,
    value: u64,
) -> i32 {
    let mut ret: i32 = EINVAL.wrapping_neg();
    let connector: *mut drm_connector = obj_to_connector!(obj);
    // Do DPMS ourselves
    if property == unsafe { (*(*connector).dev).mode_config.dpms_property } {
        ret = unsafe { (*(*connector).funcs).dpms.unwrap()(connector, value as i32) };
    } else {
        if (unsafe { (*(*connector).funcs).set_property }) != None {
            ret = unsafe {
                (*(*connector).funcs).set_property.unwrap()(connector, property, value)
            };
        }
    }
    if ret == 0 {
        unsafe {
            drm_object_property_set_value(
                core::ptr::addr_of_mut!((*connector).base),
                property,
                value,
            )
        };
    }
    ret
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_property_set_ioctl")]
extern "C" fn drm_connector_property_set_ioctl(
    dev: *mut drm_device,
    data: *mut (),
    file_priv: *mut drm_file,
) -> i32 {
    let conn_set_prop: *mut drm_mode_connector_set_property = data
        as *mut drm_mode_connector_set_property;
    let mut obj_set_prop: drm_mode_obj_set_property = {
        let mut __t0: drm_mode_obj_set_property = unsafe { core::mem::zeroed() };
        __t0.value = unsafe { (*conn_set_prop).value };
        __t0.prop_id = unsafe { (*conn_set_prop).prop_id };
        __t0.obj_id = unsafe { (*conn_set_prop).connector_id };
        __t0.obj_type = DRM_MODE_OBJECT_CONNECTOR;
        __t0
    };
    // It does all the locking and checking we need
    unsafe {
        drm_mode_obj_set_property_ioctl(
            dev,
            core::ptr::addr_of_mut!(obj_set_prop) as *mut (),
            file_priv,
        )
    }
}

fn drm_connector_get_encoder(connector: *mut drm_connector) -> *mut drm_encoder {
    // For atomic drivers only state objects are synchronously updated and
    // protected by modeset locks, so check those first.
    if !::slate_support::opaque_is_null(unsafe { (*connector).state }) {
        return unsafe { (*(*connector).state).best_encoder };
    }
    unsafe { (*connector).encoder }
}

fn drm_mode_expose_to_userspace(
    mode: *const drm_display_mode,
    modes: *const list_head,
    file_priv: *const drm_file,
) -> bool {
    // If user-space hasn't configured the driver to expose the stereo 3D
    // modes, don't expose them.
    if !unsafe { (*file_priv).stereo_allowed } && drm_mode_is_stereo(mode) {
        return false;
    }
    // If user-space hasn't configured the driver to expose the modes
    // with aspect-ratio, don't expose them. However if such a mode
    // is unique, let it be exposed, but reset the aspect-ratio flags
    // while preparing the list of user-modes.
    if !unsafe { (*file_priv).aspect_ratio_allowed } {
        let mut mode_itr: *const drm_display_mode = core::ptr::null();
        mode_itr = list_first_entry__12!(modes);
        while list_entry_is_head__2!(mode_itr, modes, head) == 0 {
            if unsafe {
                (*mode_itr).expose_to_userspace
                    && drm_mode_match(
                        mode_itr,
                        mode,
                        (DRM_MODE_MATCH_TIMINGS | DRM_MODE_MATCH_CLOCK
                            | DRM_MODE_MATCH_FLAGS | DRM_MODE_MATCH_3D_FLAGS) as u32,
                    )
            } {
                return false;
            }
            mode_itr = list_next_entry__14!(mode_itr, head);
        }
    }
    true
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_getconnector")]
extern "C" fn drm_mode_getconnector(
    dev: *mut drm_device,
    data: *mut (),
    file_priv: *mut drm_file,
) -> i32 {
    let out_resp: *mut drm_mode_get_connector = data as *mut drm_mode_get_connector;
    let mut connector: *mut drm_connector = core::ptr::null_mut();
    let mut encoder: *mut drm_encoder = core::ptr::null_mut();
    let mut mode: *mut drm_display_mode = core::ptr::null_mut();
    let mut mode_count: i32 = 0;
    let mut encoders_count: i32 = 0;
    let mut ret: i32 = 0;
    let mut copied: i32 = 0;
    let mut u_mode: drm_mode_modeinfo = drm_mode_modeinfo::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(u_mode) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 68usize) };
    }
    let mut mode_ptr: *mut drm_mode_modeinfo = core::ptr::null_mut();
    let mut encoder_ptr: *mut u32 = core::ptr::null_mut();
    let mut is_current_master: bool = false;
    if !drm_core_check_feature(dev as *const drm_device, DRIVER_MODESET) {
        return EOPNOTSUPP.wrapping_neg();
    }
    unsafe {
        memset(
            core::ptr::addr_of_mut!(u_mode) as *mut (),
            0i32,
            core::mem::size_of::<drm_mode_modeinfo>() as u64,
        )
    };
    connector = drm_connector_lookup(
        dev,
        file_priv,
        unsafe { (*out_resp).connector_id },
    );
    if ::slate_support::opaque_is_null(connector) {
        return ENOENT.wrapping_neg();
    }
    encoders_count = unsafe { hweight32!((*connector).possible_encoders) as i32 };
    '__slate_break_1: {
        if (unsafe { (*out_resp).count_encoders }) >= (encoders_count as u32)
            && encoders_count != 0 {
            copied = 0;
            encoder_ptr = unsafe { ((*out_resp).encoders_ptr as u64) as *mut u32 };
            encoder = unsafe {
                list_first_entry__2!(
                    core::ptr::addr_of_mut!((*(*connector).dev).mode_config.encoder_list)
                )
            };
            while (unsafe {
                list_entry_is_head!(
                    encoder,
                    core::ptr::addr_of_mut!((*(*connector).dev).mode_config.encoder_list),
                    head
                )
            }) == 0 {
                if (unsafe { (*connector).possible_encoders })
                    & drm_encoder_mask(encoder as *const drm_encoder) == 0 {} else {
                    let mut __v3: i64;
                    might_fault();
                    let mut __v4: i64;
                    let mut __ret_pu: i32 = 0;
                    let mut __ptr_pu: *mut () = core::ptr::null_mut();
                    let mut __val_pu: u32 = 0;
                    let mut __x: u32 = unsafe { (*encoder).base.id };
                    let __ptr: *mut u32 = encoder_ptr.wrapping_offset(copied as isize);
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
                    __v4 = __ret_pu as i64;
                    __v3 = __v4;
                    if __v3 != 0 {
                        ret = EFAULT.wrapping_neg();
                        break '__slate_break_1;
                    }
                    copied = copied.wrapping_add(1);
                }
                encoder = list_next_entry__3!(encoder, head);
            }
        }
        unsafe {
            (*out_resp).count_encoders = encoders_count as u32;
            (*out_resp).connector_id = (*connector).base.id;
            (*out_resp).connector_type = (*connector).connector_type as u32;
            (*out_resp).connector_type_id = (*connector).connector_type_id as u32;
        }
        is_current_master = unsafe { drm_is_current_master(file_priv) };
        unsafe { mutex_lock(core::ptr::addr_of_mut!((*dev).mode_config.mutex)) };
        if (unsafe { (*out_resp).count_modes }) == 0 {
            if is_current_master {
                unsafe {
                    (*(*connector).funcs).fill_modes
                        .unwrap()(
                        connector,
                        (*dev).mode_config.max_width,
                        (*dev).mode_config.max_height,
                    )
                };
            } else {
                unsafe {
                    drm_dbg_kms!(
                        dev,
                        c"User-space requested a forced probe on [CONNECTOR:%d:%s] but is not the DRM master, demoting to read-only probe\n"
                            .as_ptr() as *mut u8,
                        (*connector).base.id,
                        (*connector).name
                    );
                }
            }
        }
        unsafe {
            (*out_resp).mm_width = (*connector).display_info.width_mm;
            (*out_resp).mm_height = (*connector).display_info.height_mm;
            (*out_resp).subpixel = (*connector).display_info.subpixel_order;
            (*out_resp).connection = (*connector).status;
        }
        // delayed so we get modes regardless of pre-fill_modes state
        mode = unsafe {
            list_first_entry__4!(core::ptr::addr_of_mut!((*connector).modes))
        };
        while (unsafe {
            list_entry_is_head!(mode, core::ptr::addr_of_mut!((*connector).modes), head)
        }) == 0 {
            let __ret_warn_on: i32 = unsafe { (*mode).expose_to_userspace as i32 };
            if unlikely!(__ret_warn_on) != 0 {
                let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
                unsafe {
                    core::arch::asm!(
                        "617: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 617b - ., 3; .popsection\n# {0}",
                        const 617i32,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                        sym __slate_asm_string_drm_mode_getconnector_8,
                        sym __slate_asm_string_drm_mode_getconnector_9,
                        const 3561i32,
                        const 2305i32,
                        const 16u64,
                        options(nostack, att_syntax),
                    );
                    core::arch::asm!(
                        "618: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 618b - ., 4; .popsection\n# {0}",
                        const 618i32,
                        options(nostack, att_syntax),
                    );
                }
            }
            (__ret_warn_on != 0) as i64;
            if drm_mode_expose_to_userspace(
                mode as *const drm_display_mode,
                unsafe {
                    core::ptr::addr_of_mut!((*connector).modes) as *const list_head
                },
                file_priv as *const drm_file,
            ) {
                unsafe {
                    (*mode).expose_to_userspace = true;
                }
                mode_count = mode_count.wrapping_add(1);
            }
            mode = list_next_entry!(mode, head);
        }
        // This ioctl is called twice, once to determine how much space is
        // needed, and the 2nd time to fill it.
        if (unsafe { (*out_resp).count_modes }) >= (mode_count as u32)
            && mode_count != 0 {
            copied = 0;
            mode_ptr = unsafe {
                ((*out_resp).modes_ptr as u64) as *mut drm_mode_modeinfo
            };
            mode = unsafe {
                list_first_entry__4!(core::ptr::addr_of_mut!((*connector).modes))
            };
            while (unsafe {
                list_entry_is_head!(
                    mode,
                    core::ptr::addr_of_mut!((*connector).modes),
                    head
                )
            }) == 0 {
                if unsafe { (*mode).expose_to_userspace } {
                    // Clear the tag for the next time around
                    unsafe {
                        (*mode).expose_to_userspace = false;
                    }
                    unsafe {
                        drm_mode_convert_to_umode(
                            core::ptr::addr_of_mut!(u_mode),
                            mode as *const drm_display_mode,
                        )
                    };
                    // Reset aspect ratio flags of user-mode, if modes with
                    // aspect-ratio are not supported.
                    if !unsafe { (*file_priv).aspect_ratio_allowed } {
                        u_mode.flags &= !DRM_MODE_FLAG_PIC_AR_MASK as u32;
                    }
                    if copy_to_user(
                        mode_ptr.wrapping_offset(copied as isize) as *mut (),
                        core::ptr::addr_of_mut!(u_mode) as *const (),
                        core::mem::size_of::<drm_mode_modeinfo>() as u64,
                    ) != 0 {
                        ret = EFAULT.wrapping_neg();
                        // Clear the tag for the rest of
                        // the modes for the next time around.
                        mode = list_next_entry!(mode, head);
                        while (unsafe {
                            list_entry_is_head!(
                                mode,
                                core::ptr::addr_of_mut!((*connector).modes),
                                head
                            )
                        }) == 0 {
                            unsafe {
                                (*mode).expose_to_userspace = false;
                            }
                            mode = list_next_entry!(mode, head);
                        }
                        unsafe {
                            mutex_unlock(
                                core::ptr::addr_of_mut!((*dev).mode_config.mutex),
                            )
                        };
                        break '__slate_break_1;
                    }
                    copied = copied.wrapping_add(1);
                }
                mode = list_next_entry!(mode, head);
            }
        } else {
            // Clear the tag for the next time around
            mode = unsafe {
                list_first_entry__4!(core::ptr::addr_of_mut!((*connector).modes))
            };
            while (unsafe {
                list_entry_is_head!(
                    mode,
                    core::ptr::addr_of_mut!((*connector).modes),
                    head
                )
            }) == 0 {
                unsafe {
                    (*mode).expose_to_userspace = false;
                }
                mode = list_next_entry!(mode, head);
            }
        }
        unsafe {
            (*out_resp).count_modes = mode_count as u32;
        }
        unsafe { mutex_unlock(core::ptr::addr_of_mut!((*dev).mode_config.mutex)) };
        unsafe {
            drm_modeset_lock(
                core::ptr::addr_of_mut!((*dev).mode_config.connection_mutex),
                core::ptr::null_mut::<drm_modeset_acquire_ctx>(),
            )
        };
        encoder = drm_connector_get_encoder(connector);
        if !::slate_support::opaque_is_null(encoder) {
            unsafe {
                (*out_resp).encoder_id = (*encoder).base.id;
            }
        } else {
            unsafe {
                (*out_resp).encoder_id = 0;
            }
        }
        // Only grab properties after probing, to make sure EDID and other
        // properties reflect the latest status.
        ret = unsafe {
            drm_mode_object_get_properties(
                core::ptr::addr_of_mut!((*connector).base),
                (*file_priv).atomic,
                (*file_priv).plane_color_pipeline,
                ((*out_resp).props_ptr as u64) as *mut u32,
                ((*out_resp).prop_values_ptr as u64) as *mut u64,
                core::ptr::addr_of_mut!((*out_resp).count_props),
            )
        };
        unsafe {
            drm_modeset_unlock(
                core::ptr::addr_of_mut!((*dev).mode_config.connection_mutex),
            )
        };
    }
    drm_connector_put(connector);
    ret
}

/// drm_connector_find_by_fwnode - Find a connector based on the associated fwnode
/// @fwnode: fwnode for which to find the matching drm_connector
///
/// This functions looks up a drm_connector based on its associated fwnode. When
/// a connector is found a reference to the connector is returned. The caller must
/// call drm_connector_put() to release this reference when it is done with the
/// connector.
///
/// Returns: A reference to the found connector or an ERR_PTR().
#[unsafe(no_mangle)]
extern "C" fn drm_connector_find_by_fwnode(
    fwnode: *mut fwnode_handle,
) -> *mut drm_connector {
    let mut connector: *mut drm_connector = core::ptr::null_mut();
    let mut found: *mut drm_connector = ERR_PTR(ENODEV.wrapping_neg() as i64)
        as *mut drm_connector;
    if ::slate_support::opaque_is_null(fwnode) {
        return ERR_PTR(ENODEV.wrapping_neg() as i64) as *mut drm_connector;
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(connector_list_lock)) };
    connector = list_first_entry__22!(core::ptr::addr_of_mut!(connector_list));
    while list_entry_is_head!(
        connector,
        core::ptr::addr_of_mut!(connector_list),
        global_connector_list_entry
    ) == 0 {
        if (unsafe { (*connector).fwnode }) == fwnode
            || !::slate_support::opaque_is_null(unsafe { (*connector).fwnode })
                && (unsafe { (*(*connector).fwnode).secondary }) == fwnode {
            drm_connector_get(connector);
            found = connector;
            break;
        }
        connector = list_next_entry__29!(connector, global_connector_list_entry);
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(connector_list_lock)) };
    found
}

/// drm_connector_oob_hotplug_event - Report out-of-band hotplug event to connector
/// @connector_fwnode: fwnode_handle to report the event on
/// @status: hot plug detect logical state
///
/// On some hardware a hotplug event notification may come from outside the display
/// driver / device. An example of this is some USB Type-C setups where the hardware
/// muxes the DisplayPort data and aux-lines but does not pass the altmode HPD
/// status bit to the GPU's DP HPD pin.
///
/// This function can be used to report these out-of-band events after obtaining
/// a drm_connector reference through calling drm_connector_find_by_fwnode().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_oob_hotplug_event")]
extern "C" fn drm_connector_oob_hotplug_event(
    connector_fwnode: *mut fwnode_handle,
    status: u32,
) {
    let mut connector: *mut drm_connector = core::ptr::null_mut();
    connector = drm_connector_find_by_fwnode(connector_fwnode);
    if IS_ERR(connector as *const ()) {
        return;
    }
    if (unsafe { (*(*connector).funcs).oob_hotplug_event }) != None {
        unsafe { (*(*connector).funcs).oob_hotplug_event.unwrap()(connector, status) };
    }
    drm_connector_put(connector);
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_oob_hotplug_event_619: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut fwnode_handle, u32)>, *mut ()>(
        Some(drm_connector_oob_hotplug_event),
    )
};

/// drm_connector_get_color_format - Return connector color format of @conn_state
/// @conn_state: pointer to the &struct drm_connector_state to go check
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_get_color_format")]
extern "C" fn drm_connector_get_color_format(
    conn_state: *const drm_connector_state,
) -> u32 {
    let connector: *mut drm_connector = unsafe { (*conn_state).connector };
    if (unsafe { (*(*connector).funcs).color_format }) != None {
        return unsafe { (*(*connector).funcs).color_format.unwrap()(conn_state) };
    }
    unsafe { (*conn_state).color_format }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_get_color_format_620: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*const drm_connector_state) -> u32>, *mut ()>(
        Some(drm_connector_get_color_format),
    )
};

// DOC: Tile group
//
// Tile groups are used to represent tiled monitors with a unique integer
// identifier. Tiled monitors using DisplayID v1.3 have a unique 8-byte handle,
// we store this in a tile group, so we have a common identifier for all tiles
// in a monitor group. The property is called "TILE". Drivers can manage tile
// groups using drm_mode_create_tile_group(), drm_mode_put_tile_group() and
// drm_mode_get_tile_group(). But this is only needed for internal panels where
// the tile group information is exposed through a non-standard way.
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_tile_group_free")]
extern "C" fn drm_tile_group_free(kref: *mut kref) {
    let tg: *mut drm_tile_group = container_of__6!(kref, drm_tile_group);
    let dev: *mut drm_device = unsafe { (*tg).dev };
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex)) };
    unsafe {
        idr_remove(core::ptr::addr_of_mut!((*dev).mode_config.tile_idr), (*tg).id as u64)
    };
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex)) };
    unsafe { kfree(tg as *const ()) };
}

/// drm_mode_put_tile_group - drop a reference to a tile group.
/// @dev: DRM device
/// @tg: tile group to drop reference to.
///
/// drop reference to tile group and free if 0.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_put_tile_group")]
extern "C" fn drm_mode_put_tile_group(dev: *mut drm_device, tg: *mut drm_tile_group) {
    kref_put(
        unsafe { core::ptr::addr_of_mut!((*tg).refcount) },
        Some(drm_tile_group_free),
    );
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_put_tile_group_621: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *mut drm_tile_group)>, *mut ()>(
        Some(drm_mode_put_tile_group),
    )
};

/// drm_mode_get_tile_group - get a reference to an existing tile group
/// @dev: DRM device
/// @topology_id: 9-byte unique ID per monitor.
///
/// Use the unique bytes to get a reference to an existing tile group.
///
/// RETURNS:
/// tile group or NULL if not found.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_get_tile_group")]
extern "C" fn drm_mode_get_tile_group(
    dev: *mut drm_device,
    topology_id: *const u8,
) -> *mut drm_tile_group {
    let mut tg: *mut drm_tile_group = core::ptr::null_mut();
    let mut id: i32 = 0;
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex)) };
    id = 0;
    loop {
        let __v0: *mut drm_tile_group = unsafe {
            idr_get_next(
                core::ptr::addr_of_mut!((*dev).mode_config.tile_idr),
                core::ptr::addr_of_mut!(id),
            ) as *mut drm_tile_group
        };
        tg = __v0;
        if ::slate_support::opaque_is_null(__v0) {
            break;
        }
        if (unsafe {
            memcmp(
                (*tg).group_data.as_mut_ptr() as *const (),
                topology_id as *const (),
                core::mem::size_of::<[u8; 9]>() as u64,
            )
        }) == 0 {
            if kref_get_unless_zero(unsafe { core::ptr::addr_of_mut!((*tg).refcount) })
                == 0 {
                tg = core::ptr::null_mut::<drm_tile_group>();
            }
            unsafe {
                mutex_unlock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex))
            };
            return tg;
        }
        id = (id as u32).wrapping_add(1) as i32;
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex)) };
    core::ptr::null_mut::<drm_tile_group>()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_get_tile_group_622: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *const u8) -> *mut drm_tile_group>, *mut ()>(
        Some(drm_mode_get_tile_group),
    )
};

/// drm_mode_create_tile_group - create a tile group from a displayid description
/// @dev: DRM device
/// @topology_id: 9-byte unique ID per monitor.
///
/// Create a tile group for the unique monitor, and get a unique
/// identifier for the tile group.
///
/// RETURNS:
/// new tile group or NULL.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_mode_create_tile_group")]
extern "C" fn drm_mode_create_tile_group(
    dev: *mut drm_device,
    topology_id: *const u8,
) -> *mut drm_tile_group {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut tg: *mut drm_tile_group = core::ptr::null_mut();
    let mut ret: i32 = 0;
    let mut __v0: *mut drm_tile_group;
    let __obj_size: u64 = size_mul(core::mem::size_of::<drm_tile_group>() as u64, 1u64);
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
    __v0 = __v1 as *mut drm_tile_group;
    tg = __v0;
    if ::slate_support::opaque_is_null(tg) {
        return core::ptr::null_mut::<drm_tile_group>();
    }
    kref_init(unsafe { core::ptr::addr_of_mut!((*tg).refcount) });
    unsafe {
        memcpy(
            (*tg).group_data.as_mut_ptr() as *mut (),
            topology_id as *const (),
            core::mem::size_of::<[u8; 9]>() as u64,
        )
    };
    unsafe {
        (*tg).dev = dev;
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex)) };
    ret = unsafe {
        idr_alloc(
            core::ptr::addr_of_mut!((*dev).mode_config.tile_idr),
            tg as *mut (),
            1i32,
            0i32,
            GFP_KERNEL!(),
        )
    };
    if ret >= 0 {
        unsafe {
            (*tg).id = ret;
        }
    } else {
        unsafe { kfree(tg as *const ()) };
        tg = core::ptr::null_mut::<drm_tile_group>();
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!((*dev).mode_config.idr_mutex)) };
    tg
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_mode_create_tile_group_623: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_device, *const u8) -> *mut drm_tile_group>, *mut ()>(
        Some(drm_mode_create_tile_group),
    )
};

/// drm_connector_attach_panel_type_property - attaches panel type property
/// @connector: connector to attach the property on.
///
/// This is used to add support for panel type detection.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.drm_connector.drm_connector_attach_panel_type_property")]
extern "C" fn drm_connector_attach_panel_type_property(connector: *mut drm_connector) {
    let dev: *mut drm_device = unsafe { (*connector).dev };
    let prop: *mut drm_property = unsafe { (*dev).mode_config.panel_type_property };
    if ::slate_support::opaque_is_null(prop) {
        return;
    }
    unsafe {
        drm_object_attach_property(
            core::ptr::addr_of_mut!((*connector).base),
            prop,
            DRM_MODE_PANEL_TYPE_UNKNOWN as u64,
        )
    };
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_drm_connector_attach_panel_type_property_624: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut drm_connector)>, *mut ()>(
        Some(drm_connector_attach_panel_type_property),
    )
};

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_drm_connector_add_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_drm_connector_add_4: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_attach_encoder_1: [u8; 1] = *b"\0";

static __slate_asm_string_drm_connector_attach_encoder_2: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_attach_scaling_mode_property_2: [u8; 1] = *b"\0";

static __slate_asm_string_drm_connector_attach_scaling_mode_property_3: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_cleanup_1: [u8; 1] = *b"\0";

static __slate_asm_string_drm_connector_cleanup_11: [u8; 1] = *b"\0";

static __slate_asm_string_drm_connector_cleanup_12: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_cleanup_2: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_dynamic_init_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_drm_connector_dynamic_init_4: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_dynamic_register_1: [u8; 1] = *b"\0";

static __slate_asm_string_drm_connector_dynamic_register_2: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_init_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_drm_connector_init_4: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_init_only_0: [u8; 1] = *b"\0";

static __slate_asm_string_drm_connector_init_only_1: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_connector_init_with_ddc_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_drm_connector_init_with_ddc_4: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drm_mode_getconnector_8: [u8; 1] = *b"\0";

static __slate_asm_string_drm_mode_getconnector_9: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_drmm_connector_init_3: [u8; 16] = *b"%s %s: [drm] %s\0";

static __slate_asm_string_drmm_connector_init_4: [u8; 61] = *b"/home/takashi/c-corpus/linux/drivers/gpu/drm/drm_connector.c\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";
