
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
//! linux/drivers/cdrom/cdrom.c
//!    Copyright (c) 1996, 1997 David A. van Leeuwen.
//!    Copyright (c) 1997, 1998 Erik Andersen <andersee@debian.org>
//!    Copyright (c) 1998, 1999 Jens Axboe <axboe@image.dk>
//!
//!    May be copied or modified under the terms of the GNU General Public
//!    License.  See linux/COPYING for more information.
//!
//!    Uniform CD-ROM driver for Linux.
//!    See Documentation/cdrom/cdrom-standard.rst for usage information.
//!
//!    The routines in the file provide a uniform interface between the
//!    software that uses CD-ROMs and the various low-level drivers that
//!    actually talk to the hardware. Suggestions are welcome.
//!    Patches that work are more welcome though.  ;-)
//!
//!  Revision History
//!  1.00  Date Unknown -- David van Leeuwen <david@tm.tno.nl>
//!  -- Initial version by David A. van Leeuwen. I don't have a detailed
//!   changelog for the 1.x series, David?
//!
//! 2.00  Dec  2, 1997 -- Erik Andersen <andersee@debian.org>
//!   -- New maintainer! As David A. van Leeuwen has been too busy to actively
//!   maintain and improve this driver, I am now carrying on the torch. If
//!   you have a problem with this driver, please feel free to contact me.
//!
//!   -- Added (rudimentary) sysctl interface. I realize this is really weak
//!   right now, and is _very_ badly implemented. It will be improved...
//!
//!   -- Modified CDROM_DISC_STATUS so that it is now incorporated into
//!   the Uniform CD-ROM driver via the cdrom_count_tracks function.
//!   The cdrom_count_tracks function helps resolve some of the false
//!   assumptions of the CDROM_DISC_STATUS ioctl, and is also used to check
//!   for the correct media type when mounting or playing audio from a CD.
//!
//!   -- Remove the calls to verify_area and only use the copy_from_user and
//!   copy_to_user stuff, since these calls now provide their own memory
//!   checking with the 2.1.x kernels.
//!
//!   -- Major update to return codes so that errors from low-level drivers
//!   are passed on through (thanks to Gerd Knorr for pointing out this
//!   problem).
//!
//!   -- Made it so if a function isn't implemented in a low-level driver,
//!   ENOSYS is now returned instead of EINVAL.
//!
//!   -- Simplified some complex logic so that the source code is easier to read.
//!
//!   -- Other stuff I probably forgot to mention (lots of changes).
//!
//! 2.01 to 2.11 Dec 1997-Jan 1998
//!   -- TO-DO!  Write changelogs for 2.01 to 2.12.
//!
//! 2.12  Jan  24, 1998 -- Erik Andersen <andersee@debian.org>
//!   -- Fixed a bug in the IOCTL_IN and IOCTL_OUT macros.  It turns out that
//!   copy_*_user does not return EFAULT on error, but instead returns the number
//!   of bytes not copied.  I was returning whatever non-zero stuff came back from
//!   the copy_*_user functions directly, which would result in strange errors.
//!
//! 2.13  July 17, 1998 -- Erik Andersen <andersee@debian.org>
//!   -- Fixed a bug in CDROM_SELECT_SPEED where you couldn't lower the speed
//!   of the drive.  Thanks to Tobias Ringstr|m <tori@prosolvia.se> for pointing
//!   this out and providing a simple fix.
//!   -- Fixed the procfs-unload-module bug with the fill_inode procfs callback.
//!   thanks to Andrea Arcangeli
//!   -- Fixed it so that the /proc entry now also shows up when cdrom is
//!   compiled into the kernel.  Before it only worked when loaded as a module.
//!
//!   2.14 August 17, 1998 -- Erik Andersen <andersee@debian.org>
//!   -- Fixed a bug in cdrom_media_changed and handling of reporting that
//!   the media had changed for devices that _don't_ implement media_changed.
//!   Thanks to Grant R. Guenther <grant@torque.net> for spotting this bug.
//!   -- Made a few things more pedanticly correct.
//!
//! 2.50 Oct 19, 1998 - Jens Axboe <axboe@image.dk>
//!   -- New maintainers! Erik was too busy to continue the work on the driver,
//!   so now Chris Zwilling <chris@cloudnet.com> and Jens Axboe <axboe@image.dk>
//!   will do their best to follow in his footsteps
//!
//!   2.51 Dec 20, 1998 - Jens Axboe <axboe@image.dk>
//!   -- Check if drive is capable of doing what we ask before blindly changing
//!   cdi->options in various ioctl.
//!   -- Added version to proc entry.
//!
//!   2.52 Jan 16, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Fixed an error in open_for_data where we would sometimes not return
//!   the correct error value. Thanks Huba Gaspar <huba@softcell.hu>.
//!   -- Fixed module usage count - usage was based on /proc/sys/dev
//!   instead of /proc/sys/dev/cdrom. This could lead to an oops when other
//!   modules had entries in dev. Feb 02 - real bug was in sysctl.c where
//!   dev would be removed even though it was used. cdrom.c just illuminated
//!   that bug.
//!
//!   2.53 Feb 22, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Fixup of several ioctl calls, in particular CDROM_SET_OPTIONS has
//!   been "rewritten" because capabilities and options aren't in sync. They
//!   should be...
//!   -- Added CDROM_LOCKDOOR ioctl. Locks the door and keeps it that way.
//!   -- Added CDROM_RESET ioctl.
//!   -- Added CDROM_DEBUG ioctl. Enable debug messages on-the-fly.
//!   -- Added CDROM_GET_CAPABILITY ioctl. This relieves userspace programs
//!   from parsing /proc/sys/dev/cdrom/info.
//!
//!   2.54 Mar 15, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Check capability mask from low level driver when counting tracks as
//!   per suggestion from Corey J. Scotts <cstotts@blue.weeg.uiowa.edu>.
//!
//!   2.55 Apr 25, 1999 - Jens Axboe <axboe@image.dk>
//!   -- autoclose was mistakenly checked against CDC_OPEN_TRAY instead of
//!   CDC_CLOSE_TRAY.
//!   -- proc info didn't mask against capabilities mask.
//!
//!   3.00 Aug 5, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Unified audio ioctl handling across CD-ROM drivers. A lot of the
//!   code was duplicated before. Drives that support the generic packet
//!   interface are now being fed packets from here instead.
//!   -- First attempt at adding support for MMC2 commands - for DVD and
//!   CD-R(W) drives. Only the DVD parts are in now - the interface used is
//!   the same as for the audio ioctls.
//!   -- ioctl cleanups. if a drive couldn't play audio, it didn't get
//!   a change to perform device specific ioctls as well.
//!   -- Defined CDROM_CAN(CDC_XXX) for checking the capabilities.
//!   -- Put in sysctl files for autoclose, autoeject, check_media, debug,
//!   and lock.
//!   -- /proc/sys/dev/cdrom/info has been updated to also contain info about
//!   CD-Rx and DVD capabilities.
//!   -- Now default to checking media type.
//!   -- CDROM_SEND_PACKET ioctl added. The infrastructure was in place for
//!   doing this anyway, with the generic_packet addition.
//!
//!   3.01 Aug 6, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Fix up the sysctl handling so that the option flags get set
//!   correctly.
//!   -- Fix up ioctl handling so the device specific ones actually get
//!   called :).
//!
//!   3.02 Aug 8, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Fixed volume control on SCSI drives (or others with longer audio
//!   page).
//!   -- Fixed a couple of DVD minors. Thanks to Andrew T. Veliath
//!   <andrewtv@usa.net> for telling me and for having defined the various
//!   DVD structures and ioctls in the first place! He designed the original
//!   DVD patches for ide-cd and while I rearranged and unified them, the
//!   interface is still the same.
//!
//!   3.03 Sep 1, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Moved the rest of the audio ioctls from the CD-ROM drivers here. Only
//!   CDROMREADTOCENTRY and CDROMREADTOCHDR are left.
//!   -- Moved the CDROMREADxxx ioctls in here.
//!   -- Defined the cdrom_get_last_written and cdrom_get_next_block as ioctls
//!   and exported functions.
//!   -- Erik Andersen <andersen@xmission.com> modified all SCMD_ commands
//!   to now read GPCMD_ for the new generic packet interface. All low level
//!   drivers are updated as well.
//!   -- Various other cleanups.
//!
//!   3.04 Sep 12, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Fixed a couple of possible memory leaks (if an operation failed and
//!   we didn't free the buffer before returning the error).
//!   -- Integrated Uniform CD Changer handling from Richard Sharman
//!   <rsharman@pobox.com>.
//!   -- Defined CD_DVD and CD_CHANGER log levels.
//!   -- Fixed the CDROMREADxxx ioctls.
//!   -- CDROMPLAYTRKIND uses the GPCMD_PLAY_AUDIO_MSF command - too few
//!   drives supported it. We lose the index part, however.
//!   -- Small modifications to accommodate opens of /dev/hdc1, required
//!   for ide-cd to handle multisession discs.
//!   -- Export cdrom_mode_sense and cdrom_mode_select.
//!   -- init_cdrom_command() for setting up a cgc command.
//!
//!   3.05 Oct 24, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Changed the interface for CDROM_SEND_PACKET. Before it was virtually
//!   impossible to send the drive data in a sensible way.
//!   -- Lowered stack usage in mmc_ioctl(), dvd_read_disckey(), and
//!   dvd_read_manufact.
//!   -- Added setup of write mode for packet writing.
//!   -- Fixed CDDA ripping with cdda2wav - accept much larger requests of
//!   number of frames and split the reads in blocks of 8.
//!
//!   3.06 Dec 13, 1999 - Jens Axboe <axboe@image.dk>
//!   -- Added support for changing the region of DVD drives.
//!   -- Added sense data to generic command.
//!
//!   3.07 Feb 2, 2000 - Jens Axboe <axboe@suse.de>
//!   -- Do same "read header length" trick in cdrom_get_disc_info() as
//!   we do in cdrom_get_track_info() -- some drive don't obey specs and
//!   fail if they can't supply the full Mt Fuji size table.
//!   -- Deleted stuff related to setting up write modes. It has a different
//!   home now.
//!   -- Clear header length in mode_select unconditionally.
//!   -- Removed the register_disk() that was added, not needed here.
//!
//!   3.08 May 1, 2000 - Jens Axboe <axboe@suse.de>
//!   -- Fix direction flag in setup_send_key and setup_report_key. This
//!   gave some SCSI adapters problems.
//!   -- Always return -EROFS for write opens
//!   -- Convert to module_init/module_exit style init and remove some
//!   of the #ifdef MODULE stuff
//!   -- Fix several dvd errors - DVD_LU_SEND_ASF should pass agid,
//!   DVD_HOST_SEND_RPC_STATE did not set buffer size in cdb, and
//!   dvd_do_auth passed uninitialized data to drive because init_cdrom_command
//!   did not clear a 0 sized buffer.
//!
//!   3.09 May 12, 2000 - Jens Axboe <axboe@suse.de>
//!   -- Fix Video-CD on SCSI drives that don't support READ_CD command. In
//!   that case switch block size and issue plain READ_10 again, then switch
//!   back.
//!
//!   3.10 Jun 10, 2000 - Jens Axboe <axboe@suse.de>
//!   -- Fix volume control on CD's - old SCSI-II drives now use their own
//!   code, as doing MODE6 stuff in here is really not my intention.
//!   -- Use READ_DISC_INFO for more reliable end-of-disc.
//!
//!   3.11 Jun 12, 2000 - Jens Axboe <axboe@suse.de>
//!   -- Fix bug in getting rpc phase 2 region info.
//!   -- Reinstate "correct" CDROMPLAYTRKIND
//!
//!    3.12 Oct 18, 2000 - Jens Axboe <axboe@suse.de>
//!   -- Use quiet bit on packet commands not known to work
//!
//!    3.20 Dec 17, 2003 - Jens Axboe <axboe@suse.de>
//!   -- Various fixes and lots of cleanups not listed :-)
//!   -- Locking fixes
//!   -- Mt Rainier support
//!   -- DVD-RAM write open fixes
//!
//!   Nov 5 2001, Aug 8 2002. Modified by Andy Polyakov
//!   <appro@fy.chalmers.se> to support MMC-3 compliant DVD+RW units.
//!
//!   Modified by Nigel Kukard <nkukard@lbsd.net> - support DVD+RW
//!   2.4.x patch by Andy Polyakov <appro@fy.chalmers.se>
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
//! Yes, this permits 64-bit accesses on 32-bit architectures. These will
//! actually be atomic in some cases (namely Armv7 + LPAE), but for others we
//! rely on the access being split into 2x32-bit accesses for a 32-bit quantity
//! (e.g. a virtual address) and a strong prevailing wind.
//! See linux/instrumentation.h
//! 64 bit
//! unused, was: #define EX_TYPE_COPY	 4
//! Begin/end of an instrumentation safe region
//! inhibit tail-call optimization
//! Call a function once. Similar to DO_ONCE(), but does not use jump label
//! patching via static keys.
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! These are for everybody (although not all archs will actually
//! discard it in modules)
//! warning conditions
//! LLVM integrated assembler cam merge adjacent string literals (like
//! C and GNU-as) passed to '.ascii', but not to '.asciz' and chokes on:
//!
//!   .asciz "MODULE_" "kvm" ;
//! The generic version tends to create spurious ENDBR instructions under
//! certain conditions.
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
//! Defines x86 CPU feature bits
//! This counts to 15. Any more, it will return 16th argument.
//! array_index_mask_nospec() - generate a mask that is ~0UL when the
//! 	bounds check succeeds and 0 otherwise
//! @idx: array element index
//! @sz: number of elements in array
//!
//! Returns:
//!     0 - (@idx < @sz)
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! LIST_HEAD_INIT - initialize a &struct list_head's links to point to itself
//! @name: name of the list_head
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
//! Operation not permitted
//! restart by calling sys_restart_syscall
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
//! We use the MSB for PREEMPT_NEED_RESCHED mostly because it is available.
//! Macros to retrieve the current execution context:
//!
//! in_nmi()		- We're in NMI context
//! in_hardirq()		- We're in hard IRQ context
//! in_serving_softirq()	- We're in softirq context
//! in_task()		- We're in task context
//! signal pending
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
//! Define the various spin_lock methods.  Note we define these
//! regardless of whether CONFIG_SMP or CONFIG_PREEMPTION are set. The
//! various methods are defined as nops in the case they are not
//! required.
//! Used in tsk->__state:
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
//! Desired design of maximum size and alignment (see RFC2553)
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
//! Must be a compile-time constant, so implement it as a macro
//! Resource type
//! Bits set in the VMA until the stack is in its final location
//! kunmap_local - Unmap a page mapped via kmap_local_page().
//! @__addr: An address within the page mapped
//!
//! @__addr can be any address within the mapped page.  Commonly it is the
//! address return from kmap_local_page(), but it can also include offsets.
//!
//! Unmapping should be done in the reverse order of the mapping.  See
//! kmap_local_page() for details.
//! Generate SD flag indexes
//! Maximum number of blkcg policies allowed to be registered concurrently.
//! Defined here to simplify include dependency.
//! Sizes of name fields. Unused at present.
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
// Concatenate two parameters, but allow them to be expanded beforehand.
// Prevent speculative execution past this barrier.
// Atomic operations are already serializing on x86
// net/core/page_pool.c
//
// page_pool uses additional free bits within this value to store data, see the
// definition of PP_DMA_INDEX_MASK in mm.h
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
// Try again
// Text file busy
// No space left on device
// Value too large for defined data type
// Operation not supported on transport endpoint
// Memory page has hardware error
// Operation is not supported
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
// Use these carefully: no type checking, and uses the arguments
// multiple times. Use for obvious constants only.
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
// Always evaluate the 'subclass' argument to avoid that the compiler
// warns about set-but-not-used variables when building with
// CONFIG_DEBUG_LOCK_ALLOC=n and with W=1.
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
// a shortcut which implies the use of the kernel's pgd, instead
// of a process's
// Resource extended types
// No address assigned yet
// Generate SD flag bits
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
macro_rules! ARRAY_SIZE__62 {
    () => {
        ((core::mem::size_of::<[ctl_table; 6]>() as u64)
                / (core::mem::size_of::<ctl_table>() as u64))
            .wrapping_add(__must_be_array__113!() as u64)
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

const BLK_OPEN_NDELAY: u32 = (1i32 << 3i32) as u32;

const BLK_OPEN_WRITE: u32 = (1i32 << 1i32) as u32;

macro_rules! BUGFLAG_TAINT {
    ($taint:expr) => {
        ($taint) << 8i32
    };
}

const CAP_SYS_ADMIN: i32 = 21i32;

const CDC_CD_RW: i32 = 0x4000i32;

const CDC_CD_R: i32 = 0x2000i32;

const CDC_CLOSE_TRAY: i32 = 0x1i32;

const CDC_DRIVE_STATUS: i32 = 0x800i32;

const CDC_DVD_RAM: i32 = 0x20000i32;

const CDC_DVD_R: i32 = 0x10000i32;

const CDC_DVD: i32 = 0x8000i32;

const CDC_GENERIC_PACKET: i32 = 0x1000i32;

const CDC_LOCK: i32 = 0x4i32;

const CDC_MCN: i32 = 0x40i32;

const CDC_MEDIA_CHANGED: i32 = 0x80i32;

const CDC_MO_DRIVE: i32 = 0x40000i32;

const CDC_MRW_W: i32 = 0x100000i32;

const CDC_MRW: i32 = 0x80000i32;

const CDC_MULTI_SESSION: i32 = 0x20i32;

const CDC_OPEN_TRAY: i32 = 0x2i32;

const CDC_PLAY_AUDIO: i32 = 0x100i32;

const CDC_RAM: i32 = 0x200000i32;

const CDC_RESET: i32 = 0x200i32;

const CDC_SELECT_DISC: i32 = 0x10i32;

const CDC_SELECT_SPEED: i32 = 0x8i32;

const CDDA_BPC_FULL: i32 = 2i32;

const CDDA_BPC_SINGLE: i32 = 1i32;

const CDDA_OLD: i32 = 0i32;

const CDF_HWDM: i32 = 0x0024i32;

const CDF_MRW: i32 = 0x0028i32;

const CDF_RWRT: i32 = 0x0020i32;

const CDM_MRW_BGFORMAT_ACTIVE: i32 = 2i32;

const CDM_MRW_BGFORMAT_INACTIVE: i32 = 1i32;

const CDO_AUTO_CLOSE: i32 = 0x1i32;

const CDO_AUTO_EJECT: i32 = 0x2i32;

const CDO_CHECK_TYPE: i32 = 0x10i32;

const CDO_LOCK: i32 = 0x8i32;

const CDO_USE_FFLAGS: i32 = 0x4i32;

const CDROMPLAYMSF: i32 = 0x5303i32;

const CDROMPLAYTRKIND: i32 = 0x5304i32;

const CDROMREADTOCENTRY: i32 = 0x5306i32;

const CDROMREADTOCHDR: i32 = 0x5305i32;

const CDROMRESUME: i32 = 0x5302i32;

const CDROMSTART: i32 = 0x5308i32;

const CDROMSUBCHNL: i32 = 0x530bi32;

const CDROMVOLCTRL: i32 = 0x530ai32;

const CDROMVOLREAD: i32 = 0x5313i32;

/// The (cdo->capability & ~cdi->mask & CDC_XXX) construct was used in
/// a lot of places. This macro makes the code more clear.
macro_rules! CDROM_CAN {
    ($type:expr, $cdi:expr) => {
        (unsafe { (*(*$cdi).ops).capability }) & !unsafe { (*$cdi).mask } & $type
    };
}

/// The (cdo->capability & ~cdi->mask & CDC_XXX) construct was used in
/// a lot of places. This macro makes the code more clear.
macro_rules! CDROM_CAN__2 {
    ($type:expr, $cdi:expr) => {
        (((unsafe { (*(*$cdi).ops).capability }) & !unsafe { (*$cdi).mask }) as u64)
            & $type
    };
}

const CDROM_DATA_TRACK: i32 = 0x04i32;

/// Another popular OS uses 7 seconds as the hard timeout for default
/// commands, so it is a good choice for us as well.
macro_rules! CDROM_DEF_TIMEOUT {
    () => {
        7i32.wrapping_mul(1000i32)
    };
}

const CDROM_LBA: i32 = 0x01i32;

const CDROM_LEADOUT: i32 = 0xaai32;

const CDROM_MSF: i32 = 0x02i32;

const CDSL_CURRENT: i32 = (!0u32 >> 1i32) as i32;

/// Special codes used when specifying changer slots.
macro_rules! CDSL_NONE {
    () => {
        ((!0u32 >> 1i32) as i32).wrapping_sub(1)
    };
}

const CDS_AUDIO: i32 = 100i32;

const CDS_DATA_1: i32 = 101i32;

const CDS_DISC_OK: i32 = 4i32;

const CDS_MIXED: i32 = 105i32;

const CDS_NO_DISC: i32 = 1i32;

const CDS_NO_INFO: i32 = 0i32;

const CDS_TRAY_OPEN: i32 = 2i32;

const CDS_XA_2_1: i32 = 103i32;

const CDS_XA_2_2: i32 = 104i32;

const CD_CHANGER: i32 = 0x40i32;

const CD_CLOSE: i32 = 0x10i32;

const CD_COUNT_TRACKS: i32 = 0x20i32;

const CD_DO_IOCTL: i32 = 0x4i32;

const CD_DVD: i32 = 0x80i32;

/// 2336
macro_rules! CD_FRAMESIZE_RAW0 {
    () => {
        2352i32.wrapping_sub(12i32).wrapping_sub(4)
    };
}

const CD_FRAMESIZE_RAW: i32 = 2352i32;

const CD_FRAMESIZE: i32 = 2048i32;

const CD_FRAMES: i32 = 75i32;

const CD_MSF_OFFSET: i32 = 150i32;

const CD_OPEN: i32 = 0x8i32;

const CD_REG_UNREG: i32 = 0x2i32;

const CD_SECS: i32 = 60i32;

const CD_WARNING: i32 = 0x1i32;

const CGC_DATA_NONE: i32 = 3i32;

const CGC_DATA_READ: i32 = 2i32;

const CGC_DATA_WRITE: i32 = 1i32;

const DVD_AUTH_ESTABLISHED: i32 = 5i32;

const DVD_AUTH_FAILURE: i32 = 6i32;

const DVD_LAYERS: i32 = 4i32;

const DVD_LU_SEND_KEY1: i32 = 2i32;

const E2BIG: i32 = 7i32;

const EACCES: i32 = 13i32;

const EBUSY: i32 = 16i32;

const EDRIVE_CANT_DO_THIS: i32 = 95i32;

const EFAULT: i32 = 14i32;

const EINVAL: i32 = 22i32;

const EIO: i32 = 5i32;

const EMEDIUMTYPE: i32 = 124i32;

const ENOMEDIUM: i32 = 123i32;

const ENOMEM: i32 = 12i32;

const ENOSYS: i32 = 38i32;

const ENOTTY: i32 = 25i32;

const EROFS: i32 = 30i32;

const GPCMD_CLOSE_TRACK: i32 = 0x5bi32;

const GPCMD_FLUSH_CACHE: i32 = 0x35i32;

const GPCMD_FORMAT_UNIT: i32 = 0x04i32;

const GPCMD_GET_CONFIGURATION: i32 = 0x46i32;

const GPCMD_GET_EVENT_STATUS_NOTIFICATION: i32 = 0x4ai32;

const GPCMD_LOAD_UNLOAD: i32 = 0xa6i32;

const GPCMD_MECHANISM_STATUS: i32 = 0xbdi32;

const GPCMD_MODE_SELECT_10: i32 = 0x55i32;

const GPCMD_MODE_SENSE_10: i32 = 0x5ai32;

const GPCMD_PAUSE_RESUME: i32 = 0x4bi32;

const GPCMD_PLAY_AUDIO_10: i32 = 0x45i32;

const GPCMD_PLAY_AUDIO_MSF: i32 = 0x47i32;

const GPCMD_READ_10: i32 = 0x28i32;

const GPCMD_READ_CD: i32 = 0xbei32;

const GPCMD_READ_DISC_INFO: i32 = 0x51i32;

const GPCMD_READ_DVD_STRUCTURE: i32 = 0xadi32;

const GPCMD_READ_SUBCHANNEL: i32 = 0x42i32;

const GPCMD_READ_TRACK_RZONE_INFO: i32 = 0x52i32;

const GPCMD_REPORT_KEY: i32 = 0xa4i32;

const GPCMD_SEND_KEY: i32 = 0xa3i32;

const GPCMD_START_STOP_UNIT: i32 = 0x1bi32;

const GPCMD_TEST_UNIT_READY: i32 = 0x00i32;

const GPMODE_ALL_PAGES: i32 = 0x3fi32;

const GPMODE_AUDIO_CTL_PAGE: i32 = 0x0ei32;

const GPMODE_VENDOR_PAGE: i32 = 0x00i32;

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

/// Maximum size for which we actually use a slab cache
macro_rules! KMALLOC_MAX_CACHE_SIZE {
    () => {
        1u64 << 12i32.wrapping_add(1i32)
    };
}

const KMALLOC_MIN_SIZE: i32 = 1i32 << 3i32;

const KMALLOC_SHIFT_LOW: i32 = 3i32;

const MEDIA_CHANGED_FLAG: i32 = 0x1i32;

const MRW_LBA_DMA: i32 = 0i32;

const MRW_MODE_PC_PRE1: i32 = 0x2ci32;

const MRW_MODE_PC: i32 = 0x03i32;

const NSEC_PER_MSEC: i64 = 1000000i64;

macro_rules! PASS_TOKEN_PARAMS {
    ($_size:expr) => {
        $_size
    };
}

const SIZE_MAX: u64 = !(0i32 as u64);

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

macro_rules! __must_be_array__113 {
    () => {
        core::mem::size_of::<__SlateRecord_cdrom_c_3688>() as i32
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
macro_rules! __native_word__4 {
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

macro_rules! __swab16 {
    ($x:expr) => {
        unsafe { __slate_intrinsic_1a0c079c71348b00(($x) as u16) as u16 }
    };
}

macro_rules! __swab32 {
    ($x:expr) => {
        unsafe { __slate_intrinsic_e94e9cf815168b51(($x) as u32) as u32 }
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

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
///
/// WARNING: any const qualifier of @ptr is lost.
/// Do not use container_of() in new code.
macro_rules! container_of__56 {
    ($ptr:expr) => {
        {
            let mut __v: *mut cdrom_device_info;
            __v = unsafe {
                (((($ptr) as *mut ()) as *const u8)
                    .wrapping_offset(-(offsetof__135!() as isize)) as *mut ())
                    as *mut cdrom_device_info
            };
            __v
        }
    };
}

macro_rules! copy_chal {
    ($dest:expr, $src:expr) => {
        unsafe {
            memcpy(
                ($dest) as *mut (),
                ($src) as *const (),
                core::mem::size_of::<[u8; 10]>() as u64,
            )
        };
    };
}

macro_rules! copy_key {
    ($dest:expr, $src:expr) => {
        unsafe {
            memcpy(
                ($dest) as *mut (),
                ($src) as *const (),
                core::mem::size_of::<[u8; 5]>() as u64,
            )
        };
    };
}

macro_rules! current_thread_info {
    () => {
        get_current() as *mut thread_info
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
macro_rules! instrument_put_user__6 {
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

/// Whether 'type' is a signed type or an unsigned type. Supports scalar types,
/// bool and also pointer types.
macro_rules! is_signed_type__3 {
    () => {
        (1i32.wrapping_neg() as i32) < 1i32
    };
}

macro_rules! kcsan_check_atomic_read_write {
    ($ptr:expr, $size:expr) => {
        kcsan_check_access($ptr, $size, 1i32 << 2i32 | 1i32 << 0i32 | 1i32 << 1i32);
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

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry__40 {
    ($ptr:expr) => {
        container_of__56!($ptr)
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
macro_rules! list_first_entry__17 {
    ($ptr:expr) => {
        unsafe { list_entry__40!((*$ptr).next) }
    };
}

/// list_next_entry - get the next element in list
/// @pos:	the type * to cursor
/// @member:	the name of the list_head within the struct.
macro_rules! list_next_entry__31 {
    ($pos:expr, $member:ident) => {
        unsafe { list_entry__40!((*$pos).$member.next) }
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

/// Dummy printk for disabled debugging statements to use whilst maintaining
/// gcc's format checking.
macro_rules! no_printk__2 {
    ($fmt:expr) => {
        let mut __v: i32;
        if 0i32 != 0i32 {
            unsafe { _printk(($fmt) as *const u8) };
        }
        __v = 0;
    };
}

macro_rules! offsetof__66 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_832, n_first_track) as u64
    };
}

macro_rules! offsetof__37 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_832, last_track_lsb) as u64
    };
}

macro_rules! offsetof__45 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_878, track_start) as u64
    };
}

macro_rules! offsetof__47 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_832, disc_type) as u64
    };
}

macro_rules! offsetof__110 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_878, next_writable) as u64
    };
}

macro_rules! offsetof__113 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_878, last_rec_address) as u64
    };
}

macro_rules! offsetof__119 {
    () => {
        core::mem::offset_of!(__SlateRecord_cdrom_h_878, track_size) as u64
    };
}

macro_rules! offsetof__135 {
    () => {
        core::mem::offset_of!(cdrom_device_info, list) as u64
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
macro_rules! printk {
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

macro_rules! register_sysctl {
    ($path:expr, $table:expr) => {
        unsafe { register_sysctl_sz(($path) as *const u8, $table, ARRAY_SIZE__62!()) }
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
    static kmsg_fops: file_operations;
    static mut current_task: *mut task_struct;
    static const_current_task: *mut task_struct;
    static mut sighand_cachep: *mut kmem_cache;
    static mut kmalloc_caches: [[*mut kmem_cache; 14]; 3];
    static param_ops_bool: kernel_param_ops;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn _printk(arg0: *const u8, ...) -> i32;
    fn __cmpxchg_wrong_size();
    fn __compiletime_assert_12();
    fn __compiletime_assert_15();
    fn __bad_size_call_parameter();
    fn __compiletime_assert_39();
    fn memdup_user(arg0: *const (), arg1: u64) -> *mut ();
    fn memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn memset(arg0: *mut (), arg1: i32, arg2: u64) -> *mut ();
    fn sprintf(arg0: *mut u8, arg1: *const u8, ...) -> i32;
    fn scnprintf(arg0: *mut u8, arg1: u64, arg2: *const u8, ...) -> i32;
    fn mutex_lock(arg0: *mut mutex);
    fn mutex_unlock(arg0: *mut mutex);
    fn ktime_get() -> i64;
    fn proc_dostring(
        arg0: *const ctl_table,
        arg1: i32,
        arg2: *mut (),
        arg3: *mut u64,
        arg4: *mut i64,
    ) -> i32;
    fn proc_dointvec(
        arg0: *const ctl_table,
        arg1: i32,
        arg2: *mut (),
        arg3: *mut u64,
        arg4: *mut i64,
    ) -> i32;
    fn register_sysctl_sz(
        arg0: *const u8,
        arg1: *const ctl_table,
        arg2: u64,
    ) -> *mut ctl_table_header;
    fn unregister_sysctl_table(arg0: *mut ctl_table_header);
    fn __bad_copy_from();
    fn __bad_copy_to();
    fn __copy_overflow(arg0: i32, arg1: u64);
    fn _copy_from_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn _copy_to_user(arg0: *mut (), arg1: *const (), arg2: u64) -> u64;
    fn capable(arg0: i32) -> bool;
    fn hrtimer_start_range_ns(arg0: *mut hrtimer, arg1: i64, arg2: u64, arg3: u32);
    fn __compiletime_assert_361();
    fn __compiletime_assert_386();
    fn kfree(arg0: *const ());
    fn __compiletime_assert_392();
    fn __builtin_unreachable();
    fn __kmalloc_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn __kmalloc_cache_noprof(arg0: *mut kmem_cache, arg1: u32, arg2: u64) -> *mut ();
    fn __kmalloc_large_noprof(arg0: u64, arg1: u32) -> *mut ();
    fn set_disk_ro(arg0: *mut gendisk, arg1: bool);
    fn invalidate_bdev(arg0: *mut block_device);
    fn __compiletime_assert_611();
    fn __compiletime_assert_613();
    fn __compiletime_assert_614();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.bswap.i16"]
    fn __slate_intrinsic_1a0c079c71348b00(arg0: u16) -> u16;
    #[link_name = "llvm.is.constant.i1"]
    fn __slate_intrinsic_1cfe0293d0a2af8d(arg0: bool) -> bool;
    #[link_name = "llvm.objectsize.i64.p0"]
    fn __slate_intrinsic_2913c0303de876b3(
        arg0: *const (),
        arg1: bool,
        arg2: bool,
        arg3: bool,
    ) -> u64;
    #[link_name = "llvm.bswap.i32"]
    fn __slate_intrinsic_e94e9cf815168b51(arg0: u32) -> u32;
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
struct static_call_site {
    addr: i32,
    key: i32,
}

// __ADDRESSABLE() is used to ensure the key symbol doesn't get stripped from
// the symbol table so that objtool can reference it when it generates the
// .static_call_sites section.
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

#[repr(C)]
#[derive(Clone, Copy)]
struct bug_entry {
    bug_addr_disp: i32,
    format_disp: i32,
    file_disp: i32,
    line: u16,
    flags: u16,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct __SlateRecord_instrumented_h_66 {
    x: i64,
}

#[inline(always)]
fn arch_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    // Note for KASAN: we deliberately don't use READ_ONCE_NOCHECK() here,
    // it's non-inlined function that increases binary size and stack usage.
    unsafe { __READ_ONCE!((*v).counter) }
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
fn raw_atomic_read(v: *const __SlateRecord_types_h_188) -> i32 {
    arch_atomic_read(v)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_bitmap {}

#[inline(always)]
fn raw_atomic_try_cmpxchg(
    v: *mut __SlateRecord_types_h_188,
    old: &mut i32,
    new: i32,
) -> bool {
    arch_atomic_try_cmpxchg(v, old, new)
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

#[inline(always)]
fn raw_atomic_add_unless(v: *mut __SlateRecord_types_h_188, a: i32, u: i32) -> bool {
    raw_atomic_fetch_add_unless(v, a, u) != u
}

fn kmsan_copy_to_user(to: *mut (), from: *const (), to_copy: u64, left: u64) {}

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
                    "8: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 8b - ., 3; .popsection\n# {0}",
                    const 8i32,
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
                    "9: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 9b - ., 4; .popsection\n# {0}",
                    const 9i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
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
#[inline(always)]
fn atomic_add_unless(v: *mut __SlateRecord_types_h_188, a: i32, u: i32) -> bool {
    kcsan_mb!();
    instrument_atomic_read_write(
        v as *const (),
        core::mem::size_of::<__SlateRecord_types_h_188>() as u64,
    );
    raw_atomic_add_unless(v, a, u)
}

// LIST_HEAD - definition of a &struct list_head with initialization values
// @name: name of the list_head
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
        unsafe { __compiletime_assert_12() };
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
        unsafe { __compiletime_assert_15() };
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

fn list_del(entry: *mut list_head) {
    __list_del_entry(entry);
    unsafe {
        (*entry).next = (((0x100i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
        (*entry).prev = (((0x122i32 as *mut ()) as *const u8)
            .wrapping_offset(_AC__2!() as isize) as *mut ()) as *mut list_head;
    }
}

fn list_is_head(list: *const list_head, head: *const list_head) -> i32 {
    (list == head) as i32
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
struct perf_event {}

#[inline(always)]
fn get_current() -> *mut task_struct {
    if IS_ENABLED!() != 0 {
        let mut __v0: *mut task_struct;
        if true {
            unsafe { __compiletime_assert_39() };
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
union __SlateRecord_smp_types_h_60 {
    u_flags: u32,
    a_flags: __SlateRecord_types_h_188,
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
struct pollfd {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_pgtable_types_h_295 {
    pgd: u64,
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
fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_spinlock_types_h_18 {
    rlock: raw_spinlock,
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
struct mutex_waiter {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_nodemask_types_h_17 {
    bits: [u64; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_pi_state {}

#[repr(C)]
#[derive(Clone, Copy)]
struct robust_list_head {}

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
    __slate_bits_0: __slate_bits::__SlateBits124U0,
    pkru: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct futex_private_hash {}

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
struct pid_namespace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct sem_undo_list {}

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
struct hrtimer_clock_base {}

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
struct seccomp_filter {}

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
struct plist_node {
    prio: i32,
    prio_list: list_head,
    node_list: list_head,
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
struct workqueue_struct {}

#[repr(C)]
#[derive(Clone, Copy)]
union sigval {
    sival_int: i32,
    sival_ptr: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rseq {}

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
struct kernel_siginfo {
    __slate_anon_0: __SlateRecord_signal_types_h_13,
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
struct __SlateRecord_unwind_deferred_types_h_28 {
    cpu: u32,
    cnt: u32,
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
struct audit_context {}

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
struct rseq_ids {
    __slate_anon_0: __SlateRecord_rseq_types_h_74,
    node_id: u32,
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
struct rseq_data {
    usrptr: *mut rseq,
    len: u32,
    sig: u32,
    event: rseq_event,
    ids: rseq_ids,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct seq_file {}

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
struct rq_flags {}

#[repr(C)]
#[derive(Clone, Copy)]
union unwind_task_id {
    __slate_anon_0: __SlateRecord_unwind_deferred_types_h_28,
    id: u64,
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
struct unwind_task_info {
    unwind_mask: __SlateRecord_types_h_195,
    cache: *mut unwind_cache,
    work: callback_head,
    id: unwind_task_id,
}

// Convenience macros for the sake of set_current_state:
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
union __SlateRecord_sched_h_826 {
    ipi_mask_ptr: *mut cpumask,
    ipi_mask_val: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct sched_class {}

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
    __slate_bits_0: __slate_bits::__SlateBits276U0,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_struct {}

// Number of contexts where an event can trigger:
//      task, softirq, hardirq, nmi.
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_q_node {
    next: *mut wake_q_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct user_namespace {}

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
    __slate_bits_0: __slate_bits::__SlateBits69U0,
    __slate_pad_65: [u8; 3],
    __slate_bits_1: __slate_bits::__SlateBits69U1,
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
    __slate_bits_2: __slate_bits::__SlateBits69U2,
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
// plug has ts that needs updating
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
union __SlateRecord_maple_tree_h_261 {
    ma_lock: spinlock,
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
struct rwsem_waiter {}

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
struct uprobe {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rcu_gp_seq {
    norm: u64,
    exp: u64,
}

// Defined as a macro as it is a very low level header included from
// areas that don't even know about current.  This gives the rcu_read_lock()
// nesting depth, but makes sense only if CONFIG_PREEMPT_RCU -- in other
// types of kernel builds, the rcu_read_lock() nesting depth is unknowable.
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

// Add a ktime_t variable and a scalar nanosecond value.
// res = kt + nsval:
// Subtract a scalar nanosecod from a ktime_t variable
// res = kt - nsval:
// Map the ktime_t to timespec conversion to ns_to_timespec function
fn ktime_to_ns(kt: i64) -> i64 {
    kt
}

fn ktime_divns(kt: i64, div: i64) -> i64 {
    // 32-bit implementation cannot handle negative divisors,
    // so catch them on 64bit as well.
    let __ret_warn_on: i32 = (div < 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "165: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 165b - ., 3; .popsection\n# {0}",
                const 165i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_ktime_divns_0,
                sym __slate_asm_string_ktime_divns_1,
                const 152i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "166: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 166b - ., 4; .popsection\n# {0}",
                const 166i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    kt / div
}

#[repr(C)]
#[derive(Clone, Copy)]
struct uprobe_xol_ops {}

fn ktime_to_ms(kt: i64) -> i64 {
    ktime_divns(kt, NSEC_PER_MSEC)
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
struct xol_area {}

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
struct ldt_struct {}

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
struct mem_cgroup {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hprobe {
    state: u32,
    srcu_scp: *mut srcu_ctr,
    uprobe: *mut uprobe,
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
struct return_consumer {
    cookie: u64,
    id: u64,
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
struct folio {
    __slate_anon_0: __SlateRecord_mm_types_h_406,
    __slate_anon_1: __SlateRecord_mm_types_h_451,
    __slate_anon_2: __SlateRecord_mm_types_h_483,
    __slate_anon_3: __SlateRecord_mm_types_h_497,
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
struct __SlateRecord_mm_types_h_701 {
    v: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct vm_userfaultfd_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct device_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct irq_domain {}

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
    __slate_bits_0: __slate_bits::__SlateBits401U0,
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
struct ctl_table_poll {
    event: __SlateRecord_types_h_188,
    wait: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct folio_queue {}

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
struct kmem_cache {}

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
struct mnt_idmap {}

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
struct assoc_array_ptr {}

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
struct key_type {}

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
struct __SlateRecord_uuid_h_19 {
    b: [u8; 16],
}

// The length of a UUID string ("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
// not including trailing NUL.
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
struct exception_table_entry {
    insn: i32,
    fixup: i32,
    data: i32,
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
struct keyring_index_key {
    hash: u64,
    __slate_anon_1: __SlateRecord_key_h_117,
    r#type: *mut key_type,
    domain_tag: *mut key_tag,
    description: *const u8,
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
union __SlateRecord_quota_h_69 {
    uid: __SlateRecord_uidgid_types_h_7,
    gid: __SlateRecord_uidgid_types_h_11,
    projid: __SlateRecord_projid_h_22,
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

fn task_pid_nr(tsk: *mut task_struct) -> i32 {
    unsafe { (*tsk).pid }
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
struct thread_group_cputimer {
    cputime_atomic: task_cputime_atomic,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct backing_dev_info {}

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
    __slate_bits_0: __slate_bits::__SlateBits279U0,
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
struct __SlateRecord_projid_h_22 {
    val: u32,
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
struct fs_context {}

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
struct fiemap_extent_info {}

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
struct quota_info {
    flags: u32,
    dqio_sem: rw_semaphore,
    files: [*mut inode; 3],
    info: [mem_dqinfo; 3],
    ops: [*const quota_format_ops; 3],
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
struct sb_writers {
    frozen: u16,
    freeze_kcount: i32,
    freeze_ucount: i32,
    freeze_owner: *const (),
    rw_sem: [percpu_rw_semaphore; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct posix_acl {}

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
struct lockref {
    __slate_anon_0: __SlateRecord_lockref_h_26,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct qstr {
    __slate_anon_0: __SlateRecord_dcache_h_50,
    name: *const u8,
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

// 192 bytes
#[repr(C)]
#[derive(Clone, Copy)]
union shortname_store {
    string: [u8; 40],
    words: [u64; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_uring_cmd {}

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
struct ns_common {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_open_node {}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_iattrs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct delayed_call {
    r#fn: Option<unsafe extern "C" fn(*mut ())>,
    arg: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct kernfs_root {}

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
    if !(__native_word__4!()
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
union __SlateRecord_kernfs_h_221 {
    dir: kernfs_elem_dir,
    symlink: kernfs_elem_symlink,
    attr: kernfs_elem_attr,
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
    __slate_bits_0: __slate_bits::__SlateBits569U0,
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
union __SlateRecord_moduleparam_h_89 {
    arg: *mut (),
    str: *const kparam_string,
    arr: *const kparam_array,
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
struct module_param_attrs {}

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
struct offset_ctx {
    mt: maple_tree,
    next_offset: u64,
}

fn in_x32_syscall() -> bool {
    false
}

fn in_32bit_syscall() -> bool {
    let __v0: bool = IS_ENABLED__2!() != 0
        && (unsafe { (*current_thread_info!()).status }) & 0x0002 != 0;
    __v0 || in_x32_syscall()
}

fn in_compat_syscall() -> bool {
    in_32bit_syscall()
}

// override the generic impl
#[repr(C)]
#[derive(Clone, Copy)]
struct wake_irq {}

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
struct dev_pm_qos {}

fn compat_ptr(uptr: u32) -> *mut () {
    (uptr as u64) as *mut ()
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
struct fwnode_handle {}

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
struct driver_private {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_driver_h_126 {
    post_unbind_rust: Option<unsafe extern "C" fn(*mut device)>,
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
    __slate_bits_0: __slate_bits::__SlateBits639U0,
    vm_ops: *const vm_operations_struct,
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
struct disk_stats {}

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
    __slate_bits_0: __slate_bits::__SlateBits581U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_blk_types_h_239 {
    bi_cookie: u32,
    __bi_nr_segments: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blkcg_gq {}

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
struct request {}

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
struct bio_alloc_cache {}

#[repr(C)]
#[derive(Clone, Copy)]
struct elevator_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_trace {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_flush_queue {}

#[repr(C)]
#[derive(Clone, Copy)]
struct pr_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_qos {}

#[repr(C)]
#[derive(Clone, Copy)]
struct hd_geometry {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_report_zones_args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_queue_stats {}

#[repr(C)]
#[derive(Clone, Copy)]
struct disk_events {}

#[repr(C)]
#[derive(Clone, Copy)]
struct badblocks {}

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
struct timer_rand_state {}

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
// All the helper functions
//
// The macros to do compile-time type checking stolen from Jakub
// Jelinek, who IIRC came up with this idea for the 2.4 module init code.
#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_ops {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_hw_ctx {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_tags {}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_mq_tag_set {}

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
// What your module does.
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
struct bio_vec {
    bv_page: *mut page,
    bv_len: u32,
    bv_offset: u32,
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct bvec_iter {
    bi_sector: u64,
    bi_size: u32,
    bi_idx: u32,
    bi_offset: u32,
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
    __slate_bits_0: __slate_bits::__SlateBits692U0,
    driver_flags: u32,
    lock: spinlock,
    entry: list_head,
    completion: completion,
    wakeup: *mut wakeup_source,
    work_in_progress: bool,
    __slate_bits_1: __slate_bits::__SlateBits692U1,
    suspend_timer: hrtimer,
    timer_expires: u64,
    work: work_struct,
    wait_queue: wait_queue_head,
    wakeirq: *mut wake_irq,
    usage_count: __SlateRecord_types_h_188,
    child_count: __SlateRecord_types_h_188,
    __slate_bits_2: __slate_bits::__SlateBits692U2,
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
    __slate_bits_3: __slate_bits::__SlateBits692U3,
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
    __slate_bits_0: __slate_bits::__SlateBits689U0,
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

// BLK_STS_AGAIN should only be returned if RQF_NOWAIT is set
// and the bio would block (cf bio_wouldblock_error())
#[repr(C)]
#[derive(Clone, Copy)]
struct bio {
    bi_next: *mut bio,
    bi_bdev: *mut block_device,
    bi_opf: u32,
    bi_flags: u16,
    bi_ioprio: u16,
    bi_write_hint: u8,
    bi_write_stream: u8,
    bi_status: u8,
    bi_bvec_gap_bit: u8,
    __bi_remaining: __SlateRecord_types_h_188,
    bi_io_vec: *mut bio_vec,
    bi_iter: bvec_iter,
    __slate_anon_12: __SlateRecord_blk_types_h_239,
    bi_end_io: Option<unsafe extern "C" fn(*mut bio)>,
    bi_private: *mut (),
    bi_blkg: *mut blkcg_gq,
    issue_time_ns: u64,
    bi_iocost_cost: u64,
    bi_vcnt: u16,
    bi_max_vecs: u16,
    __bi_cnt: __SlateRecord_types_h_188,
    bi_pool: *mut bio_set,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rq_list {
    head: *mut request,
    tail: *mut request,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_plug {
    mq_list: rq_list,
    cached_rqs: rq_list,
    cur_ktime: u64,
    nr_ios: u16,
    rq_count: u16,
    multiple_queues: bool,
    has_elevator: bool,
    cb_list: list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mempool {
    lock: spinlock,
    min_nr: i32,
    curr_nr: i32,
    elements: *mut *mut (),
    pool_data: *mut (),
    alloc: Option<unsafe extern "C" fn(u32, *mut ()) -> *mut ()>,
    free: Option<unsafe extern "C" fn(*mut (), *mut ())>,
    wait: wait_queue_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_list {
    head: *mut bio,
    tail: *mut bio,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct bio_set {
    bio_slab: *mut kmem_cache,
    front_pad: u32,
    cache: *mut bio_alloc_cache,
    bio_pool: mempool,
    bvec_pool: mempool,
    back_pad: u32,
    rescue_lock: spinlock,
    rescue_list: bio_list,
    rescue_work: work_struct,
    rescue_workqueue: *mut workqueue_struct,
    cpuhp_dead: hlist_node,
}

// Enough for the string representation of any kind of UUID plus NULL.
// EFI UUID is 36 characters. MSDOS UUID is 11 characters.
#[repr(C)]
#[derive(Clone, Copy)]
struct partition_meta_info {
    uuid: [u8; 37],
    volname: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_integrity {
    flags: u8,
    csum_type: u8,
    metadata_size: u8,
    pi_offset: u8,
    interval_exp: u8,
    tag_size: u8,
    pi_tuple_size: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct gendisk {
    major: i32,
    first_minor: i32,
    minors: i32,
    disk_name: [u8; 32],
    events: u16,
    event_flags: u16,
    part_tbl: xarray,
    part0: *mut block_device,
    fops: *const block_device_operations,
    queue: *mut request_queue,
    private_data: *mut (),
    bio_split: bio_set,
    flags: i32,
    state: u64,
    open_mutex: mutex,
    open_partitions: u32,
    bdi: *mut backing_dev_info,
    queue_kobj: kobject,
    slave_dir: *mut kobject,
    slave_bdevs: list_head,
    random: *mut timer_rand_state,
    ev: *mut disk_events,
    cdi: *mut cdrom_device_info,
    node_id: i32,
    bb: *mut badblocks,
    lockdep_map: lockdep_map,
    diskseq: u64,
    open_mode: u32,
    ia_ranges: *mut blk_independent_access_ranges,
    rqos_state_mutex: mutex,
}

// supports a volatile write cache
// supports passing on the FUA bit
// don't modify data until writeback is done
// always completes in submit context
// supports REQ_NOWAIT
// is a zoned device
// do not send FLUSH/FUA commands despite advertising a write cache
#[repr(C)]
#[derive(Clone, Copy)]
struct queue_limits {
    features: u32,
    flags: u32,
    seg_boundary_mask: u64,
    virt_boundary_mask: u64,
    max_hw_sectors: u32,
    max_dev_sectors: u32,
    chunk_sectors: u32,
    max_sectors: u32,
    max_user_sectors: u32,
    max_segment_size: u32,
    max_fast_segment_size: u32,
    physical_block_size: u32,
    logical_block_size: u32,
    alignment_offset: u32,
    io_min: u32,
    io_opt: u32,
    max_discard_sectors: u32,
    max_hw_discard_sectors: u32,
    max_user_discard_sectors: u32,
    max_secure_erase_sectors: u32,
    max_write_zeroes_sectors: u32,
    max_wzeroes_unmap_sectors: u32,
    max_hw_wzeroes_unmap_sectors: u32,
    max_user_wzeroes_unmap_sectors: u32,
    max_hw_zone_append_sectors: u32,
    max_zone_append_sectors: u32,
    discard_granularity: u32,
    discard_alignment: u32,
    zone_write_granularity: u32,
    atomic_write_hw_max: u32,
    atomic_write_max_sectors: u32,
    atomic_write_hw_boundary: u32,
    atomic_write_boundary_sectors: u32,
    atomic_write_hw_unit_min: u32,
    atomic_write_unit_min: u32,
    atomic_write_hw_unit_max: u32,
    atomic_write_unit_max: u32,
    max_segments: u16,
    max_integrity_segments: u16,
    max_discard_segments: u16,
    max_write_streams: u16,
    write_stream_granularity: u32,
    max_open_zones: u32,
    max_active_zones: u32,
    dma_alignment: u32,
    dma_pad_mask: u32,
    integrity: blk_integrity,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_independent_access_range {
    kobj: kobject,
    sector: u64,
    nr_sectors: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_290 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_290_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_290_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_290_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_290_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_290_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_291 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_291_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_291_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_291_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_291_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_291_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_292 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_292_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_292_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_292_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_292_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_292_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_293 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_293_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_293_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_293_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_293_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_293_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_294 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_294_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_294_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_294_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_294_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_294_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_295 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_295_2 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_295_3 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_295_4 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_295_5 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_295_6 {}

#[repr(C)]
#[derive(Clone, Copy)]
struct compat_cdrom_read_audio {
    addr: cdrom_addr,
    addr_format: u8,
    nframes: i32,
    buf: u32,
}

impl compat_cdrom_read_audio {
    const ZERO: Self = Self {
        addr: cdrom_addr::ZERO,
        addr_format: 0u8,
        nframes: 0i32,
        buf: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_independent_access_ranges {
    kobj: kobject,
    sysfs_registered: bool,
    nr_ia_ranges: u32,
    ia_range: [blk_independent_access_range; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_c_3688 {}

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_RECLAIMABLE_BIT: u32 = 4;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const HRTIMER_MODE_ABS: u32 = 0;

const KMALLOC_NORMAL: u32 = 0;

const KMALLOC_CGROUP: u32 = 0;

const KMALLOC_RECLAIM: u32 = 1;

const KMALLOC_DMA: u32 = 2;

const DISK_EVENT_MEDIA_CHANGE: u32 = 1;

const CTL_NAME: u32 = 0;

const CTL_SPEED: u32 = 1;

const CTL_SLOTS: u32 = 2;

const CTL_CAPABILITY: u32 = 3;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[repr(transparent)]
struct __SlateConst<T>(T);

unsafe impl<T> Sync for __SlateConst<T> {}

mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits569U0 {
        #[bits(1)]
        pub force_atomic: bool,
        #[bits(1)]
        pub allow_reinit: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits692U0 {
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
    pub struct __SlateBits689U0 {
        #[bits(1)]
        pub active: bool,
        #[bits(1)]
        pub autosleep_enabled: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits692U1 {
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
    pub struct __SlateBits692U2 {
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
    pub struct __SlateBits692U3 {
        #[bits(1)]
        pub detach_power_off: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u32, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits759U0 {
        #[bits(30)]
        pub options: u32,
        #[bits(2)]
        pub mc_flags: u32,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits759U1 {
        #[bits(2)]
        pub sanyo_slot: u8,
        #[bits(1)]
        pub keeplocked: u8,
        #[bits(5)]
        pub reserved: u8,
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits276U0 {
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
    pub struct __SlateBits69U0 {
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
    pub struct __SlateBits69U1 {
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
    pub struct __SlateBits279U0 {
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
    pub struct __SlateBits69U2 {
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
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits639U0 {
        #[bits(1)]
        pub mmapped: bool,
        #[bits(1)]
        pub released: bool,
        #[bits(6, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits581U0 {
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
    pub struct __SlateBits401U0 {
        #[bits(1)]
        pub hide_from_rmap_until_complete: bool,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits823U0 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits778U0 {
        #[bits(4)]
        pub cdte_adr: u8,
        #[bits(4)]
        pub cdte_ctrl: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits806U0 {
        #[bits(2)]
        pub disc_status: u8,
        #[bits(2)]
        pub border_status: u8,
        #[bits(1)]
        pub erasable: u8,
        #[bits(3)]
        pub reserved1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits806U1 {
        #[bits(2)]
        pub mrw_status: u8,
        #[bits(1)]
        pub dbit: u8,
        #[bits(2)]
        pub reserved2: u8,
        #[bits(1)]
        pub uru: u8,
        #[bits(1)]
        pub dbc_v: u8,
        #[bits(1)]
        pub did_v: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits808U0 {
        pub bytes: [u8; 3],
    }
    #[bitfields::bitfield(u16, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits816U0 {
        #[bits(5)]
        pub curslot: u8,
        #[bits(2)]
        pub changer_state: u8,
        #[bits(1)]
        pub fault: u8,
        #[bits(4)]
        pub reserved1: u8,
        #[bits(1)]
        pub door_open: u8,
        #[bits(3)]
        pub mech_state: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits817U0 {
        #[bits(1)]
        pub change: u8,
        #[bits(6)]
        pub reserved1: u8,
        #[bits(1)]
        pub disc_present: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits822U0 {
        #[bits(3)]
        pub notification_class: u8,
        #[bits(4)]
        pub reserved1: u8,
        #[bits(1)]
        pub nea: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits804U0 {
        #[bits(1)]
        pub curr: u8,
        #[bits(1)]
        pub persistent: u8,
        #[bits(4)]
        pub feature_version: u8,
        #[bits(2)]
        pub reserved1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits804U1 {
        #[bits(1)]
        pub write: u8,
        #[bits(7)]
        pub reserved2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits805U0 {
        #[bits(1)]
        pub curr: u8,
        #[bits(1)]
        pub persistent: u8,
        #[bits(4)]
        pub feature_version: u8,
        #[bits(2)]
        pub reserved1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits805U1 {
        #[bits(1)]
        pub page_present: u8,
        #[bits(7)]
        pub reserved2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits794U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(6, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits795U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(6, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits796U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(6, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits797U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(6, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits798U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(6, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits798U1 {
        #[bits(1)]
        pub cpm: u32,
        #[bits(1)]
        pub cp_sec: u32,
        #[bits(2)]
        pub cgms: u32,
        #[bits(4, access = na)]
        pub __slate_pad_3: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits799U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(1)]
        pub asf: u32,
        #[bits(5, access = na)]
        pub __slate_pad_2: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits801U0 {
        #[bits(2)]
        pub r#type: u8,
        #[bits(3)]
        pub vra: u8,
        #[bits(3)]
        pub ucca: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits820U0 {
        #[bits(3)]
        pub ucca: u8,
        #[bits(3)]
        pub vra: u8,
        #[bits(2)]
        pub type_code: u8,
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits784U0 {
        pub bytes: [u8; 3],
    }
    #[derive(Clone, Copy)]
    pub struct __SlateBits784U1 {
        pub bytes: [u8; 2],
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits787U0 {
        #[bits(2)]
        pub agid: u32,
        #[bits(6, access = na)]
        pub __slate_pad_1: u8,
    }
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits777U0 {
        #[bits(4)]
        pub cdsc_adr: u8,
        #[bits(4)]
        pub cdsc_ctrl: u8,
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

impl __slate_bits::__SlateBits823U0 {
    const fn __get_media_event_code(&self) -> u8 {
        bitint::load_bits(&self.bytes, 0, 4) as u8
    }
    const fn __set_media_event_code(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_reserved1(&self) -> u8 {
        bitint::load_bits(&self.bytes, 4, 4) as u8
    }
    const fn __set_reserved1(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 4, 4, value as u128)
    }
    const fn __get_door_open(&self) -> u8 {
        bitint::load_bits(&self.bytes, 8, 1) as u8
    }
    const fn __set_door_open(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
    const fn __get_media_present(&self) -> u8 {
        bitint::load_bits(&self.bytes, 9, 1) as u8
    }
    const fn __set_media_present(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 9, 1, value as u128)
    }
    const fn __get_reserved2(&self) -> u8 {
        bitint::load_bits(&self.bytes, 10, 6) as u8
    }
    const fn __set_reserved2(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 10, 6, value as u128)
    }
}

impl __slate_bits::__SlateBits808U0 {
    const fn __get_track_mode(&self) -> u8 {
        bitint::load_bits(&self.bytes, 0, 4) as u8
    }
    const fn __set_track_mode(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_copy(&self) -> u8 {
        bitint::load_bits(&self.bytes, 4, 1) as u8
    }
    const fn __set_copy(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 4, 1, value as u128)
    }
    const fn __get_damage(&self) -> u8 {
        bitint::load_bits(&self.bytes, 5, 1) as u8
    }
    const fn __set_damage(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 5, 1, value as u128)
    }
    const fn __get_reserved2(&self) -> u8 {
        bitint::load_bits(&self.bytes, 6, 2) as u8
    }
    const fn __set_reserved2(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 6, 2, value as u128)
    }
    const fn __get_data_mode(&self) -> u8 {
        bitint::load_bits(&self.bytes, 8, 4) as u8
    }
    const fn __set_data_mode(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 8, 4, value as u128)
    }
    const fn __get_fp(&self) -> u8 {
        bitint::load_bits(&self.bytes, 12, 1) as u8
    }
    const fn __set_fp(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 12, 1, value as u128)
    }
    const fn __get_packet(&self) -> u8 {
        bitint::load_bits(&self.bytes, 13, 1) as u8
    }
    const fn __set_packet(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 13, 1, value as u128)
    }
    const fn __get_blank(&self) -> u8 {
        bitint::load_bits(&self.bytes, 14, 1) as u8
    }
    const fn __set_blank(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 14, 1, value as u128)
    }
    const fn __get_rt(&self) -> u8 {
        bitint::load_bits(&self.bytes, 15, 1) as u8
    }
    const fn __set_rt(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 15, 1, value as u128)
    }
    const fn __get_nwa_v(&self) -> u8 {
        bitint::load_bits(&self.bytes, 16, 1) as u8
    }
    const fn __set_nwa_v(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 16, 1, value as u128)
    }
    const fn __get_lra_v(&self) -> u8 {
        bitint::load_bits(&self.bytes, 17, 1) as u8
    }
    const fn __set_lra_v(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 17, 1, value as u128)
    }
    const fn __get_reserved3(&self) -> u8 {
        bitint::load_bits(&self.bytes, 18, 6) as u8
    }
    const fn __set_reserved3(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 18, 6, value as u128)
    }
}

impl __slate_bits::__SlateBits784U0 {
    const fn __get_book_version(&self) -> u8 {
        bitint::load_bits(&self.bytes, 0, 4) as u8
    }
    const fn __set_book_version(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_book_type(&self) -> u8 {
        bitint::load_bits(&self.bytes, 4, 4) as u8
    }
    const fn __set_book_type(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 4, 4, value as u128)
    }
    const fn __get_min_rate(&self) -> u8 {
        bitint::load_bits(&self.bytes, 8, 4) as u8
    }
    const fn __set_min_rate(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 8, 4, value as u128)
    }
    const fn __get_disc_size(&self) -> u8 {
        bitint::load_bits(&self.bytes, 12, 4) as u8
    }
    const fn __set_disc_size(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 12, 4, value as u128)
    }
    const fn __get_layer_type(&self) -> u8 {
        bitint::load_bits(&self.bytes, 16, 4) as u8
    }
    const fn __set_layer_type(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 16, 4, value as u128)
    }
    const fn __get_track_path(&self) -> u8 {
        bitint::load_bits(&self.bytes, 20, 1) as u8
    }
    const fn __set_track_path(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 20, 1, value as u128)
    }
    const fn __get_nlayers(&self) -> u8 {
        bitint::load_bits(&self.bytes, 21, 2) as u8
    }
    const fn __set_nlayers(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 21, 2, value as u128)
    }
}

impl __slate_bits::__SlateBits784U1 {
    const fn __get_track_density(&self) -> u8 {
        bitint::load_bits(&self.bytes, 0, 4) as u8
    }
    const fn __set_track_density(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 0, 4, value as u128)
    }
    const fn __get_linear_density(&self) -> u8 {
        bitint::load_bits(&self.bytes, 4, 4) as u8
    }
    const fn __set_linear_density(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 4, 4, value as u128)
    }
    const fn __get_bca(&self) -> u8 {
        bitint::load_bits(&self.bytes, 8, 1) as u8
    }
    const fn __set_bca(&mut self, value: u8) {
        bitint::store_bits(&mut self.bytes, 8, 1, value as u128)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct request_queue {
    queuedata: *mut (),
    elevator: *mut elevator_queue,
    mq_ops: *const blk_mq_ops,
    queue_ctx: *mut blk_mq_ctx,
    queue_flags: u64,
    rq_timeout: u32,
    queue_depth: u32,
    refs: refcount_struct,
    nr_hw_queues: u32,
    queue_hw_ctx: *mut *mut blk_mq_hw_ctx,
    q_usage_counter: percpu_ref,
    io_lock_cls_key: lock_class_key,
    io_lockdep_map: lockdep_map,
    q_lock_cls_key: lock_class_key,
    q_lockdep_map: lockdep_map,
    last_merge: *mut request,
    queue_lock: spinlock,
    quiesce_depth: i32,
    disk: *mut gendisk,
    mq_kobj: *mut kobject,
    limits: queue_limits,
    dev: *mut device,
    rpm_status: i32,
    pm_only: __SlateRecord_types_h_188,
    stats: *mut blk_queue_stats,
    rq_qos: *mut rq_qos,
    rq_qos_mutex: mutex,
    id: i32,
    nr_requests: u32,
    async_depth: u32,
    timeout: timer_list,
    timeout_work: work_struct,
    nr_active_requests_shared_tags: __SlateRecord_types_h_188,
    sched_shared_tags: *mut blk_mq_tags,
    icq_list: list_head,
    blkcg_pols: [u64; 1],
    root_blkg: *mut blkcg_gq,
    blkg_list: list_head,
    blkcg_mutex: mutex,
    node: i32,
    requeue_lock: spinlock,
    requeue_list: list_head,
    requeue_work: delayed_work,
    blk_trace: *mut blk_trace,
    fq: *mut blk_flush_queue,
    flush_list: list_head,
    elevator_lock: mutex,
    sysfs_lock: mutex,
    limits_lock: mutex,
    unused_hctx_list: list_head,
    unused_hctx_lock: spinlock,
    mq_freeze_depth: i32,
    callback_head: callback_head,
    mq_freeze_wq: wait_queue_head,
    mq_freeze_lock: mutex,
    tag_set: *mut blk_mq_tag_set,
    tag_set_list: list_head,
    debugfs_dir: *mut dentry,
    sched_debugfs_dir: *mut dentry,
    rqos_debugfs_dir: *mut dentry,
    debugfs_mutex: mutex,
}

fn queue_max_sectors(q: *const request_queue) -> u32 {
    unsafe { (*q).limits.max_sectors }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct block_device_operations {
    submit_bio: Option<unsafe extern "C" fn(*mut bio)>,
    poll_bio: Option<unsafe extern "C" fn(*mut bio, *mut io_comp_batch, u32) -> i32>,
    open: Option<unsafe extern "C" fn(*mut gendisk, u32) -> i32>,
    release: Option<unsafe extern "C" fn(*mut gendisk)>,
    ioctl: Option<unsafe extern "C" fn(*mut block_device, u32, u32, u64) -> i32>,
    compat_ioctl: Option<unsafe extern "C" fn(*mut block_device, u32, u32, u64) -> i32>,
    check_events: Option<unsafe extern "C" fn(*mut gendisk, u32) -> u32>,
    unlock_native_capacity: Option<unsafe extern "C" fn(*mut gendisk)>,
    getgeo: Option<unsafe extern "C" fn(*mut gendisk, *mut hd_geometry) -> i32>,
    set_read_only: Option<unsafe extern "C" fn(*mut block_device, bool) -> i32>,
    free_disk: Option<unsafe extern "C" fn(*mut gendisk)>,
    swap_slot_free_notify: Option<unsafe extern "C" fn(*mut block_device, u64)>,
    report_zones: Option<unsafe extern "C" fn(*mut gendisk, u64, u32, *mut blk_report_zones_args) -> i32>,
    devnode: Option<unsafe extern "C" fn(*mut gendisk, *mut u16) -> *mut u8>,
    get_unique_id: Option<unsafe extern "C" fn(*mut gendisk, *mut u8, u32) -> i32>,
    owner: *mut module,
    pr_ops: *const pr_ops,
    alternative_gpt_sector: Option<unsafe extern "C" fn(*mut gendisk, *mut u64) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct blk_holder_ops {
    mark_dead: Option<unsafe extern "C" fn(*mut block_device, bool)>,
    sync: Option<unsafe extern "C" fn(*mut block_device)>,
    freeze: Option<unsafe extern "C" fn(*mut block_device) -> i32>,
    thaw: Option<unsafe extern "C" fn(*mut block_device) -> i32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct io_comp_batch {
    req_list: rq_list,
    need_ts: bool,
    complete: Option<unsafe extern "C" fn(*mut io_comp_batch)>,
    poll_ctx: *mut (),
}

// Maximum contiguous integrity buffer allocation.
#[repr(C)]
#[derive(Clone, Copy)]
struct scsi_sense_hdr {
    response_code: u8,
    sense_key: u8,
    asc: u8,
    ascq: u8,
    byte4: u8,
    byte5: u8,
    byte6: u8,
    additional_length: u8,
}

impl scsi_sense_hdr {
    const ZERO: Self = Self {
        response_code: 0u8,
        sense_key: 0u8,
        asc: 0u8,
        ascq: 0u8,
        byte4: 0u8,
        byte5: 0u8,
        byte6: 0u8,
        additional_length: 0u8,
    };
}

// The CD-ROM IOCTL commands  -- these should be supported by
// all the various cdrom drivers.  For the CD-ROM ioctls, we
// will commandeer byte 0x53, or 'S'.
// Pause Audio Operation
// Stop the cdrom drive
// Ejects the cdrom media
// Read CDROM mode 2 data (2336 Bytes)
// (struct cdrom_read)
// Read CDROM mode 1 data (2048 Bytes)
// (struct cdrom_read)
// (struct cdrom_read_audio)
// enable(1)/disable(0) auto-ejecting
// Obtain the start-of-last-session
// address of multi session disks
// (struct cdrom_multisession)
// Obtain the "Universal Product Code"
// if available (struct cdrom_mcn)
// hard-reset the drive
// read data in raw mode (2352 Bytes)
// (struct cdrom_read)
// * This ioctl is only used by the scsi-cd driver.
//   It is for playing audio in logical block addressing mode.
// (struct cdrom_blk)
// These ioctls are implemented through the uniform CD-ROM driver
// They _will_ be adopted by all CD-ROM drivers, when all the CD-ROM
// drivers are eventually ported to the uniform CD-ROM driver interface.
// pendant of CDROMEJECT
// Set behavior options
// Clear behavior options
// Set the CD-ROM speed
// Select disc (for juke-boxes)
// Check is media changed
// Get tray position, etc.
// Get disc type, etc.
// Get number of slots
// lock or unlock door
// Turn debug messages on/off
// get capabilities
// DVD-ROM Specific ioctls
// Read structure
// Authentication
// get next writable block
// get last block written on disc
// get the timestamp of the last media change
#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_msf0 {
    minute: u8,
    second: u8,
    frame: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union cdrom_addr {
    msf: cdrom_msf0,
    lba: i32,
}

impl cdrom_addr {
    const ZERO: Self = Self {
        lba: 0i32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_msf {
    cdmsf_min0: u8,
    cdmsf_sec0: u8,
    cdmsf_frame0: u8,
    cdmsf_min1: u8,
    cdmsf_sec1: u8,
    cdmsf_frame1: u8,
}

impl cdrom_msf {
    const ZERO: Self = Self {
        cdmsf_min0: 0u8,
        cdmsf_sec0: 0u8,
        cdmsf_frame0: 0u8,
        cdmsf_min1: 0u8,
        cdmsf_sec1: 0u8,
        cdmsf_frame1: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_ti {
    cdti_trk0: u8,
    cdti_ind0: u8,
    cdti_trk1: u8,
    cdti_ind1: u8,
}

impl cdrom_ti {
    const ZERO: Self = Self {
        cdti_trk0: 0u8,
        cdti_ind0: 0u8,
        cdti_trk1: 0u8,
        cdti_ind1: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_tochdr {
    cdth_trk0: u8,
    cdth_trk1: u8,
}

impl cdrom_tochdr {
    const ZERO: Self = Self {
        cdth_trk0: 0u8,
        cdth_trk1: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_volctrl {
    channel0: u8,
    channel1: u8,
    channel2: u8,
    channel3: u8,
}

impl cdrom_volctrl {
    const ZERO: Self = Self {
        channel0: 0u8,
        channel1: 0u8,
        channel2: 0u8,
        channel3: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_subchnl {
    cdsc_format: u8,
    cdsc_audiostatus: u8,
    __slate_bits_0: __slate_bits::__SlateBits777U0,
    cdsc_trk: u8,
    cdsc_ind: u8,
    cdsc_absaddr: cdrom_addr,
    cdsc_reladdr: cdrom_addr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_tocentry {
    cdte_track: u8,
    __slate_bits_0: __slate_bits::__SlateBits778U0,
    cdte_format: u8,
    cdte_addr: cdrom_addr,
    cdte_datamode: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_read_audio {
    addr: cdrom_addr,
    addr_format: u8,
    nframes: i32,
    buf: *mut u8,
}

impl cdrom_read_audio {
    const ZERO: Self = Self {
        addr: cdrom_addr::ZERO,
        addr_format: 0u8,
        nframes: 0i32,
        buf: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_multisession {
    addr: cdrom_addr,
    xa_flag: u8,
    addr_format: u8,
}

impl cdrom_multisession {
    const ZERO: Self = Self {
        addr: cdrom_addr::ZERO,
        xa_flag: 0u8,
        addr_format: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_mcn {
    medium_catalog_number: [u8; 14],
}

impl cdrom_mcn {
    const ZERO: Self = Self {
        medium_catalog_number: [0u8; 14],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_blk {
    from: u32,
    len: u16,
}

impl cdrom_blk {
    const ZERO: Self = Self {
        from: 0u32,
        len: 0u16,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_timed_media_change_info {
    last_media_change: i64,
    media_flags: u64,
}

impl cdrom_timed_media_change_info {
    const ZERO: Self = Self {
        last_media_change: 0i64,
        media_flags: 0u64,
    };
}

// most drives don't deliver everything:
// 2340
// DVD struct types
#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_layer {
    __slate_bits_0: __slate_bits::__SlateBits784U0,
    __slate_bits_1: __slate_bits::__SlateBits784U1,
    start_sector: u32,
    end_sector: u32,
    end_sector_l0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_physical {
    r#type: u8,
    layer_num: u8,
    layer: [dvd_layer; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_copyright {
    r#type: u8,
    layer_num: u8,
    cpst: u8,
    rmi: u8,
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct dvd_disckey {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits787U0,
    value: [u8; 2048],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_bca {
    r#type: u8,
    len: i32,
    value: [u8; 188],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_manufact {
    r#type: u8,
    layer_num: u8,
    len: i32,
    value: [u8; 2048],
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cdrom_h_603 {
    r#type: u8,
    physical: dvd_physical,
    copyright: dvd_copyright,
    disckey: dvd_disckey,
    bca: dvd_bca,
    manufact: dvd_manufact,
}

// Authentication states
// Other functions
#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct dvd_lu_send_agid {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits794U0,
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct dvd_host_send_challenge {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits795U0,
    chal: [u8; 10],
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct dvd_send_key {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits796U0,
    key: [u8; 5],
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct dvd_lu_send_challenge {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits797U0,
    chal: [u8; 10],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_lu_send_title_key {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits798U0,
    title_key: [u8; 5],
    lba: i32,
    __slate_bits_1: __slate_bits::__SlateBits798U1,
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct dvd_lu_send_asf {
    r#type: u8,
    __slate_bits_0: __slate_bits::__SlateBits799U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_host_send_rpcstate {
    r#type: u8,
    pdrc: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct dvd_lu_send_rpcstate {
    __slate_bits_0: __slate_bits::__SlateBits801U0,
    region_mask: u8,
    rpc_scheme: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_cdrom_h_706 {
    r#type: u8,
    lsa: dvd_lu_send_agid,
    hsc: dvd_host_send_challenge,
    lsk: dvd_send_key,
    lsc: dvd_lu_send_challenge,
    hsk: dvd_send_key,
    lstk: dvd_lu_send_title_key,
    lsasf: dvd_lu_send_asf,
    hrpcs: dvd_host_send_rpcstate,
    lrpcs: dvd_lu_send_rpcstate,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mrw_feature_desc {
    feature_code: u16,
    __slate_bits_0: __slate_bits::__SlateBits804U0,
    add_len: u8,
    __slate_bits_1: __slate_bits::__SlateBits804U1,
    reserved3: u8,
    reserved4: u8,
    reserved5: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct rwrt_feature_desc {
    feature_code: u16,
    __slate_bits_0: __slate_bits::__SlateBits805U0,
    add_len: u8,
    last_lba: u32,
    block_size: u32,
    blocking: u16,
    __slate_bits_1: __slate_bits::__SlateBits805U1,
    reserved3: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_h_832 {
    disc_information_length: u16,
    __slate_bits_0: __slate_bits::__SlateBits806U0,
    n_first_track: u8,
    n_sessions_lsb: u8,
    first_track_lsb: u8,
    last_track_lsb: u8,
    __slate_bits_1: __slate_bits::__SlateBits806U1,
    disc_type: u8,
    n_sessions_msb: u8,
    first_track_msb: u8,
    last_track_msb: u8,
    disc_id: u32,
    lead_in: u32,
    lead_out: u32,
    disc_bar_code: [u8; 8],
    reserved3: u8,
    n_opc: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_h_878 {
    track_information_length: u16,
    track_lsb: u8,
    session_lsb: u8,
    reserved1: u8,
    __slate_bits_0: __slate_bits::__SlateBits808U0,
    track_start: u32,
    next_writable: u32,
    free_blocks: u32,
    fixed_packet_size: u32,
    track_size: u32,
    last_rec_address: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct feature_header {
    data_len: u32,
    reserved1: u8,
    reserved2: u8,
    curr_profile: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct mode_page_header {
    mode_data_length: u16,
    medium_type: u8,
    reserved1: u8,
    reserved2: u8,
    reserved3: u8,
    desc_length: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct packet_command {
    cmd: [u8; 12],
    buffer: *mut u8,
    buflen: u32,
    stat: i32,
    sshdr: *mut scsi_sense_hdr,
    data_direction: u8,
    quiet: i32,
    timeout: i32,
    reserved: [*mut (); 1],
}

impl packet_command {
    const ZERO: Self = Self {
        cmd: [0u8; 12],
        buffer: core::ptr::null_mut(),
        buflen: 0u32,
        stat: 0i32,
        sshdr: core::ptr::null_mut(),
        data_direction: 0u8,
        quiet: 0i32,
        timeout: 0i32,
        reserved: [core::ptr::null_mut(); 1],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_info {
    ops: *const cdrom_device_ops,
    list: list_head,
    disk: *mut gendisk,
    handle: *mut (),
    mask: i32,
    speed: i32,
    capacity: i32,
    __slate_bits_0: __slate_bits::__SlateBits759U0,
    vfs_events: u32,
    ioctl_events: u32,
    use_count: i32,
    name: [u8; 20],
    __slate_bits_1: __slate_bits::__SlateBits759U1,
    cdda_method: i32,
    last_sense: u8,
    media_written: u8,
    mmc3_profile: u16,
    mrw_mode_page: i32,
    opened_for_data: bool,
    last_media_change_ms: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_device_ops {
    open: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    release: Option<unsafe extern "C" fn(*mut cdrom_device_info)>,
    drive_status: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    check_events: Option<unsafe extern "C" fn(*mut cdrom_device_info, u32, i32) -> u32>,
    tray_move: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    lock_door: Option<unsafe extern "C" fn(*mut cdrom_device_info, i32) -> i32>,
    select_speed: Option<unsafe extern "C" fn(*mut cdrom_device_info, u64) -> i32>,
    get_last_session: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut cdrom_multisession) -> i32>,
    get_mcn: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut cdrom_mcn) -> i32>,
    reset: Option<unsafe extern "C" fn(*mut cdrom_device_info) -> i32>,
    audio_ioctl: Option<unsafe extern "C" fn(*mut cdrom_device_info, u32, *mut ()) -> i32>,
    generic_packet: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut packet_command) -> i32>,
    read_cdda_bpc: Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut (), u32, u32, *mut u8) -> i32>,
    capability: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_h_115 {
    data: i32,
    audio: i32,
    cdi: i32,
    xa: i32,
    error: i64,
}

impl __SlateRecord_cdrom_h_115 {
    const ZERO: Self = Self {
        data: 0i32,
        audio: 0i32,
        cdi: 0i32,
        xa: 0i32,
        error: 0i64,
    };
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_get_last_written")]
extern "C" fn cdrom_get_last_written(
    mut cdi: *mut cdrom_device_info,
    last_written: *mut i64,
) -> i32 {
    let mut toc: cdrom_tocentry = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(toc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let mut di: __SlateRecord_cdrom_h_832 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(di) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 36usize) };
    }
    let mut ti: __SlateRecord_cdrom_h_878 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ti) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut last_track: u32 = 0;
    let mut ret: i32 = -1;
    let mut ti_size: i32 = 0;
    '__slate_break_0: {
        if CDROM_CAN!(CDC_GENERIC_PACKET, cdi) != 0 {
            ret = cdrom_get_disc_info(cdi, core::ptr::addr_of_mut!(di));
            if ret
                >= (offsetof__37!().wrapping_add(core::mem::size_of::<u8>() as u64)
                    as i32) {
                // if unit didn't return msb, it's zeroed by cdrom_get_disc_info
                last_track = ((di.last_track_msb as i32) << 8i32
                    | (di.last_track_lsb as i32)) as u32;
                ti_size = cdrom_get_track_info(
                    cdi,
                    last_track as u16,
                    1u8,
                    core::ptr::addr_of_mut!(ti),
                );
                if ti_size >= (offsetof__45!() as i32) {
                    // if this track is blank, try the previous.
                    if (ti.__slate_bits_0.__get_blank() as i32) != 0 {
                        if last_track == 1 {
                            break '__slate_break_0;
                        }
                        last_track = last_track.wrapping_sub(1);
                        ti_size = cdrom_get_track_info(
                            cdi,
                            last_track as u16,
                            1u8,
                            core::ptr::addr_of_mut!(ti),
                        );
                    }
                    if ti_size
                        >= (offsetof__119!()
                            .wrapping_add(core::mem::size_of::<u32>() as u64) as i32) {
                        // if last recorded field is valid, return it.
                        if (ti.__slate_bits_0.__get_lra_v() as i32) != 0
                            && ti_size
                                >= (offsetof__113!()
                                    .wrapping_add(core::mem::size_of::<u32>() as u64) as i32) {
                            unsafe {
                                *last_written = __swab32!(ti.last_rec_address as u32)
                                    as i64;
                            }
                        } else {
                            // make it up instead
                            unsafe {
                                *last_written = __swab32!(ti.track_start as u32)
                                    .wrapping_add(__swab32!(ti.track_size as u32)) as i64;
                            }
                            if ti.free_blocks != 0 {
                                unsafe {
                                    *last_written = (*last_written)
                                        .wrapping_sub(
                                            __swab32!(ti.free_blocks as u32).wrapping_add(7) as i64,
                                        );
                                }
                            }
                        }
                        return 0;
                        // this is where we end up if the drive either can't do a
                        // GPCMD_READ_DISC_INFO or GPCMD_READ_TRACK_RZONE_INFO or if
                        // it doesn't give enough information or fails. then we return
                        // the toc contents.
                    }
                }
            }
        }
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    toc.cdte_format = CDROM_MSF as u8;
    toc.cdte_track = CDROM_LEADOUT as u8;
    let __v1: i32 = unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(
            cdi,
            CDROMREADTOCENTRY as u32,
            core::ptr::addr_of_mut!(toc) as *mut (),
        )
    };
    ret = __v1;
    if __v1 != 0 {
        return ret;
    }
    sanitize_format(
        core::ptr::addr_of_mut!(toc.cdte_addr),
        core::ptr::addr_of_mut!(toc.cdte_format),
        CDROM_LBA as u8,
    );
    unsafe {
        *last_written = toc.cdte_addr.lba as i64;
    }
    0
}

// The SCSI spec says there could be 256 slots.
#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_mechstat_header {
    __slate_bits_0: __slate_bits::__SlateBits816U0,
    curlba: [u8; 3],
    nslots: u8,
    slot_tablelen: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_slot {
    __slate_bits_0: __slate_bits::__SlateBits817U0,
    reserved2: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_changer_info {
    hdr: cdrom_mechstat_header,
    slots: [cdrom_slot; 256],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct modesel_head {
    reserved1: u8,
    medium: u8,
    reserved2: u8,
    block_desc_length: u8,
    density: u8,
    number_of_blocks_hi: u8,
    number_of_blocks_med: u8,
    number_of_blocks_lo: u8,
    reserved3: u8,
    block_length_hi: u8,
    block_length_med: u8,
    block_length_lo: u8,
}

impl modesel_head {
    const ZERO: Self = Self {
        reserved1: 0u8,
        medium: 0u8,
        reserved2: 0u8,
        block_desc_length: 0u8,
        density: 0u8,
        number_of_blocks_hi: 0u8,
        number_of_blocks_med: 0u8,
        number_of_blocks_lo: 0u8,
        reserved3: 0u8,
        block_length_hi: 0u8,
        block_length_med: 0u8,
        block_length_lo: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_cdrom_h_256 {
    report_key_length: u16,
    reserved1: u8,
    reserved2: u8,
    __slate_bits_0: __slate_bits::__SlateBits820U0,
    region_mask: u8,
    rpc_scheme: u8,
    reserved3: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct event_header {
    data_len: u16,
    __slate_bits_0: __slate_bits::__SlateBits822U0,
    supp_event_class: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct media_event_desc {
    __slate_bits_0: __slate_bits::__SlateBits823U0,
    start_slot: u8,
    end_slot: u8,
}

fn msf_to_lba(m: u8, s: u8, f: u8) -> i32 {
    (m as i32)
        .wrapping_mul(CD_SECS)
        .wrapping_add(s as i32)
        .wrapping_mul(CD_FRAMES)
        .wrapping_add(f as i32)
        .wrapping_sub(CD_MSF_OFFSET)
}

core::arch::global_asm!(
    ".section \".export_symbol\",\"a\" ; __export_symbol_cdrom_dummy_generic_packet: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {0} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_register_cdrom: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {1} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_unregister_cdrom: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {2} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_get_media_event: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {3} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_probe_write_features: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {4} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_open: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {5} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_release: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {6} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_number_of_slots: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {7} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_check_events: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {8} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_init_cdrom_command: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {9} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_mode_sense: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {10} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_mode_select: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {11} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_multisession: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {12} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_read_tocentry: ; .asciz \"GPL\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {13} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_get_last_written: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {14} ; .previous\n.section \".export_symbol\",\"a\" ; __export_symbol_cdrom_ioctl: ; .asciz \"\" ; .ascii \"\" \"\\0\" ; .balign 8 ; .quad {15} ; .previous\n.section\t\".initcall6.init\", \"a\"\t\t\n__initcall__kmod_cdrom__618_3728_cdrom_init6:\t\t\t\n.long\t{16} - .\t\n.previous\t\t\t\t\t\n",
    sym cdrom_dummy_generic_packet,
    sym register_cdrom,
    sym unregister_cdrom,
    sym cdrom_get_media_event,
    sym cdrom_probe_write_features,
    sym cdrom_open,
    sym cdrom_release,
    sym cdrom_number_of_slots,
    sym cdrom_check_events,
    sym init_cdrom_command,
    sym cdrom_mode_sense,
    sym cdrom_mode_select,
    sym cdrom_multisession,
    sym cdrom_read_tocentry,
    sym cdrom_get_last_written,
    sym cdrom_ioctl,
    sym cdrom_init,
    options(att_syntax),
);

// I use an error-log mask to give fine grain control over the type of
// messages dumped to the system logs.  The available masks include:
// Define this to remove _all_ the debugging messages
//
// #define ERRLOGMASK CD_NOTHING
// #define ERRLOGMASK (CD_WARNING|CD_OPEN|CD_COUNT_TRACKS|CD_CLOSE)
//
// #define ERRLOGMASK (CD_WARNING|CD_REG_UNREG|CD_DO_IOCTL|CD_OPEN|CD_CLOSE|CD_COUNT_TRACKS)
/// used to tell the module to turn on full debugging messages
static mut debug: bool = unsafe { core::mem::zeroed() };

/// default compatibility mode
static mut autoclose: bool = true;

static mut autoeject: bool = unsafe { core::mem::zeroed() };

static mut lockdoor: bool = true;

/// will we ever get to use this... sigh.
static mut check_media_type: bool = unsafe { core::mem::zeroed() };

/// automatically restart mrw format
static mut mrw_format_restart: bool = true;

fn __check_debug() -> *mut bool {
    core::ptr::addr_of_mut!(debug)
}

static __param_str_debug: [u8; 12] = *b"cdrom.debug\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_debug: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_debug) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_cdrom_c_290>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_290_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_290_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_290_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_290_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_290_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(debug) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_570: [u8; 26] = *b"cdrom.parmtype=debug:bool\0";

fn __check_autoclose() -> *mut bool {
    core::ptr::addr_of_mut!(autoclose)
}

static __param_str_autoclose: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    *b"cdrom.autoclose\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_autoclose: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_autoclose.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_cdrom_c_291>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_291_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_291_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_291_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_291_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_291_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(autoclose) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_571: [u8; 30] = *b"cdrom.parmtype=autoclose:bool\0";

fn __check_autoeject() -> *mut bool {
    core::ptr::addr_of_mut!(autoeject)
}

static __param_str_autoeject: __SlateAlign16<[u8; 16]> = __SlateAlign16(
    *b"cdrom.autoeject\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_autoeject: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_autoeject.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_cdrom_c_292>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_292_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_292_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_292_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_292_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_292_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(autoeject) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_572: [u8; 30] = *b"cdrom.parmtype=autoeject:bool\0";

fn __check_lockdoor() -> *mut bool {
    core::ptr::addr_of_mut!(lockdoor)
}

static __param_str_lockdoor: [u8; 15] = *b"cdrom.lockdoor\0";

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_lockdoor: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_lockdoor) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_cdrom_c_293>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_293_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_293_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_293_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_293_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_293_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(lockdoor) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_573: [u8; 29] = *b"cdrom.parmtype=lockdoor:bool\0";

fn __check_check_media_type() -> *mut bool {
    core::ptr::addr_of_mut!(check_media_type)
}

static __param_str_check_media_type: __SlateAlign16<[u8; 23]> = __SlateAlign16(
    *b"cdrom.check_media_type\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_check_media_type: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_check_media_type.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_cdrom_c_294>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_294_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_294_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_294_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_294_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_294_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(check_media_type) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_574: [u8; 37] = *b"cdrom.parmtype=check_media_type:bool\0";

fn __check_mrw_format_restart() -> *mut bool {
    core::ptr::addr_of_mut!(mrw_format_restart)
}

static __param_str_mrw_format_restart: __SlateAlign16<[u8; 25]> = __SlateAlign16(
    *b"cdrom.mrw_format_restart\0",
);

#[used(compiler)]
#[unsafe(link_section = "__param")]
static __param_mrw_format_restart: __SlateConst<kernel_param> = __SlateConst(
    {
        let mut __t0: kernel_param = unsafe { core::mem::zeroed() };
        __t0.name = core::ptr::addr_of!(__param_str_mrw_format_restart.0) as *const u8;
        __t0.r#mod = core::ptr::null_mut::<module>();
        __t0.ops = core::ptr::addr_of!(param_ops_bool);
        __t0.perm = (core::mem::size_of::<__SlateRecord_cdrom_c_295>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_295_2>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_295_3>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_295_4>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_295_5>() as i32)
            .wrapping_add(core::mem::size_of::<__SlateRecord_cdrom_c_295_6>() as i32)
            .wrapping_add(0i32) as u16;
        __t0.level = -1i8;
        __t0.flags = 0u8;
        __t0.__slate_anon_6 = __SlateRecord_moduleparam_h_89 {
            arg: core::ptr::addr_of_mut!(mrw_format_restart) as *mut (),
        };
        __t0
    },
);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_575: [u8; 39] = *b"cdrom.parmtype=mrw_format_restart:bool\0";

static mut cdrom_mutex: mutex = mutex {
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

static mut mrw_format_status: __SlateAlign16<[*const u8; 4]> = __SlateAlign16(
    [
        c"not mrw".as_ptr() as *const u8,
        c"bgformat inactive".as_ptr() as *const u8,
        c"bgformat active".as_ptr() as *const u8,
        c"mrw complete".as_ptr() as *const u8,
    ],
);

static mut mrw_address_space: __SlateAlign16<[*const u8; 2]> = __SlateAlign16(
    [c"DMA".as_ptr() as *const u8, c"GAA".as_ptr() as *const u8],
);

// Not-exported routines.
static mut cdrom_list: list_head = list_head {
    next: core::ptr::addr_of_mut!(cdrom_list),
    prev: core::ptr::addr_of_mut!(cdrom_list),
};

fn signal_media_change(cdi: *mut cdrom_device_info) {
    unsafe {
        (*cdi).__slate_bits_0.__set_mc_flags(0x3u32)
    }; // set media changed bits, on both queues
    unsafe {
        (*cdi).last_media_change_ms = ktime_to_ms(ktime_get());
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_dummy_generic_packet")]
extern "C" fn cdrom_dummy_generic_packet(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
) -> i32 {
    if !::slate_support::opaque_is_null(unsafe { (*cgc).sshdr }) {
        unsafe {
            (*(*cgc).sshdr).sense_key = 0x05;
            (*(*cgc).sshdr).asc = 0x20;
            (*(*cgc).sshdr).ascq = 0x00;
        }
    }
    unsafe {
        (*cgc).stat = EIO.wrapping_neg();
    }
    EIO.wrapping_neg()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_dummy_generic_packet_576: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut packet_command) -> i32>, *mut ()>(
        Some(cdrom_dummy_generic_packet),
    )
};

fn cdrom_flush_cache(cdi: *mut cdrom_device_info) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::null_mut::<()>(),
        0i32,
        CGC_DATA_NONE,
    );
    cgc.cmd[0] = GPCMD_FLUSH_CACHE as u8;
    cgc.timeout = 5i32.wrapping_mul(60i32).wrapping_mul(HZ);
    unsafe { (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) }
}

// requires CD R/RW
fn cdrom_get_disc_info(
    cdi: *mut cdrom_device_info,
    di: *mut __SlateRecord_cdrom_h_832,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut ret: i32 = 0;
    let mut buflen: i32 = 0;
    // set up command and get the disc info
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        di as *mut (),
        core::mem::size_of::<__SlateRecord_cdrom_h_832>() as i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_READ_DISC_INFO as u8;
    cgc.buflen = 2;
    cgc.cmd[8] = 2;
    cgc.quiet = 1;
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    if ret != 0 {
        return ret;
    }
    // not all drives have the same disc_info length, so requeue
    // packet with the length the drive tells us it can supply
    buflen = unsafe {
        ((__swab16!((*di).disc_information_length as u16) as i32) as u64)
            .wrapping_add(core::mem::size_of::<u16>() as u64) as i32
    };
    if (buflen as u64) > (core::mem::size_of::<__SlateRecord_cdrom_h_832>() as u64) {
        buflen = core::mem::size_of::<__SlateRecord_cdrom_h_832>() as i32;
    }
    let __v0: u32 = buflen as u32;
    cgc.buflen = __v0;
    cgc.cmd[8] = __v0 as u8;
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    if ret != 0 {
        return ret;
    }
    // return actual fill size
    buflen
}

// This macro makes sure we don't have to check on cdrom_device_ops
// existence in the run-time routines below. Change_capability is a
// hack to have the capability flags defined const, while we can still
// change it here without gcc complaining at every line.
/// the first prototypes used 0x2c as the page code for the mrw mode page,
/// subsequently this was changed to 0x03. probe the one used by this drive
fn cdrom_mrw_probe_pc(cdi: *mut cdrom_device_info) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as i32,
        CGC_DATA_READ,
    );
    cgc.timeout = HZ;
    cgc.quiet = 1;
    if cdrom_mode_sense(cdi, core::ptr::addr_of_mut!(cgc), MRW_MODE_PC, 0i32) == 0 {
        unsafe {
            (*cdi).mrw_mode_page = MRW_MODE_PC;
        }
        return 0;
    } else {
        if cdrom_mode_sense(cdi, core::ptr::addr_of_mut!(cgc), MRW_MODE_PC_PRE1, 0i32)
            == 0 {
            unsafe {
                (*cdi).mrw_mode_page = MRW_MODE_PC_PRE1;
            }
            return 0;
        }
    }
    1
}

fn cdrom_is_mrw(cdi: *mut cdrom_device_info, write: &mut i32) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut mfd: *mut mrw_feature_desc = core::ptr::null_mut();
    let mut buffer: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    let mut ret: i32 = 0;
    *write = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_GET_CONFIGURATION as u8;
    cgc.cmd[3] = CDF_MRW as u8;
    cgc.cmd[8] = core::mem::size_of::<[u8; 16]>() as u8;
    cgc.quiet = 1;
    let __v0: i32 = unsafe {
        (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    };
    ret = __v0;
    if __v0 != 0 {
        return ret;
    }
    mfd = buffer.0
        .as_mut_ptr()
        .wrapping_offset((core::mem::size_of::<feature_header>() as u64) as isize)
        as *mut mrw_feature_desc;
    if (unsafe { __swab16!((*mfd).feature_code as u16) as i32 }) != CDF_MRW {
        return 1;
    }
    *write = unsafe { (*mfd).__slate_bits_1.__get_write() as i32 };
    let __v1: i32 = cdrom_mrw_probe_pc(cdi);
    ret = __v1;
    if __v1 != 0 {
        *write = 0;
        return ret;
    }
    0
}

fn cdrom_mrw_bgformat(cdi: *mut cdrom_device_info, cont: i32) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: [u8; 12] = [0u8; 12];
    let mut ret: i32 = 0;
    printk__3!(
        c"\x016cdrom: %sstarting format\n".as_ptr() as *mut u8,
        if cont != 0 { c"Re".as_ptr() as *mut u8 } else { c"".as_ptr() as *mut u8 }
    );
    // FmtData bit set (bit 4), format type is 1
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 12]>() as i32,
        CGC_DATA_WRITE,
    );
    cgc.cmd[0] = GPCMD_FORMAT_UNIT as u8;
    cgc.cmd[1] = (1i32 << 4i32 | 1) as u8;
    cgc.timeout = 5i32.wrapping_mul(60i32).wrapping_mul(HZ);
    // 4 byte format list header, 8 byte format list descriptor
    buffer[1] = (1i32 << 1i32) as u8;
    buffer[3] = 8;
    // nr_blocks field
    buffer[4] = 255;
    buffer[5] = 255;
    buffer[6] = 255;
    buffer[7] = 255;
    buffer[8] = (0x24i32 << 2i32) as u8;
    buffer[11] = cont as u8;
    ret = unsafe {
        (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    };
    if ret != 0 {
        printk__2!(c"\x016cdrom: bgformat failed\n".as_ptr() as *mut u8);
    }
    ret
}

fn cdrom_mrw_bgformat_susp(cdi: *mut cdrom_device_info, immed: i32) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::null_mut::<()>(),
        0i32,
        CGC_DATA_NONE,
    );
    cgc.cmd[0] = GPCMD_CLOSE_TRACK as u8;
    // Session = 1, Track = 0
    cgc.cmd[1] = (immed != 0) as u8;
    cgc.cmd[2] = (1i32 << 1i32) as u8;
    cgc.timeout = 5i32.wrapping_mul(60i32).wrapping_mul(HZ);
    unsafe { (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) }
}

fn cdrom_mrw_exit(cdi: *mut cdrom_device_info) -> i32 {
    let mut di: __SlateRecord_cdrom_h_832 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(di) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 36usize) };
    }
    let mut ret: i32 = 0;
    ret = cdrom_get_disc_info(cdi, core::ptr::addr_of_mut!(di));
    if ret < 0 || ret < (offsetof__47!() as i32) {
        return 1;
    }
    ret = 0;
    if (di.__slate_bits_1.__get_mrw_status() as i32) == CDM_MRW_BGFORMAT_ACTIVE {
        printk__2!(
            c"\x016cdrom: issuing MRW background format suspend\n".as_ptr() as *mut u8
        );
        ret = cdrom_mrw_bgformat_susp(cdi, 0i32);
    }
    if ret == 0 && (unsafe { (*cdi).media_written }) != 0 {
        ret = cdrom_flush_cache(cdi);
    }
    ret
}

fn cdrom_mrw_set_lba_space(cdi: *mut cdrom_device_info, space: i32) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut mph: *mut mode_page_header = core::ptr::null_mut();
    let mut buffer: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    let mut ret: i32 = 0;
    let mut offset: i32 = 0;
    let mut size: i32 = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as i32,
        CGC_DATA_READ,
    );
    cgc.buffer = buffer.0.as_mut_ptr();
    cgc.buflen = core::mem::size_of::<[u8; 16]>() as u32;
    ret = cdrom_mode_sense(
        cdi,
        core::ptr::addr_of_mut!(cgc),
        unsafe { (*cdi).mrw_mode_page },
        0i32,
    );
    if ret != 0 {
        return ret;
    }
    mph = buffer.0.as_mut_ptr() as *mut mode_page_header;
    offset = unsafe { __swab16!((*mph).desc_length as u16) as i32 };
    size = unsafe { (__swab16!((*mph).mode_data_length as u16) as i32).wrapping_add(2) };
    buffer.0[offset.wrapping_add(3) as usize] = space as u8;
    cgc.buflen = size as u32;
    ret = cdrom_mode_select(cdi, core::ptr::addr_of_mut!(cgc));
    if ret != 0 {
        return ret;
    }
    unsafe {
        printk!(
            c"\x016cdrom: %s: mrw address space %s selected\n".as_ptr() as *mut u8,
            (*cdi).name.as_mut_ptr(),
            mrw_address_space.0[space as usize]
        );
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.register_cdrom")]
extern "C" fn register_cdrom(
    disk: *mut gendisk,
    mut cdi: *mut cdrom_device_info,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering register_cdrom\n".as_ptr() as *mut u8);
    }
    if (unsafe { (*cdo).open }) == None || (unsafe { (*cdo).release }) == None {
        return EINVAL.wrapping_neg();
    }
    if (unsafe { banner_printed }) == 0 {
        printk__2!(
            c"\x016cdrom: Uniform CD-ROM driver Revision: 3.20\n".as_ptr() as *mut u8
        );
        unsafe {
            banner_printed = 1;
        }
        cdrom_sysctl_register();
    }
    unsafe {
        (*cdi).disk = disk;
        (*disk).cdi = cdi;
    }
    if (unsafe { (*cdo).drive_status }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_DRIVE_STATUS != 0)
            as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "577: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 577b - ., 3; .popsection\n# {0}",
                    const 577i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_2,
                    sym __slate_asm_string_register_cdrom_3,
                    const 604i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "578: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 578b - ., 4; .popsection\n# {0}",
                    const 578i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).check_events }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability })
            & (CDC_MEDIA_CHANGED | CDC_SELECT_DISC) != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "579: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 579b - ., 3; .popsection\n# {0}",
                    const 579i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_4,
                    sym __slate_asm_string_register_cdrom_5,
                    const 606i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "580: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 580b - ., 4; .popsection\n# {0}",
                    const 580i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).tray_move }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability })
            & (CDC_CLOSE_TRAY | CDC_OPEN_TRAY) != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "581: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 581b - ., 3; .popsection\n# {0}",
                    const 581i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_6,
                    sym __slate_asm_string_register_cdrom_7,
                    const 607i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "582: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 582b - ., 4; .popsection\n# {0}",
                    const 582i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).lock_door }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_LOCK != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "583: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 583b - ., 3; .popsection\n# {0}",
                    const 583i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_8,
                    sym __slate_asm_string_register_cdrom_9,
                    const 608i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "584: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 584b - ., 4; .popsection\n# {0}",
                    const 584i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).select_speed }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_SELECT_SPEED != 0)
            as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "585: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 585b - ., 3; .popsection\n# {0}",
                    const 585i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_10,
                    sym __slate_asm_string_register_cdrom_11,
                    const 609i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "586: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 586b - ., 4; .popsection\n# {0}",
                    const 586i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).get_last_session }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_MULTI_SESSION
            != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "587: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 587b - ., 3; .popsection\n# {0}",
                    const 587i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_12,
                    sym __slate_asm_string_register_cdrom_13,
                    const 610i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "588: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 588b - ., 4; .popsection\n# {0}",
                    const 588i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).get_mcn }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_MCN != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "589: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 589b - ., 3; .popsection\n# {0}",
                    const 589i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_14,
                    sym __slate_asm_string_register_cdrom_15,
                    const 611i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "590: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 590b - ., 4; .popsection\n# {0}",
                    const 590i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).reset }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_RESET != 0)
            as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "591: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 591b - ., 3; .popsection\n# {0}",
                    const 591i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_16,
                    sym __slate_asm_string_register_cdrom_17,
                    const 612i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "592: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 592b - ., 4; .popsection\n# {0}",
                    const 592i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    if (unsafe { (*cdo).generic_packet }) == None {
        let __ret_warn_on: i32 = ((unsafe { (*cdo).capability }) & CDC_GENERIC_PACKET
            != 0) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            let __flags: i32 = 1i32 << 0i32 | (1i32 << 1i32 | BUGFLAG_TAINT!(9i32));
            unsafe {
                core::arch::asm!(
                    "593: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 593b - ., 3; .popsection\n# {0}",
                    const 593i32,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                    sym __slate_asm_string_register_cdrom_18,
                    sym __slate_asm_string_register_cdrom_19,
                    const 613i32,
                    const 2307i32,
                    const 16u64,
                    options(nostack, att_syntax),
                );
                core::arch::asm!(
                    "594: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 594b - ., 4; .popsection\n# {0}",
                    const 594i32,
                    options(nostack, att_syntax),
                );
            }
        }
        (__ret_warn_on != 0) as i64;
    }
    unsafe { (*cdi).__slate_bits_0.__set_mc_flags(0u32) };
    let __t0 = CDO_USE_FFLAGS as u32;
    unsafe { (*cdi).__slate_bits_0.__set_options(__t0) };
    unsafe {
        (*cdi).last_media_change_ms = ktime_to_ms(ktime_get());
    }
    if (unsafe { autoclose as i32 }) == 1 && CDROM_CAN!(CDC_CLOSE_TRAY, cdi) != 0 {
        let __t1 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
            | CDO_AUTO_CLOSE) as u32;
        unsafe { (*cdi).__slate_bits_0.__set_options(__t1) };
    }
    if (unsafe { autoeject as i32 }) == 1 && CDROM_CAN!(CDC_OPEN_TRAY, cdi) != 0 {
        let __t2 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
            | CDO_AUTO_EJECT) as u32;
        unsafe { (*cdi).__slate_bits_0.__set_options(__t2) };
    }
    if (unsafe { lockdoor as i32 }) == 1 {
        let __t3 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }) | CDO_LOCK)
            as u32;
        unsafe { (*cdi).__slate_bits_0.__set_options(__t3) };
    }
    if (unsafe { check_media_type as i32 }) == 1 {
        let __t4 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
            | CDO_CHECK_TYPE) as u32;
        unsafe { (*cdi).__slate_bits_0.__set_options(__t4) };
    }
    if (unsafe { (*(*cdi).ops).read_cdda_bpc }) != None {
        unsafe {
            (*cdi).cdda_method = CDDA_BPC_FULL;
        }
    } else {
        unsafe {
            (*cdi).cdda_method = CDDA_OLD;
        }
    }
    let __ret_warn_on: i32 = ((unsafe { (*cdo).generic_packet }) == None) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        let __flags: i32 = 1i32 << 0i32 | BUGFLAG_TAINT!(9i32);
        unsafe {
            core::arch::asm!(
                "595: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 595b - ., 3; .popsection\n# {0}",
                const 595i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 1b - ., 8; .popsection",
                sym __slate_asm_string_register_cdrom_20,
                sym __slate_asm_string_register_cdrom_21,
                const 632i32,
                const 2305i32,
                const 16u64,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "596: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 596b - ., 4; .popsection\n# {0}",
                const 596i32,
                options(nostack, att_syntax),
            );
        }
    }
    (__ret_warn_on != 0) as i64;
    // Propagate the drive's write support to the block layer so BLKROGET
    // reflects actual write capability. Drivers that use GET CONFIGURATION
    // features (CDC_MRW_W, CDC_RAM) must have called
    // cdrom_probe_write_features() before register_cdrom() so the mask is
    // complete here.
    unsafe {
        set_disk_ro(
            disk,
            CDROM_CAN!(CDC_DVD_RAM | CDC_MRW_W | CDC_RAM | CDC_CD_RW, cdi) == 0,
        )
    };
    if 0x1 & CD_REG_UNREG != 0 || (unsafe { debug as i32 }) == 1 {
        unsafe {
            no_printk!(
                c"\x017cdrom: drive \"/dev/%s\" registered\n".as_ptr() as *mut u8,
                (*cdi).name.as_mut_ptr()
            );
        }
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    list_add(
        unsafe { core::ptr::addr_of_mut!((*cdi).list) },
        core::ptr::addr_of_mut!(cdrom_list),
    );
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    0
}

static mut banner_printed: u8 = unsafe { core::mem::zeroed() };

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_register_cdrom_597: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut gendisk, *mut cdrom_device_info) -> i32>, *mut ()>(
        Some(register_cdrom),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.unregister_cdrom")]
extern "C" fn unregister_cdrom(cdi: *mut cdrom_device_info) {
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering unregister_cdrom\n".as_ptr() as *mut u8);
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    list_del(unsafe { core::ptr::addr_of_mut!((*cdi).list) });
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    if 0x1 & CD_REG_UNREG != 0 || (unsafe { debug as i32 }) == 1 {
        unsafe {
            no_printk!(
                c"\x017cdrom: drive \"/dev/%s\" unregistered\n".as_ptr() as *mut u8,
                (*cdi).name.as_mut_ptr()
            );
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_unregister_cdrom_598: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info)>, *mut ()>(
        Some(unregister_cdrom),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_get_media_event")]
extern "C" fn cdrom_get_media_event(
    cdi: *mut cdrom_device_info,
    med: *mut media_event_desc,
) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: [u8; 8] = [0u8; 8];
    let eh: *mut event_header = buffer.as_mut_ptr() as *mut event_header;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 8]>() as i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_GET_EVENT_STATUS_NOTIFICATION as u8;
    cgc.cmd[1] = 1; // IMMED
    cgc.cmd[4] = (1i32 << 4i32) as u8; // media event
    cgc.cmd[8] = core::mem::size_of::<[u8; 8]>() as u8;
    cgc.quiet = 1;
    if (unsafe {
        (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    }) != 0 {
        return 1;
    }
    if (unsafe { (__swab16!((*eh).data_len as u16) as i32) as u64 })
        < (core::mem::size_of::<media_event_desc>() as u64) {
        return 1;
    }
    if (unsafe { (*eh).__slate_bits_0.__get_nea() as i32 }) != 0
        || (unsafe { (*eh).__slate_bits_0.__get_notification_class() as i32 }) != 0x4 {
        return 1;
    }
    unsafe {
        memcpy(
            med as *mut (),
            buffer
                .as_mut_ptr()
                .wrapping_offset((core::mem::size_of::<event_header>() as u64) as isize)
                as *const (),
            core::mem::size_of::<media_event_desc>() as u64,
        )
    };
    0
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_get_media_event_599: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut media_event_desc) -> i32>, *mut ()>(
        Some(cdrom_get_media_event),
    )
};

fn cdrom_get_random_writable(
    cdi: *mut cdrom_device_info,
    rfd: *mut rwrt_feature_desc,
) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 24]> = __SlateAlign16([0u8; 24]);
    let mut ret: i32 = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 24]>() as i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_GET_CONFIGURATION as u8; // often 0x46
    cgc.cmd[3] = CDF_RWRT as u8; // often 0x0020
    cgc.cmd[8] = core::mem::size_of::<[u8; 24]>() as u8; // often 0x18
    cgc.quiet = 1;
    let __v0: i32 = unsafe {
        (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    };
    ret = __v0;
    if __v0 != 0 {
        return ret;
    }
    unsafe {
        memcpy(
            rfd as *mut (),
            buffer.0
                .as_mut_ptr()
                .wrapping_offset(
                    (core::mem::size_of::<feature_header>() as u64) as isize,
                ) as *const (),
            core::mem::size_of::<rwrt_feature_desc>() as u64,
        )
    };
    0
}

fn cdrom_has_defect_mgt(cdi: *mut cdrom_device_info) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 16]> = __SlateAlign16([0u8; 16]);
    let mut feature_code: *mut u16 = core::ptr::null_mut();
    let mut ret: i32 = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 16]>() as i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_GET_CONFIGURATION as u8;
    cgc.cmd[3] = CDF_HWDM as u8;
    cgc.cmd[8] = core::mem::size_of::<[u8; 16]>() as u8;
    cgc.quiet = 1;
    let __v0: i32 = unsafe {
        (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    };
    ret = __v0;
    if __v0 != 0 {
        return ret;
    }
    feature_code = buffer.0
        .as_mut_ptr()
        .wrapping_offset((core::mem::size_of::<feature_header>() as u64) as isize)
        as *mut u16;
    if (unsafe { __swab16!(*feature_code as u16) as i32 }) == CDF_HWDM {
        return 0;
    }
    1
}

fn cdrom_is_random_writable(cdi: *mut cdrom_device_info, write: &mut i32) -> i32 {
    let mut rfd: rwrt_feature_desc = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(rfd) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut ret: i32 = 0;
    *write = 0;
    let __v0: i32 = cdrom_get_random_writable(cdi, core::ptr::addr_of_mut!(rfd));
    ret = __v0;
    if __v0 != 0 {
        return ret;
    }
    if CDF_RWRT == (__swab16!(rfd.feature_code as u16) as i32) {
        *write = 1;
    }
    0
}

/// Probe write-related MMC features via GET CONFIGURATION and update
/// cdi->mask accordingly. Drivers that populate cdi->mask from the MODE SENSE
/// capabilities page (e.g. sr) should call this after those MODE SENSE bits
/// have been set but before register_cdrom(), so that the full set of
/// write-capability bits is known by the time register_cdrom() decides on the
/// initial read-only state of the disk.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_probe_write_features")]
extern "C" fn cdrom_probe_write_features(mut cdi: *mut cdrom_device_info) {
    let mut mrw: bool = false;
    let mut mrw_write: i32 = 0;
    let mut ram_write: i32 = 0;
    mrw = false;
    if cdrom_is_mrw(cdi, &mut mrw_write) == 0 {
        mrw = true;
    }
    if CDROM_CAN!(CDC_MO_DRIVE, cdi) != 0 {
        ram_write = 1;
    } else {
        cdrom_is_random_writable(cdi, &mut ram_write);
    }
    if mrw {
        unsafe {
            (*cdi).mask &= !CDC_MRW;
        }
    } else {
        unsafe {
            (*cdi).mask |= CDC_MRW;
        }
    }
    if mrw_write != 0 {
        unsafe {
            (*cdi).mask &= !CDC_MRW_W;
        }
    } else {
        unsafe {
            (*cdi).mask |= CDC_MRW_W;
        }
    }
    if ram_write != 0 {
        unsafe {
            (*cdi).mask &= !CDC_RAM;
        }
    } else {
        unsafe {
            (*cdi).mask |= CDC_RAM;
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_probe_write_features_600: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info)>, *mut ()>(
        Some(cdrom_probe_write_features),
    )
};

fn cdrom_media_erasable(cdi: *mut cdrom_device_info) -> i32 {
    let mut di: __SlateRecord_cdrom_h_832 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(di) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 36usize) };
    }
    let mut ret: i32 = 0;
    ret = cdrom_get_disc_info(cdi, core::ptr::addr_of_mut!(di));
    if ret < 0 || (ret as u64) < offsetof__66!() {
        return -1;
    }
    di.__slate_bits_0.__get_erasable() as i32
}

/// FIXME: check RO bit
fn cdrom_dvdram_open_write(cdi: *mut cdrom_device_info) -> i32 {
    let ret: i32 = cdrom_media_erasable(cdi);
    // allow writable open if media info read worked and media is
    // erasable, _or_ if it fails since not all drives support it
    if ret == 0 {
        return 1;
    }
    0
}

fn cdrom_mrw_open_write(cdi: *mut cdrom_device_info) -> i32 {
    let mut di: __SlateRecord_cdrom_h_832 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(di) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 36usize) };
    }
    let mut ret: i32 = 0;
    // always reset to DMA lba space on open
    if cdrom_mrw_set_lba_space(cdi, MRW_LBA_DMA) != 0 {
        printk__2!(
            c"\x013cdrom: failed setting lba address space\n".as_ptr() as *mut u8
        );
        return 1;
    }
    ret = cdrom_get_disc_info(cdi, core::ptr::addr_of_mut!(di));
    if ret < 0 || (ret as u64) < offsetof__47!() {
        return 1;
    }
    if (di.__slate_bits_0.__get_erasable() as i32) == 0 {
        return 1;
    }
    // mrw_status
    // 0	-	not MRW formatted
    // 1	-	MRW bgformat started, but not running or complete
    // 2	-	MRW bgformat in progress
    // 3	-	MRW formatting complete
    ret = 0;
    unsafe {
        printk__3!(
            c"\x016cdrom: open: mrw_status '%s'\n".as_ptr() as *mut u8,
            mrw_format_status.0[di.__slate_bits_1.__get_mrw_status() as usize]
        );
    }
    if (di.__slate_bits_1.__get_mrw_status() as i32) == 0 {
        ret = 1;
    } else {
        if (di.__slate_bits_1.__get_mrw_status() as i32) == CDM_MRW_BGFORMAT_INACTIVE
            && unsafe { mrw_format_restart } {
            ret = cdrom_mrw_bgformat(cdi, 1i32);
        }
    }
    ret
}

fn mo_open_write(cdi: *mut cdrom_device_info) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 255]> = __SlateAlign16([0u8; 255]);
    let mut ret: i32 = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::addr_of_mut!(buffer.0) as *mut (),
        4i32,
        CGC_DATA_READ,
    );
    cgc.quiet = 1;
    // obtain write protect information as per
    // drivers/scsi/sd.c:sd_read_write_protect_flag
    ret = cdrom_mode_sense(cdi, core::ptr::addr_of_mut!(cgc), GPMODE_ALL_PAGES, 0i32);
    if ret != 0 {
        ret = cdrom_mode_sense(
            cdi,
            core::ptr::addr_of_mut!(cgc),
            GPMODE_VENDOR_PAGE,
            0i32,
        );
    }
    if ret != 0 {
        cgc.buflen = 255;
        ret = cdrom_mode_sense(
            cdi,
            core::ptr::addr_of_mut!(cgc),
            GPMODE_ALL_PAGES,
            0i32,
        );
    }
    // drive gave us no info, let the user go ahead
    if ret != 0 {
        return 0;
    }
    (buffer.0[3] as i32) & 0x80
}

fn cdrom_ram_open_write(cdi: *mut cdrom_device_info) -> i32 {
    let mut rfd: rwrt_feature_desc = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(rfd) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut ret: i32 = 0;
    let __v0: i32 = cdrom_has_defect_mgt(cdi);
    ret = __v0;
    if __v0 != 0 {
        return ret;
    }
    let __v1: i32 = cdrom_get_random_writable(cdi, core::ptr::addr_of_mut!(rfd));
    ret = __v1;
    if __v1 != 0 {
        return ret;
    } else {
        if CDF_RWRT == (__swab16!(rfd.feature_code as u16) as i32) {
            ret = ((rfd.__slate_bits_0.__get_curr() as i32) == 0) as i32;
        }
    }
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: can open for random write\n".as_ptr() as *mut u8);
    }
    ret
}

fn cdrom_mmc3_profile(cdi: *mut cdrom_device_info) {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 32]> = __SlateAlign16([0u8; 32]);
    let mut mmc3_profile: i32 = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 32]>() as i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_GET_CONFIGURATION as u8;
    cgc.cmd[1] = 0;
    cgc.cmd[3] = 0;
    cgc.cmd[2] = 0; // Starting Feature Number
    cgc.cmd[8] = core::mem::size_of::<[u8; 32]>() as u8; // Allocation Length
    cgc.quiet = 1;
    if (unsafe {
        (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    }) != 0 {
        mmc3_profile = 0xffff;
    } else {
        mmc3_profile = (buffer.0[6] as i32) << 8i32 | (buffer.0[7] as i32);
    }
    unsafe {
        (*cdi).mmc3_profile = mmc3_profile as u16;
    }
}

fn cdrom_is_dvd_rw(cdi: *mut cdrom_device_info) -> i32 {
    match unsafe { (*cdi).mmc3_profile as i32 } {
        0x12 | 0x1a | 0x43 => {
            return 0; // DVD-RAM
            // DVD+RW
            // BD-RE
        }
        _ => {
            return 1;
        }
    }
    unsafe { core::mem::zeroed() }
}

/// returns 0 for ok to open write, non-0 to disallow
fn cdrom_open_write(mut cdi: *mut cdrom_device_info) -> i32 {
    let mut ret: i32 = 1;
    if CDROM_CAN!(CDC_MRW_W, cdi) != 0 {
        ret = cdrom_mrw_open_write(cdi);
    } else {
        if CDROM_CAN!(CDC_DVD_RAM, cdi) != 0 {
            ret = cdrom_dvdram_open_write(cdi);
        } else {
            if CDROM_CAN!(CDC_RAM, cdi) != 0
                && CDROM_CAN!(
                    CDC_CD_R | CDC_CD_RW | CDC_DVD | CDC_DVD_R | CDC_MRW | CDC_MO_DRIVE,
                    cdi
                ) == 0 {
                ret = cdrom_ram_open_write(cdi);
            } else {
                if CDROM_CAN!(CDC_MO_DRIVE, cdi) != 0 {
                    ret = mo_open_write(cdi);
                } else {
                    if cdrom_is_dvd_rw(cdi) == 0 {
                        ret = 0;
                    }
                }
            }
        }
    }
    ret
}

fn cdrom_dvd_rw_close_write(cdi: *mut cdrom_device_info) {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    if (unsafe { (*cdi).mmc3_profile as i32 }) != 0x1a {
        if 0x1 & CD_CLOSE != 0 || (unsafe { debug as i32 }) == 1 {
            unsafe {
                no_printk!(
                    c"\x017cdrom: %s: No DVD+RW\n".as_ptr() as *mut u8,
                    (*cdi).name.as_mut_ptr()
                );
            }
        }
        return;
    }
    if (unsafe { (*cdi).media_written }) == 0 {
        if 0x1 & CD_CLOSE != 0 || (unsafe { debug as i32 }) == 1 {
            unsafe {
                no_printk!(
                    c"\x017cdrom: %s: DVD+RW media clean\n".as_ptr() as *mut u8,
                    (*cdi).name.as_mut_ptr()
                );
            }
        }
        return;
    }
    unsafe {
        printk__3!(
            c"\x016cdrom: %s: dirty DVD+RW media, \"finalizing\"\n".as_ptr() as *mut u8,
            (*cdi).name.as_mut_ptr()
        );
    }
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::null_mut::<()>(),
        0i32,
        CGC_DATA_NONE,
    );
    cgc.cmd[0] = GPCMD_FLUSH_CACHE as u8;
    cgc.timeout = 30i32.wrapping_mul(HZ);
    unsafe { (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::null_mut::<()>(),
        0i32,
        CGC_DATA_NONE,
    );
    cgc.cmd[0] = GPCMD_CLOSE_TRACK as u8;
    cgc.timeout = 3000i32.wrapping_mul(HZ);
    cgc.quiet = 1;
    unsafe { (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::null_mut::<()>(),
        0i32,
        CGC_DATA_NONE,
    );
    cgc.cmd[0] = GPCMD_CLOSE_TRACK as u8;
    cgc.cmd[2] = 2; // Close session
    cgc.quiet = 1;
    cgc.timeout = 3000i32.wrapping_mul(HZ);
    unsafe { (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    unsafe {
        (*cdi).media_written = 0;
    }
}

/// badly broken, I know. Is due for a fixup anytime.
fn cdrom_count_tracks(
    mut cdi: *mut cdrom_device_info,
    tracks: &mut __SlateRecord_cdrom_h_115,
) {
    let mut header: cdrom_tochdr = cdrom_tochdr::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(header) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 2usize) };
    }
    let mut entry: cdrom_tocentry = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(entry) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let mut ret: i32 = 0;
    let mut i: i32 = 0;
    (*tracks).data = 0;
    (*tracks).audio = 0;
    (*tracks).cdi = 0;
    (*tracks).xa = 0;
    (*tracks).error = 0;
    if 0x1 & CD_COUNT_TRACKS != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering cdrom_count_tracks\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        (*tracks).error = CDS_NO_INFO as i64;
        return;
    }
    // Grab the TOC header so we can see how many tracks there are
    ret = unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(
            cdi,
            CDROMREADTOCHDR as u32,
            core::ptr::addr_of_mut!(header) as *mut (),
        )
    };
    if ret != 0 {
        if ret == ENOMEDIUM.wrapping_neg() {
            (*tracks).error = CDS_NO_DISC as i64;
        } else {
            (*tracks).error = CDS_NO_INFO as i64;
        }
        return;
    }
    // check what type of tracks are on this disc
    entry.cdte_format = CDROM_MSF as u8;
    i = header.cdth_trk0 as i32;
    while i <= (header.cdth_trk1 as i32) {
        entry.cdte_track = i as u8;
        if (unsafe {
            (*(*cdi).ops).audio_ioctl
                .unwrap()(
                cdi,
                CDROMREADTOCENTRY as u32,
                core::ptr::addr_of_mut!(entry) as *mut (),
            )
        }) != 0 {
            (*tracks).error = CDS_NO_INFO as i64;
            return;
        }
        if (entry.__slate_bits_0.__get_cdte_ctrl() as i32) & CDROM_DATA_TRACK != 0 {
            if (entry.cdte_format as i32) == 0x10 {
                (*tracks).cdi = (*tracks).cdi.wrapping_add(1);
            } else {
                if (entry.cdte_format as i32) == 0x20 {
                    (*tracks).xa = (*tracks).xa.wrapping_add(1);
                } else {
                    (*tracks).data = (*tracks).data.wrapping_add(1);
                }
            }
        } else {
            (*tracks).audio = (*tracks).audio.wrapping_add(1);
        }
        if 0x1 & CD_COUNT_TRACKS != 0 || (unsafe { debug as i32 }) == 1 {
            no_printk!(
                c"\x017cdrom: track %d: format=%d, ctrl=%d\n".as_ptr() as *mut u8,
                i,
                entry.cdte_format as i32,
                entry.__slate_bits_0.__get_cdte_ctrl() as i32
            );
        }
        i = i.wrapping_add(1);
    }
    if 0x1 & CD_COUNT_TRACKS != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk!(
            c"\x017cdrom: disc has %d tracks: %d=audio %d=data %d=Cd-I %d=XA\n".as_ptr()
                as *mut u8,
            header.cdth_trk1 as i32,
            (*tracks).audio,
            (*tracks).data,
            (*tracks).cdi,
            (*tracks).xa
        );
    }
}

fn open_for_data(mut cdi: *mut cdrom_device_info) -> i32 {
    let mut ret: i32 = 0;
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut tracks: __SlateRecord_cdrom_h_115 = __SlateRecord_cdrom_h_115::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tracks) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering open_for_data\n".as_ptr() as *mut u8);
    }
    // Check if the driver can report drive status.  If it can, we
    // can do clever things.  If it can't, well, we at least tried!
    '__slate_break_1: {
        if (unsafe { (*cdo).drive_status }) != None {
            ret = unsafe { (*cdo).drive_status.unwrap()(cdi, CDSL_CURRENT) };
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk!(c"\x017cdrom: drive_status=%d\n".as_ptr() as *mut u8, ret);
            }
            if ret == CDS_TRAY_OPEN {
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: the tray is open...\n".as_ptr() as *mut u8
                    );
                }
                // can/may i close it?
                if CDROM_CAN!(CDC_CLOSE_TRAY, cdi) != 0
                    && (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                        & CDO_AUTO_CLOSE != 0 {
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: trying to close the tray\n".as_ptr() as *mut u8
                        );
                    }
                    ret = unsafe { (*cdo).tray_move.unwrap()(cdi, 0i32) };
                    if ret != 0 {
                        if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                            no_printk__2!(
                                c"\x017cdrom: bummer. tried to close the tray but failed.\n"
                                    .as_ptr() as *mut u8
                            );
                        }
                        // Ignore the error from the low
                        // level driver.  We don't care why it
                        // couldn't close the tray.  We only care
                        // that there is no disc in the drive,
                        // since that is the _REAL_ problem here.
                        ret = ENOMEDIUM.wrapping_neg();
                        break '__slate_break_1;
                    }
                } else {
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: bummer. this drive can't close the tray.\n"
                                .as_ptr() as *mut u8
                        );
                    }
                    ret = ENOMEDIUM.wrapping_neg();
                    break '__slate_break_1;
                }
                // Ok, the door should be closed now.. Check again
                ret = unsafe { (*cdo).drive_status.unwrap()(cdi, CDSL_CURRENT) };
                if ret == CDS_NO_DISC || ret == CDS_TRAY_OPEN {
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: bummer. the tray is still not closed.\n"
                                .as_ptr() as *mut u8
                        );
                    }
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: tray might not contain a medium\n".as_ptr()
                                as *mut u8
                        );
                    }
                    ret = ENOMEDIUM.wrapping_neg();
                    break '__slate_break_1;
                }
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: the tray is now closed\n".as_ptr() as *mut u8
                    );
                }
            }
            // the door should be closed now, check for the disc
            ret = unsafe { (*cdo).drive_status.unwrap()(cdi, CDSL_CURRENT) };
            if ret != CDS_DISC_OK {
                ret = ENOMEDIUM.wrapping_neg();
                break '__slate_break_1;
            }
        }
        cdrom_count_tracks(cdi, &mut tracks);
        if tracks.error == (CDS_NO_DISC as i64) {
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk__2!(c"\x017cdrom: bummer. no disc.\n".as_ptr() as *mut u8);
            }
            ret = ENOMEDIUM.wrapping_neg();
        } else {
            // CD-Players which don't use O_NONBLOCK, workman
            // for example, need bit CDO_CHECK_TYPE cleared!
            if tracks.data == 0 {
                if (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                    & CDO_CHECK_TYPE != 0 {
                    // give people a warning shot, now that CDO_CHECK_TYPE
                    // is the default case!
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: bummer. wrong media type.\n".as_ptr()
                                as *mut u8
                        );
                    }
                    if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk!(
                            c"\x017cdrom: pid %d must open device O_NONBLOCK!\n".as_ptr()
                                as *mut u8,
                            task_pid_nr(get_current()) as u32
                        );
                    }
                    ret = EMEDIUMTYPE.wrapping_neg();
                    break '__slate_break_1;
                } else {
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: wrong media type, but CDO_CHECK_TYPE not set\n"
                                .as_ptr() as *mut u8
                        );
                    }
                }
            }
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk__2!(
                    c"\x017cdrom: all seems well, opening the device\n".as_ptr()
                        as *mut u8
                );
            }
            // all seems well, we can open the device
            ret = unsafe { (*cdo).open.unwrap()(cdi, 0i32) }; // open for data
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk!(
                    c"\x017cdrom: opening the device gave me %d\n".as_ptr() as *mut u8,
                    ret
                );
            }
            // After all this careful checking, we shouldn't have problems
            // opening the device, but we don't want the device locked if
            // this somehow fails...
            if ret != 0 {
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: open device failed\n".as_ptr() as *mut u8
                    );
                }
            } else {
                if CDROM_CAN!(CDC_LOCK, cdi) != 0
                    && (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                        & CDO_LOCK != 0 {
                    unsafe { (*cdo).lock_door.unwrap()(cdi, 1i32) };
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(c"\x017cdrom: door locked\n".as_ptr() as *mut u8);
                    }
                }
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: device opened successfully\n".as_ptr() as *mut u8
                    );
                }
                return ret;
                // Something failed.  Try to unlock the drive, because some drivers
                // (notably ide-cd) lock the drive after every command.  This produced
                // a nasty bug where after mount failed, the drive would remain locked!
                // This ensures that the drive gets unlocked after a mount fails.  This
                // is a goto to avoid bloating the driver with redundant code.
            }
        }
    }
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: open failed\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_LOCK, cdi) != 0
        && (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }) & CDO_LOCK != 0 {
        unsafe { (*cdo).lock_door.unwrap()(cdi, 0i32) };
        if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
            no_printk__2!(c"\x017cdrom: door unlocked\n".as_ptr() as *mut u8);
        }
    }
    ret
}

/// We use the open-option O_NONBLOCK to indicate that the
/// purpose of opening is only for subsequent ioctl() calls; no device
/// integrity checks are performed.
///
/// We hope that all cd-player programs will adopt this convention. It
/// is in their own interest: device control becomes a lot easier
/// this way.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_open")]
extern "C" fn cdrom_open(mut cdi: *mut cdrom_device_info, mode: u32) -> i32 {
    let mut ret: i32 = 0;
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering cdrom_open\n".as_ptr() as *mut u8);
    }
    // if this was a O_NONBLOCK open and we should honor the flags,
    // do a quick open without drive/disc integrity checks.
    unsafe {
        (*cdi).use_count = (*cdi).use_count.wrapping_add(1);
    }
    '__slate_break_1: {
        '__slate_break_2: {
            if mode & BLK_OPEN_NDELAY != 0
                && (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                    & CDO_USE_FFLAGS != 0 {
                ret = unsafe { (*(*cdi).ops).open.unwrap()(cdi, 1i32) };
            } else {
                ret = open_for_data(cdi);
                if ret != 0 {
                    break '__slate_break_1;
                }
                if CDROM_CAN!(CDC_GENERIC_PACKET, cdi) != 0 {
                    cdrom_mmc3_profile(cdi);
                }
                if mode & BLK_OPEN_WRITE != 0 {
                    ret = EROFS.wrapping_neg();
                    if cdrom_open_write(cdi) != 0 {
                        break '__slate_break_2;
                    }
                    if CDROM_CAN!(CDC_RAM, cdi) == 0 {
                        break '__slate_break_2;
                    }
                    ret = 0;
                    unsafe {
                        (*cdi).media_written = 0;
                    }
                }
                unsafe {
                    (*cdi).opened_for_data = true;
                }
            }
            if ret != 0 {
                break '__slate_break_1;
            }
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                unsafe {
                    no_printk!(
                        c"\x017cdrom: Use count for \"/dev/%s\" now %d\n".as_ptr()
                            as *mut u8,
                        (*cdi).name.as_mut_ptr(),
                        (*cdi).use_count
                    );
                }
            }
            return 0;
        }
        if CDROM_CAN!(CDC_LOCK, cdi) != 0
            && (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }) & CDO_LOCK
                != 0 {
            unsafe { (*(*cdi).ops).lock_door.unwrap()(cdi, 0i32) };
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk__2!(c"\x017cdrom: door unlocked\n".as_ptr() as *mut u8);
            }
        }
        unsafe { (*(*cdi).ops).release.unwrap()(cdi) };
    }
    unsafe {
        (*cdi).use_count = (*cdi).use_count.wrapping_sub(1);
    }
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_open_601: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, u32) -> i32>, *mut ()>(
        Some(cdrom_open),
    )
};

/// This code is similar to that in open_for_data. The routine is called
/// whenever an audio play operation is requested.
fn check_for_audio_disc(
    mut cdi: *mut cdrom_device_info,
    cdo: *const cdrom_device_ops,
) -> i32 {
    let mut ret: i32 = 0;
    let mut tracks: __SlateRecord_cdrom_h_115 = __SlateRecord_cdrom_h_115::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tracks) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering check_for_audio_disc\n".as_ptr() as *mut u8
        );
    }
    if (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }) & CDO_CHECK_TYPE == 0 {
        return 0;
    }
    if (unsafe { (*cdo).drive_status }) != None {
        ret = unsafe { (*cdo).drive_status.unwrap()(cdi, CDSL_CURRENT) };
        if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
            no_printk!(c"\x017cdrom: drive_status=%d\n".as_ptr() as *mut u8, ret);
        }
        if ret == CDS_TRAY_OPEN {
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk__2!(c"\x017cdrom: the tray is open...\n".as_ptr() as *mut u8);
            }
            // can/may i close it?
            if CDROM_CAN!(CDC_CLOSE_TRAY, cdi) != 0
                && (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                    & CDO_AUTO_CLOSE != 0 {
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: trying to close the tray\n".as_ptr() as *mut u8
                    );
                }
                ret = unsafe { (*cdo).tray_move.unwrap()(cdi, 0i32) };
                if ret != 0 {
                    if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                        no_printk__2!(
                            c"\x017cdrom: bummer. tried to close tray but failed.\n"
                                .as_ptr() as *mut u8
                        );
                    }
                    // Ignore the error from the low
                    // level driver.  We don't care why it
                    // couldn't close the tray.  We only care
                    // that there is no disc in the drive,
                    // since that is the _REAL_ problem here.
                    return ENOMEDIUM.wrapping_neg();
                }
            } else {
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: bummer. this driver can't close the tray.\n"
                            .as_ptr() as *mut u8
                    );
                }
                return ENOMEDIUM.wrapping_neg();
            }
            // Ok, the door should be closed now.. Check again
            ret = unsafe { (*cdo).drive_status.unwrap()(cdi, CDSL_CURRENT) };
            if ret == CDS_NO_DISC || ret == CDS_TRAY_OPEN {
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: bummer. the tray is still not closed.\n".as_ptr()
                            as *mut u8
                    );
                }
                return ENOMEDIUM.wrapping_neg();
            }
            if ret != CDS_DISC_OK {
                if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: bummer. disc isn't ready.\n".as_ptr() as *mut u8
                    );
                }
                return EIO.wrapping_neg();
            }
            if 0x1 & CD_OPEN != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk__2!(
                    c"\x017cdrom: the tray is now closed\n".as_ptr() as *mut u8
                );
            }
        }
    }
    cdrom_count_tracks(cdi, &mut tracks);
    if tracks.error != 0 {
        return tracks.error as i32;
    }
    if tracks.audio == 0 {
        return EMEDIUMTYPE.wrapping_neg();
    }
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_release")]
extern "C" fn cdrom_release(mut cdi: *mut cdrom_device_info) {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    if 0x1 & CD_CLOSE != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering cdrom_release\n".as_ptr() as *mut u8);
    }
    if (unsafe { (*cdi).use_count }) > 0 {
        unsafe {
            (*cdi).use_count = (*cdi).use_count.wrapping_sub(1);
        }
    }
    if (unsafe { (*cdi).use_count }) == 0 {
        if 0x1 & CD_CLOSE != 0 || (unsafe { debug as i32 }) == 1 {
            unsafe {
                no_printk!(
                    c"\x017cdrom: Use count for \"/dev/%s\" now zero\n".as_ptr()
                        as *mut u8,
                    (*cdi).name.as_mut_ptr()
                );
            }
        }
        cdrom_dvd_rw_close_write(cdi);
        if CDROM_CAN!(CDC_MRW_W, cdi) != 0 {
            cdrom_mrw_exit(cdi);
        }
        if (unsafe { (*cdo).capability }) & CDC_LOCK != 0
            && (unsafe { (*cdi).__slate_bits_1.__get_keeplocked() as i32 }) == 0 {
            if 0x1 & CD_CLOSE != 0 || (unsafe { debug as i32 }) == 1 {
                no_printk__2!(c"\x017cdrom: Unlocking door!\n".as_ptr() as *mut u8);
            }
            unsafe { (*cdo).lock_door.unwrap()(cdi, 0i32) };
        }
    }
    unsafe { (*cdo).release.unwrap()(cdi) };
    if (unsafe { (*cdi).use_count }) == 0 && unsafe { (*cdi).opened_for_data } {
        if (unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }) & CDO_AUTO_EJECT
            != 0 && CDROM_CAN!(CDC_OPEN_TRAY, cdi) != 0 {
            unsafe { (*cdo).tray_move.unwrap()(cdi, 1i32) };
        }
        unsafe {
            (*cdi).opened_for_data = false;
        }
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_release_602: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info)>, *mut ()>(
        Some(cdrom_release),
    )
};

fn cdrom_read_mech_status(
    cdi: *mut cdrom_device_info,
    buf: *mut cdrom_changer_info,
) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut length: i32 = 0;
    // Sanyo changer isn't spec compliant (doesn't use regular change
    // LOAD_UNLOAD command, and it doesn't implement the mech status
    // command below
    if (unsafe { (*cdi).__slate_bits_1.__get_sanyo_slot() as i32 }) != 0 {
        unsafe {
            (*buf).hdr.nslots = 3;
        }
        let __t0 = (if (unsafe { (*cdi).__slate_bits_1.__get_sanyo_slot() as i32 })
            == 3 {
            0i32
        } else {
            unsafe { (*cdi).__slate_bits_1.__get_sanyo_slot() as i32 }
        }) as u8;
        unsafe { (*buf).hdr.__slate_bits_0.__set_curslot(__t0) };
        length = 0;
        while length < 3 {
            unsafe {
                (*(*buf).slots
                        .as_mut_ptr()
                        .wrapping_offset(length as isize)).__slate_bits_0
                    .__set_disc_present(1u8)
            };
            unsafe {
                (*(*buf).slots
                        .as_mut_ptr()
                        .wrapping_offset(length as isize)).__slate_bits_0
                    .__set_change(0u8)
            };
            length = length.wrapping_add(1);
        }
        return 0;
    }
    length = (core::mem::size_of::<cdrom_mechstat_header>() as u64)
        .wrapping_add(
            unsafe {
                ((*cdi).capacity as u64)
                    .wrapping_mul(core::mem::size_of::<cdrom_slot>() as u64)
            },
        ) as i32;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buf as *mut (),
        length,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_MECHANISM_STATUS as u8;
    cgc.cmd[8] = (length >> 8i32 & 0xff) as u8;
    cgc.cmd[9] = (length & 0xff) as u8;
    unsafe { (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) }
}

fn cdrom_slot_status(cdi: *mut cdrom_device_info, slot: i32) -> i32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut info: *mut cdrom_changer_info = core::ptr::null_mut();
    let mut ret: i32 = 0;
    if 0x1 & CD_CHANGER != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering cdrom_slot_status()\n".as_ptr() as *mut u8);
    }
    if (unsafe { (*cdi).__slate_bits_1.__get_sanyo_slot() as i32 }) != 0 {
        return CDS_NO_INFO;
    }
    let mut __v1: *mut cdrom_changer_info;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<cdrom_changer_info>() as u64,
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
    __v1 = __v2 as *mut cdrom_changer_info;
    info = __v1;
    if ::slate_support::opaque_is_null(info) {
        return ENOMEM.wrapping_neg();
    }
    let __v6: i32 = cdrom_read_mech_status(cdi, info);
    ret = __v6;
    if __v6 == 0 {
        if (unsafe {
            (*(*info).slots.as_mut_ptr().wrapping_offset(slot as isize)).__slate_bits_0
                .__get_disc_present() as i32
        }) != 0 {
            ret = CDS_DISC_OK;
        } else {
            ret = CDS_NO_DISC;
        }
    }
    unsafe { kfree(info as *const ()) };
    ret
}

/// Return the number of slots for an ATAPI/SCSI cdrom,
/// return 1 if not a changer.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_number_of_slots")]
extern "C" fn cdrom_number_of_slots(cdi: *mut cdrom_device_info) -> i32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut nslots: i32 = 1;
    let mut info: *mut cdrom_changer_info = core::ptr::null_mut();
    if 0x1 & CD_CHANGER != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering cdrom_number_of_slots()\n".as_ptr() as *mut u8
        );
    }
    // cdrom_read_mech_status requires a valid value for capacity:
    unsafe {
        (*cdi).capacity = 0;
    }
    let mut __v1: *mut cdrom_changer_info;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<cdrom_changer_info>() as u64,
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
    __v1 = __v2 as *mut cdrom_changer_info;
    info = __v1;
    if ::slate_support::opaque_is_null(info) {
        return ENOMEM.wrapping_neg();
    }
    if cdrom_read_mech_status(cdi, info) == 0 {
        nslots = unsafe { (*info).hdr.nslots as i32 };
    }
    unsafe { kfree(info as *const ()) };
    nslots
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_number_of_slots_603: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info) -> i32>, *mut ()>(
        Some(cdrom_number_of_slots),
    )
};

/// If SLOT < 0, unload the current slot.  Otherwise, try to load SLOT.
fn cdrom_load_unload(cdi: *mut cdrom_device_info, slot: i32) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    if 0x1 & CD_CHANGER != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering cdrom_load_unload()\n".as_ptr() as *mut u8);
    }
    if (unsafe { (*cdi).__slate_bits_1.__get_sanyo_slot() as i32 }) != 0 && slot < 0 {
        return 0;
    }
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        core::ptr::null_mut::<()>(),
        0i32,
        CGC_DATA_NONE,
    );
    cgc.cmd[0] = GPCMD_LOAD_UNLOAD as u8;
    cgc.cmd[4] = 2i32.wrapping_add((slot >= 0) as i32) as u8;
    cgc.cmd[8] = slot as u8;
    cgc.timeout = 60i32.wrapping_mul(HZ);
    // The Sanyo 3 CD changer uses byte 7 of the
    // GPCMD_TEST_UNIT_READY to command to switch CDs instead of
    // using the GPCMD_LOAD_UNLOAD opcode.
    if (unsafe { (*cdi).__slate_bits_1.__get_sanyo_slot() as i32 }) != 0 && -1 < slot {
        cgc.cmd[0] = GPCMD_TEST_UNIT_READY as u8;
        cgc.cmd[7] = slot as u8;
        cgc.cmd[8] = 0;
        cgc.cmd[4] = 0;
        let __t0 = (if slot != 0 { slot } else { 3i32 }) as u8;
        unsafe { (*cdi).__slate_bits_1.__set_sanyo_slot(__t0) };
    }
    unsafe { (*(*cdi).ops).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) }
}

fn cdrom_select_disc(mut cdi: *mut cdrom_device_info, mut slot: i32) -> i32 {
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_5: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut info: *mut cdrom_changer_info = core::ptr::null_mut();
    let mut curslot: i32 = 0;
    let mut ret: i32 = 0;
    if 0x1 & CD_CHANGER != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering cdrom_select_disc()\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_SELECT_DISC, cdi) == 0 {
        return EDRIVE_CANT_DO_THIS.wrapping_neg();
    }
    if (unsafe { (*(*cdi).ops).check_events }) != None {
        unsafe { (*(*cdi).ops).check_events.unwrap()(cdi, 0u32, slot) };
    }
    if slot == CDSL_NONE!() {
        signal_media_change(cdi);
        return cdrom_load_unload(cdi, -1i32);
    }
    let mut __v1: *mut cdrom_changer_info;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<cdrom_changer_info>() as u64,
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
    __v1 = __v2 as *mut cdrom_changer_info;
    info = __v1;
    if ::slate_support::opaque_is_null(info) {
        return ENOMEM.wrapping_neg();
    }
    let __v6: i32 = cdrom_read_mech_status(cdi, info);
    ret = __v6;
    if __v6 != 0 {
        unsafe { kfree(info as *const ()) };
        return ret;
    }
    curslot = unsafe { (*info).hdr.__slate_bits_0.__get_curslot() as i32 };
    unsafe { kfree(info as *const ()) };
    if (unsafe { (*cdi).use_count }) > 1
        || (unsafe { (*cdi).__slate_bits_1.__get_keeplocked() as i32 }) != 0 {
        if slot == CDSL_CURRENT {
            return curslot;
        } else {
            return EBUSY.wrapping_neg();
        }
    }
    // Specifying CDSL_CURRENT will attempt to load the currnet slot,
    // which is useful if it had been previously unloaded.
    // Whether it can or not, it returns the current slot.
    // Similarly,  if slot happens to be the current one, we still
    // try and load it.
    if slot == CDSL_CURRENT {
        slot = curslot;
    }
    // set media changed bits on both queues
    signal_media_change(cdi);
    let __v7: i32 = cdrom_load_unload(cdi, slot);
    ret = __v7;
    if __v7 != 0 {
        return ret;
    }
    slot
}

/// As cdrom implements an extra ioctl consumer for media changed
/// event, it needs to buffer ->check_events() output, such that event
/// is not lost for both the usual VFS and ioctl paths.
/// cdi->{vfs|ioctl}_events are used to buffer pending events for each
/// path.
///
/// XXX: Locking is non-existent.  cdi->ops->check_events() can be
/// called in parallel and buffering fields are accessed without any
/// exclusion.  The original media_changed code had the same problem.
/// It might be better to simply deprecate CDROM_MEDIA_CHANGED ioctl
/// and remove this cruft altogether.  It doesn't have much usefulness
/// at this point.
fn cdrom_update_events(cdi: *mut cdrom_device_info, clearing: u32) {
    let mut events: u32 = 0;
    events = unsafe { (*(*cdi).ops).check_events.unwrap()(cdi, clearing, CDSL_CURRENT) };
    unsafe {
        (*cdi).vfs_events |= events;
        (*cdi).ioctl_events |= events;
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_check_events")]
extern "C" fn cdrom_check_events(cdi: *mut cdrom_device_info, clearing: u32) -> u32 {
    let mut events: u32 = 0;
    cdrom_update_events(cdi, clearing);
    events = unsafe { (*cdi).vfs_events };
    unsafe {
        (*cdi).vfs_events = 0;
    }
    events
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_check_events_604: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, u32) -> u32>, *mut ()>(
        Some(cdrom_check_events),
    )
};

// We want to make media_changed accessible to the user through an
// ioctl. The main problem now is that we must double-buffer the
// low-level implementation, to assure that the VFS and the user both
// see a medium change once.
fn media_changed(mut cdi: *mut cdrom_device_info, queue: i32) -> i32 {
    let mask: u32 = (1i32 << (queue & 1)) as u32;
    let mut ret: i32 = ((unsafe { (*cdi).__slate_bits_0.__get_mc_flags() }) & mask != 0)
        as i32;
    let mut changed: bool = false;
    if CDROM_CAN!(CDC_MEDIA_CHANGED, cdi) == 0 {
        return ret;
    }
    // changed since last call?
    if unlikely!(!(queue != 0)) != 0 {
        unsafe {
            core::arch::asm!(
                "605: nop\n\t.pushsection .discard.annotate_insn, \"M\", @progbits, 8; .long 605b - ., 3; .popsection\n# {0}",
                const 605i32,
                options(nostack, att_syntax),
            );
            core::arch::asm!(
                "1:\t ud2 \n.pushsection __bug_table,\"aw\"\n\t912: .pushsection .discard.annotate_data, \"M\", @progbits, 8; .long 912b - ., 1; .popsection\n\t2:\n\t\t.long 1b - .\t# bug_entry::bug_addr\n\t.long {0} - .\t# bug_entry::format\n\t.long {1} - .\t# bug_entry::file\n\t.word {2}\t# bug_entry::line\n\t.word {3}\t# bug_entry::flags\n\t.org 2b + {4}\n.popsection\n",
                sym __slate_asm_string_media_changed_0,
                sym __slate_asm_string_media_changed_1,
                const 1521i32,
                const 0i32,
                const 16u64,
                options(nostack, att_syntax),
            );
        }
        unsafe { core::hint::unreachable_unchecked() };
    } // shouldn't be called from VFS path
    cdrom_update_events(cdi, DISK_EVENT_MEDIA_CHANGE);
    changed = (unsafe { (*cdi).ioctl_events }) & DISK_EVENT_MEDIA_CHANGE != 0;
    unsafe {
        (*cdi).ioctl_events = 0;
    }
    if changed {
        signal_media_change(cdi);
        ret |= 1;
        unsafe {
            (*cdi).media_written = 0;
        }
    }
    unsafe {
        (*cdi).__slate_bits_0
            .__set_mc_flags((*cdi).__slate_bits_0.__get_mc_flags() & !mask)
    }; // clear bit
    ret
}

// Requests to the low-level drivers will /always/ be done in the
// following format convention:
//
// CDROM_LBA: all data-related requests.
// CDROM_MSF: all audio-related requests.
//
// However, a low-level implementation is allowed to refuse this
// request, and return information in its own favorite format.
//
// It doesn't make sense /at all/ to ask for a play_audio in LBA
// format, or ask for multi-session info in MSF format. However, for
// backward compatibility these format requests will be satisfied, but
// the requests to the low-level drivers will be sanitized in the more
// meaningful format indicated above.
fn sanitize_format(addr: *mut cdrom_addr, curr: *mut u8, requested: u8) {
    if (unsafe { *curr as i32 }) == (requested as i32) {
        return;
    } // nothing to be done!
    if (requested as i32) == CDROM_LBA {
        unsafe {
            (*addr).lba = ((*addr).msf.frame as i32)
                .wrapping_add(
                    75i32
                        .wrapping_mul(
                            ((*addr).msf.second as i32)
                                .wrapping_sub(2)
                                .wrapping_add(60i32.wrapping_mul((*addr).msf.minute as i32)),
                        ),
                );
        }
    } else {
        // CDROM_MSF
        let mut lba: i32 = unsafe { (*addr).lba };
        unsafe {
            (*addr).msf.frame = (lba % 75) as u8;
        }
        lba /= 75;
        lba = lba.wrapping_add(2);
        unsafe {
            (*addr).msf.second = (lba % 60) as u8;
            (*addr).msf.minute = (lba / 60) as u8;
        }
    }
    unsafe {
        *curr = requested;
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.init_cdrom_command")]
extern "C" fn init_cdrom_command(
    cgc: *mut packet_command,
    buf: *mut (),
    len: i32,
    r#type: i32,
) {
    unsafe {
        memset(cgc as *mut (), 0i32, core::mem::size_of::<packet_command>() as u64)
    };
    if !::slate_support::opaque_is_null(buf) {
        unsafe { memset(buf, 0i32, len as u64) };
    }
    unsafe {
        (*cgc).buffer = buf as *mut u8;
        (*cgc).buflen = len as u32;
        (*cgc).data_direction = r#type as u8;
        (*cgc).timeout = CDROM_DEF_TIMEOUT!();
    }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_init_cdrom_command_606: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut packet_command, *mut (), i32, i32)>, *mut ()>(
        Some(init_cdrom_command),
    )
};

// DVD handling
fn setup_report_key(cgc: *mut packet_command, agid: u32, r#type: u32) {
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_REPORT_KEY as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(10 as isize) = (r#type | agid << 6i32)
            as u8;
    }
    match r#type {
        0 | 5 | 8 => {
            unsafe {
                (*cgc).buflen = 8;
            }
        }
        1 => {
            unsafe {
                (*cgc).buflen = 16;
            }
        }
        2 | 4 => {
            unsafe {
                (*cgc).buflen = 12;
            }
        }
        _ => {}
    }
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = (*cgc).buflen as u8;
        (*cgc).data_direction = CGC_DATA_READ as u8;
    }
}

fn setup_send_key(cgc: *mut packet_command, agid: u32, r#type: u32) {
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_SEND_KEY as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(10 as isize) = (r#type | agid << 6i32)
            as u8;
    }
    match r#type {
        1 => {
            unsafe {
                (*cgc).buflen = 16;
            }
        }
        3 => {
            unsafe {
                (*cgc).buflen = 12;
            }
        }
        6 => {
            unsafe {
                (*cgc).buflen = 8;
            }
        }
        _ => {}
    }
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = (*cgc).buflen as u8;
        (*cgc).data_direction = CGC_DATA_WRITE as u8;
    }
}

fn dvd_do_auth(cdi: *mut cdrom_device_info, ai: *mut __SlateRecord_cdrom_h_706) -> i32 {
    let mut ret: i32 = 0;
    let mut buf: __SlateAlign16<[u8; 20]> = __SlateAlign16([0u8; 20]);
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut rpc_state: __SlateRecord_cdrom_h_256 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(rpc_state) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    unsafe {
        memset(
            buf.0.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u8; 20]>() as u64,
        )
    };
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buf.0.as_mut_ptr() as *mut (),
        0i32,
        CGC_DATA_READ,
    );
    '__slate_break_2: {
        match unsafe { (*ai).r#type as i32 } {
            0 => {
                // LU data send
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_LU_SEND_AGID\n".as_ptr() as *mut u8
                    );
                }
                cgc.quiet = 1;
                setup_report_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).lsa.__slate_bits_0.__get_agid() },
                    0u32,
                );
                let __v1: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v1;
                if __v1 != 0 {
                    return ret;
                }
                let __t0 = ((buf.0[7] as i32) >> 6i32) as u32;
                unsafe { (*ai).lsa.__slate_bits_0.__set_agid(__t0) };
                // Returning data, let host change state
            }
            2 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_LU_SEND_KEY1\n".as_ptr() as *mut u8
                    );
                }
                setup_report_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).lsk.__slate_bits_0.__get_agid() },
                    2u32,
                );
                let __v4: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v4;
                if __v4 != 0 {
                    return ret;
                }
                unsafe {
                    copy_key!(
                        (*ai).lsk.key.as_mut_ptr(),
                        buf.0.as_mut_ptr().wrapping_offset(4 as isize)
                    );
                }
                // Returning data, let host change state
            }
            3 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_LU_SEND_CHALLENGE\n".as_ptr()
                            as *mut u8
                    );
                }
                setup_report_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).lsc.__slate_bits_0.__get_agid() },
                    1u32,
                );
                let __v6: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v6;
                if __v6 != 0 {
                    return ret;
                }
                unsafe {
                    copy_chal!(
                        (*ai).lsc.chal.as_mut_ptr(),
                        buf.0.as_mut_ptr().wrapping_offset(4 as isize)
                    );
                }
                // Returning data, let host change state
                break '__slate_break_2;
                // Post-auth key
            }
            7 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_LU_SEND_TITLE_KEY\n".as_ptr()
                            as *mut u8
                    );
                }
                cgc.quiet = 1;
                setup_report_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).lstk.__slate_bits_0.__get_agid() },
                    4u32,
                );
                cgc.cmd[5] = unsafe { (*ai).lstk.lba as u8 };
                cgc.cmd[4] = ((unsafe { (*ai).lstk.lba }) >> 8i32) as u8;
                cgc.cmd[3] = ((unsafe { (*ai).lstk.lba }) >> 16i32) as u8;
                cgc.cmd[2] = ((unsafe { (*ai).lstk.lba }) >> 24i32) as u8;
                let __v8: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v8;
                if __v8 != 0 {
                    return ret;
                }
                let __t1 = ((buf.0[4] as i32) >> 7i32 & 1) as u32;
                unsafe { (*ai).lstk.__slate_bits_1.__set_cpm(__t1) };
                let __t2 = ((buf.0[4] as i32) >> 6i32 & 1) as u32;
                unsafe { (*ai).lstk.__slate_bits_1.__set_cp_sec(__t2) };
                let __t3 = ((buf.0[4] as i32) >> 4i32 & 3) as u32;
                unsafe { (*ai).lstk.__slate_bits_1.__set_cgms(__t3) };
                unsafe {
                    copy_key!(
                        (*ai).lstk.title_key.as_mut_ptr(),
                        buf.0.as_mut_ptr().wrapping_offset(5 as isize)
                    );
                }
                // Returning data, let host change state
            }
            8 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_LU_SEND_ASF\n".as_ptr() as *mut u8
                    );
                }
                setup_report_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).lsasf.__slate_bits_0.__get_agid() },
                    5u32,
                );
                let __v10: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v10;
                if __v10 != 0 {
                    return ret;
                }
                let __t4 = ((buf.0[7] as i32) & 1) as u32;
                unsafe { (*ai).lsasf.__slate_bits_0.__set_asf(__t4) };
                break '__slate_break_2;
                // LU data receive (LU changes state)
            }
            1 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_HOST_SEND_CHALLENGE\n".as_ptr()
                            as *mut u8
                    );
                }
                setup_send_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).hsc.__slate_bits_0.__get_agid() },
                    1u32,
                );
                buf.0[1] = 0xe;
                unsafe {
                    copy_chal!(
                        buf.0.as_mut_ptr().wrapping_offset(4 as isize),
                        (*ai).hsc.chal.as_mut_ptr()
                    );
                }
                let __v12: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v12;
                if __v12 != 0 {
                    return ret;
                }
                unsafe {
                    (*ai).r#type = DVD_LU_SEND_KEY1 as u8;
                }
            }
            4 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_HOST_SEND_KEY2\n".as_ptr() as *mut u8
                    );
                }
                setup_send_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).hsk.__slate_bits_0.__get_agid() },
                    3u32,
                );
                buf.0[1] = 0xa;
                unsafe {
                    copy_key!(
                        buf.0.as_mut_ptr().wrapping_offset(4 as isize),
                        (*ai).hsk.key.as_mut_ptr()
                    );
                }
                let __v14: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v14;
                if __v14 != 0 {
                    unsafe {
                        (*ai).r#type = DVD_AUTH_FAILURE as u8;
                    }
                    return ret;
                }
                unsafe {
                    (*ai).r#type = DVD_AUTH_ESTABLISHED as u8;
                }
                break '__slate_break_2;
                // Misc
            }
            9 => {
                cgc.quiet = 1;
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_INVALIDATE_AGID\n".as_ptr() as *mut u8
                    );
                }
                setup_report_key(
                    core::ptr::addr_of_mut!(cgc),
                    unsafe { (*ai).lsa.__slate_bits_0.__get_agid() },
                    0x3fu32,
                );
                let __v16: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v16;
                if __v16 != 0 {
                    return ret;
                }
                break '__slate_break_2;
                // Get region settings
            }
            10 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_LU_SEND_RPC_STATE\n".as_ptr()
                            as *mut u8
                    );
                }
                setup_report_key(core::ptr::addr_of_mut!(cgc), 0u32, 8u32);
                unsafe {
                    memset(
                        core::ptr::addr_of_mut!(rpc_state) as *mut (),
                        0i32,
                        core::mem::size_of::<__SlateRecord_cdrom_h_256>() as u64,
                    )
                };
                cgc.buffer = core::ptr::addr_of_mut!(rpc_state) as *mut u8;
                let __v18: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v18;
                if __v18 != 0 {
                    return ret;
                }
                unsafe {
                    (*ai).lrpcs.__slate_bits_0
                        .__set_type(rpc_state.__slate_bits_0.__get_type_code())
                };
                unsafe {
                    (*ai).lrpcs.__slate_bits_0
                        .__set_vra(rpc_state.__slate_bits_0.__get_vra())
                };
                unsafe {
                    (*ai).lrpcs.__slate_bits_0
                        .__set_ucca(rpc_state.__slate_bits_0.__get_ucca())
                };
                unsafe {
                    (*ai).lrpcs.region_mask = rpc_state.region_mask;
                    (*ai).lrpcs.rpc_scheme = rpc_state.rpc_scheme;
                }
                break '__slate_break_2;
                // Set region settings
            }
            11 => {
                if 0x1 & CD_DVD != 0 || (unsafe { debug as i32 }) == 1 {
                    no_printk__2!(
                        c"\x017cdrom: entering DVD_HOST_SEND_RPC_STATE\n".as_ptr()
                            as *mut u8
                    );
                }
                setup_send_key(core::ptr::addr_of_mut!(cgc), 0u32, 6u32);
                buf.0[1] = 6;
                buf.0[4] = unsafe { (*ai).hrpcs.pdrc };
                let __v20: i32 = unsafe {
                    (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
                };
                ret = __v20;
                if __v20 != 0 {
                    return ret;
                }
            }
            _ => {
                if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
                    unsafe {
                        no_printk!(
                            c"\x017cdrom: Invalid DVD key ioctl (%d)\n".as_ptr()
                                as *mut u8,
                            (*ai).r#type as i32
                        );
                    }
                }
                return ENOTTY.wrapping_neg();
            }
        }
    }
    0
}

fn dvd_read_physical(
    cdi: *mut cdrom_device_info,
    s: *mut __SlateRecord_cdrom_h_603,
    cgc: *mut packet_command,
) -> i32 {
    let mut buf: __SlateAlign16<[u8; 21]> = __SlateAlign16([0u8; 21]);
    let mut base: *mut u8 = core::ptr::null_mut();
    let mut layer: *mut dvd_layer = core::ptr::null_mut();
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut ret: i32 = 0;
    let layer_num: i32 = unsafe { (*s).physical.layer_num as i32 };
    if layer_num >= DVD_LAYERS {
        return EINVAL.wrapping_neg();
    }
    init_cdrom_command(
        cgc,
        buf.0.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 21]>() as i32,
        CGC_DATA_READ,
    );
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_DVD_STRUCTURE
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(6 as isize) = layer_num as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (*s).r#type;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = ((*cgc).buflen & 0xff)
            as u8;
    }
    // refrain from reporting errors on non-existing layers (mainly)
    unsafe {
        (*cgc).quiet = 1;
    }
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) };
    if ret != 0 {
        return ret;
    }
    base = buf.0.as_mut_ptr().wrapping_offset(4 as isize);
    layer = unsafe {
        (*s).physical.layer.as_mut_ptr().wrapping_offset(layer_num as isize)
    };
    // place the data... really ugly, but at least we won't have to
    // worry about endianess in userspace.
    unsafe { memset(layer as *mut (), 0i32, core::mem::size_of::<dvd_layer>() as u64) };
    let __t0 = ((unsafe { *base.wrapping_offset(0 as isize) as i32 }) & 0xf) as u8;
    unsafe { (*layer).__slate_bits_0.__set_book_version(__t0) };
    let __t1 = ((unsafe { *base.wrapping_offset(0 as isize) as i32 }) >> 4i32) as u8;
    unsafe { (*layer).__slate_bits_0.__set_book_type(__t1) };
    let __t2 = ((unsafe { *base.wrapping_offset(1 as isize) as i32 }) & 0xf) as u8;
    unsafe { (*layer).__slate_bits_0.__set_min_rate(__t2) };
    let __t3 = ((unsafe { *base.wrapping_offset(1 as isize) as i32 }) >> 4i32) as u8;
    unsafe { (*layer).__slate_bits_0.__set_disc_size(__t3) };
    let __t4 = ((unsafe { *base.wrapping_offset(2 as isize) as i32 }) & 0xf) as u8;
    unsafe { (*layer).__slate_bits_0.__set_layer_type(__t4) };
    let __t5 = ((unsafe { *base.wrapping_offset(2 as isize) as i32 }) >> 4i32 & 1) as u8;
    unsafe { (*layer).__slate_bits_0.__set_track_path(__t5) };
    let __t6 = ((unsafe { *base.wrapping_offset(2 as isize) as i32 }) >> 5i32 & 3) as u8;
    unsafe { (*layer).__slate_bits_0.__set_nlayers(__t6) };
    let __t7 = ((unsafe { *base.wrapping_offset(3 as isize) as i32 }) & 0xf) as u8;
    unsafe { (*layer).__slate_bits_1.__set_track_density(__t7) };
    let __t8 = ((unsafe { *base.wrapping_offset(3 as isize) as i32 }) >> 4i32) as u8;
    unsafe { (*layer).__slate_bits_1.__set_linear_density(__t8) };
    unsafe {
        (*layer).start_sector = ((*base.wrapping_offset(5 as isize) as i32) << 16i32
            | (*base.wrapping_offset(6 as isize) as i32) << 8i32
            | (*base.wrapping_offset(7 as isize) as i32)) as u32;
        (*layer).end_sector = ((*base.wrapping_offset(9 as isize) as i32) << 16i32
            | (*base.wrapping_offset(10 as isize) as i32) << 8i32
            | (*base.wrapping_offset(11 as isize) as i32)) as u32;
        (*layer).end_sector_l0 = ((*base.wrapping_offset(13 as isize) as i32) << 16i32
            | (*base.wrapping_offset(14 as isize) as i32) << 8i32
            | (*base.wrapping_offset(15 as isize) as i32)) as u32;
    }
    let __t9 = ((unsafe { *base.wrapping_offset(16 as isize) as i32 }) >> 7i32) as u8;
    unsafe { (*layer).__slate_bits_1.__set_bca(__t9) };
    0
}

fn dvd_read_copyright(
    cdi: *mut cdrom_device_info,
    s: *mut __SlateRecord_cdrom_h_603,
    cgc: *mut packet_command,
) -> i32 {
    let mut ret: i32 = 0;
    let mut buf: [u8; 8] = [0u8; 8];
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    init_cdrom_command(
        cgc,
        buf.as_mut_ptr() as *mut (),
        core::mem::size_of::<[u8; 8]>() as i32,
        CGC_DATA_READ,
    );
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_DVD_STRUCTURE
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(6 as isize) = (*s).copyright.layer_num;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (*s).r#type;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = ((*cgc).buflen >> 8i32)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = ((*cgc).buflen & 0xff)
            as u8;
    }
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) };
    if ret != 0 {
        return ret;
    }
    unsafe {
        (*s).copyright.cpst = buf[4];
        (*s).copyright.rmi = buf[5];
    }
    0
}

fn dvd_read_disckey(
    cdi: *mut cdrom_device_info,
    s: *mut __SlateRecord_cdrom_h_603,
    cgc: *mut packet_command,
) -> i32 {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut ret: i32 = 0;
    let mut size: i32 = 0;
    let mut buf: *mut u8 = core::ptr::null_mut();
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    size = (core::mem::size_of::<[u8; 2048]>() as u64).wrapping_add(4) as i32;
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_noprof(
            size as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_2 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_2)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kmalloc_noprof(
            size as u64,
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
    }
    __v1 = _res;
    __v0 = __v1;
    buf = __v0 as *mut u8;
    if ::slate_support::opaque_is_null(buf) {
        return ENOMEM.wrapping_neg();
    }
    init_cdrom_command(cgc, buf as *mut (), size, CGC_DATA_READ);
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_DVD_STRUCTURE
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (*s).r#type;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = (size >> 8i32) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = (size & 0xff) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(10 as isize) = (((*s).disckey.__slate_bits_0
            .__get_agid() as i32) << 6i32) as u8;
    }
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) };
    if ret == 0 {
        unsafe {
            memcpy(
                (*s).disckey.value.as_mut_ptr() as *mut (),
                buf.wrapping_offset(4 as isize) as *const (),
                core::mem::size_of::<[u8; 2048]>() as u64,
            )
        };
    }
    unsafe { kfree(buf as *const ()) };
    ret
}

fn dvd_read_bca(
    cdi: *mut cdrom_device_info,
    s: *mut __SlateRecord_cdrom_h_603,
    cgc: *mut packet_command,
) -> i32 {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut ret: i32 = 0;
    let size: i32 = 4i32.wrapping_add(188i32);
    let mut buf: *mut u8 = core::ptr::null_mut();
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_noprof(
            size as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_2 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_2)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kmalloc_noprof(
            size as u64,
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
    }
    __v1 = _res;
    __v0 = __v1;
    buf = __v0 as *mut u8;
    if ::slate_support::opaque_is_null(buf) {
        return ENOMEM.wrapping_neg();
    }
    init_cdrom_command(cgc, buf as *mut (), size, CGC_DATA_READ);
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_DVD_STRUCTURE
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (*s).r#type;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = ((*cgc).buflen & 0xff)
            as u8;
    }
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) };
    if ret == 0 {
        unsafe {
            (*s).bca.len = (*buf.wrapping_offset(0 as isize) as i32) << 8i32
                | (*buf.wrapping_offset(1 as isize) as i32);
        }
        if (unsafe { (*s).bca.len }) < 12 || (unsafe { (*s).bca.len }) > 188 {
            if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
                unsafe {
                    no_printk!(
                        c"\x017cdrom: Received invalid BCA length (%d)\n".as_ptr()
                            as *mut u8,
                        (*s).bca.len
                    );
                }
            }
            ret = EIO.wrapping_neg();
        } else {
            unsafe {
                memcpy(
                    (*s).bca.value.as_mut_ptr() as *mut (),
                    buf.wrapping_offset(4 as isize) as *const (),
                    (*s).bca.len as u64,
                )
            };
            ret = 0;
        }
    }
    unsafe { kfree(buf as *const ()) };
    ret
}

fn dvd_read_manufact(
    cdi: *mut cdrom_device_info,
    s: *mut __SlateRecord_cdrom_h_603,
    cgc: *mut packet_command,
) -> i32 {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut ret: i32 = 0;
    let mut size: i32 = 0;
    let mut buf: *mut u8 = core::ptr::null_mut();
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    size = (core::mem::size_of::<[u8; 2048]>() as u64).wrapping_add(4) as i32;
    let mut __v0: *mut ();
    let mut __v1: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kmalloc_noprof(
            size as u64,
            ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
            unsafe {
                *{
                    __slate_compound_2 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_2)
                }
            },
        );
        alloc_tag_restore!();
    } else {
        _res = _kmalloc_noprof(
            size as u64,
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
    }
    __v1 = _res;
    __v0 = __v1;
    buf = __v0 as *mut u8;
    if ::slate_support::opaque_is_null(buf) {
        return ENOMEM.wrapping_neg();
    }
    init_cdrom_command(cgc, buf as *mut (), size, CGC_DATA_READ);
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_DVD_STRUCTURE
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (*s).r#type;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = (size >> 8i32) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = (size & 0xff) as u8;
    }
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) };
    if ret == 0 {
        unsafe {
            (*s).manufact.len = (*buf.wrapping_offset(0 as isize) as i32) << 8i32
                | (*buf.wrapping_offset(1 as isize) as i32);
        }
        if (unsafe { (*s).manufact.len }) < 0 {
            if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
                unsafe {
                    no_printk!(
                        c"\x017cdrom: Received invalid manufacture info length (%d)\n"
                            .as_ptr() as *mut u8,
                        (*s).manufact.len
                    );
                }
            }
            ret = EIO.wrapping_neg();
        } else {
            if (unsafe { (*s).manufact.len }) > 2048 {
                if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
                    unsafe {
                        no_printk!(
                            c"\x017cdrom: Received invalid manufacture info length (%d): truncating to 2048\n"
                                .as_ptr() as *mut u8,
                            (*s).manufact.len
                        );
                    }
                }
                unsafe {
                    (*s).manufact.len = 2048;
                }
            }
            unsafe {
                memcpy(
                    (*s).manufact.value.as_mut_ptr() as *mut (),
                    buf.wrapping_offset(4 as isize) as *const (),
                    (*s).manufact.len as u64,
                )
            };
        }
    }
    unsafe { kfree(buf as *const ()) };
    ret
}

fn dvd_read_struct(
    cdi: *mut cdrom_device_info,
    s: *mut __SlateRecord_cdrom_h_603,
    cgc: *mut packet_command,
) -> i32 {
    match unsafe { (*s).r#type as i32 } {
        0x00 => {
            return dvd_read_physical(cdi, s, cgc);
        }
        0x01 => {
            return dvd_read_copyright(cdi, s, cgc);
        }
        0x02 => {
            return dvd_read_disckey(cdi, s, cgc);
        }
        0x03 => {
            return dvd_read_bca(cdi, s, cgc);
        }
        0x04 => {
            return dvd_read_manufact(cdi, s, cgc);
        }
        _ => {
            if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
                unsafe {
                    no_printk!(
                        c"\x017cdrom: : Invalid DVD structure read requested (%d)\n"
                            .as_ptr() as *mut u8,
                        (*s).r#type as i32
                    );
                }
            }
            return EINVAL.wrapping_neg();
        }
    }
    unsafe { core::mem::zeroed() }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_mode_sense")]
extern "C" fn cdrom_mode_sense(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
    page_code: i32,
    page_control: i32,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    unsafe {
        memset(
            (*cgc).cmd.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u8; 12]>() as u64,
        )
    };
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_MODE_SENSE_10 as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(2 as isize) = (page_code
            | page_control << 6i32) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = ((*cgc).buflen >> 8i32)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = ((*cgc).buflen & 0xff)
            as u8;
        (*cgc).data_direction = CGC_DATA_READ as u8;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_mode_sense_607: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut packet_command, i32, i32) -> i32>, *mut ()>(
        Some(cdrom_mode_sense),
    )
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_mode_select")]
extern "C" fn cdrom_mode_select(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    unsafe {
        memset(
            (*cgc).cmd.as_mut_ptr() as *mut (),
            0i32,
            core::mem::size_of::<[u8; 12]>() as u64,
        )
    };
    unsafe { memset((*cgc).buffer as *mut (), 0i32, 2u64) };
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_MODE_SELECT_10
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(1 as isize) = 0x10;
    } // PF
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = ((*cgc).buflen >> 8i32)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = ((*cgc).buflen & 0xff)
            as u8;
        (*cgc).data_direction = CGC_DATA_WRITE as u8;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_mode_select_608: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut packet_command) -> i32>, *mut ()>(
        Some(cdrom_mode_select),
    )
};

fn cdrom_read_subchannel(
    cdi: *mut cdrom_device_info,
    subchnl: *mut cdrom_subchnl,
    mcn: i32,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 32]> = __SlateAlign16([0u8; 32]);
    let mut ret: i32 = 0;
    init_cdrom_command(
        core::ptr::addr_of_mut!(cgc),
        buffer.0.as_mut_ptr() as *mut (),
        16i32,
        CGC_DATA_READ,
    );
    cgc.cmd[0] = GPCMD_READ_SUBCHANNEL as u8;
    cgc.cmd[1] = unsafe { (*subchnl).cdsc_format }; // MSF or LBA addressing
    cgc.cmd[2] = 0x40; // request subQ data
    cgc.cmd[3] = (if mcn != 0 { 2i32 } else { 1i32 }) as u8;
    cgc.cmd[8] = 16;
    let __v0: i32 = unsafe {
        (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc))
    };
    ret = __v0;
    if __v0 != 0 {
        return ret;
    }
    unsafe {
        (*subchnl).cdsc_audiostatus = *cgc.buffer.wrapping_offset(1 as isize);
    }
    let __t0 = ((unsafe { *cgc.buffer.wrapping_offset(5 as isize) as i32 }) & 0xf) as u8;
    unsafe { (*subchnl).__slate_bits_0.__set_cdsc_ctrl(__t0) };
    unsafe {
        (*subchnl).cdsc_trk = *cgc.buffer.wrapping_offset(6 as isize);
        (*subchnl).cdsc_ind = *cgc.buffer.wrapping_offset(7 as isize);
    }
    if (unsafe { (*subchnl).cdsc_format as i32 }) == CDROM_LBA {
        unsafe {
            (*subchnl).cdsc_absaddr.lba = (*cgc.buffer.wrapping_offset(8 as isize)
                as i32) << 24i32
                | (*cgc.buffer.wrapping_offset(9 as isize) as i32) << 16i32
                | (*cgc.buffer.wrapping_offset(10 as isize) as i32) << 8i32
                | (*cgc.buffer.wrapping_offset(11 as isize) as i32);
            (*subchnl).cdsc_reladdr.lba = (*cgc.buffer.wrapping_offset(12 as isize)
                as i32) << 24i32
                | (*cgc.buffer.wrapping_offset(13 as isize) as i32) << 16i32
                | (*cgc.buffer.wrapping_offset(14 as isize) as i32) << 8i32
                | (*cgc.buffer.wrapping_offset(15 as isize) as i32);
        }
    } else {
        unsafe {
            (*subchnl).cdsc_reladdr.msf.minute = *cgc.buffer
                .wrapping_offset(13 as isize);
            (*subchnl).cdsc_reladdr.msf.second = *cgc.buffer
                .wrapping_offset(14 as isize);
            (*subchnl).cdsc_reladdr.msf.frame = *cgc.buffer.wrapping_offset(15 as isize);
            (*subchnl).cdsc_absaddr.msf.minute = *cgc.buffer.wrapping_offset(9 as isize);
            (*subchnl).cdsc_absaddr.msf.second = *cgc.buffer
                .wrapping_offset(10 as isize);
            (*subchnl).cdsc_absaddr.msf.frame = *cgc.buffer.wrapping_offset(11 as isize);
        }
    }
    0
}

/// Specific READ_10 interface
fn cdrom_read_cd(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
    lba: i32,
    blocksize: i32,
    nblocks: i32,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    unsafe {
        memset(
            core::ptr::addr_of_mut!((*cgc).cmd) as *mut (),
            0i32,
            core::mem::size_of::<[u8; 12]>() as u64,
        )
    };
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_10 as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(2 as isize) = (lba >> 24i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(3 as isize) = (lba >> 16i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(4 as isize) = (lba >> 8i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(5 as isize) = (lba & 0xff) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(6 as isize) = (nblocks >> 16i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (nblocks >> 8i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = (nblocks & 0xff) as u8;
        (*cgc).buflen = blocksize.wrapping_mul(nblocks) as u32;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

/// very generic interface for reading the various types of blocks
fn cdrom_read_block(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
    lba: i32,
    nblocks: i32,
    format: i32,
    blksize: i32,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    unsafe {
        memset(
            core::ptr::addr_of_mut!((*cgc).cmd) as *mut (),
            0i32,
            core::mem::size_of::<[u8; 12]>() as u64,
        )
    };
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_READ_CD as u8;
    }
    // expected sector size - cdda,mode1,etc.
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(1 as isize) = (format << 2i32) as u8;
    }
    // starting address
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(2 as isize) = (lba >> 24i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(3 as isize) = (lba >> 16i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(4 as isize) = (lba >> 8i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(5 as isize) = (lba & 0xff) as u8;
    }
    // number of blocks
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(6 as isize) = (nblocks >> 16i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = (nblocks >> 8i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = (nblocks & 0xff) as u8;
        (*cgc).buflen = blksize.wrapping_mul(nblocks) as u32;
    }
    // set the header info returned
    match blksize {
        2336 => {
            unsafe {
                *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = 0x58;
            }
        }
        2340 => {
            unsafe {
                *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = 0x78;
            }
        }
        2352 => {
            unsafe {
                *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = 248;
            }
        }
        _ => {
            unsafe {
                *(*cgc).cmd.as_mut_ptr().wrapping_offset(9 as isize) = 0x10;
            }
        }
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

fn cdrom_read_cdda_old(
    cdi: *mut cdrom_device_info,
    mut ubuf: *mut u8,
    mut lba: i32,
    mut nframes: i32,
) -> i32 {
    let mut __slate_compound_2: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut ret: i32 = 0;
    let mut nr: i32 = 0;
    unsafe {
        (*cdi).last_sense = 0;
    }
    unsafe {
        memset(
            core::ptr::addr_of_mut!(cgc) as *mut (),
            0i32,
            core::mem::size_of::<packet_command>() as u64,
        )
    };
    // start with will ra.nframes size, back down if alloc fails
    nr = nframes;
    loop {
        let mut __v0: *mut ();
        let mut __v1: *mut ();
        let mut _res: *mut () = core::ptr::null_mut();
        if mem_alloc_profiling_enabled() {
            let mut _old: *mut alloc_tag = core::ptr::null_mut();
            _old = core::ptr::null_mut::<alloc_tag>();
            _res = _kmalloc_array_noprof(
                nr as u64,
                2352u64,
                ((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_IO_BIT as i32)) as u32)
                    | ((1u64 << (___GFP_FS_BIT as i32)) as u32),
                unsafe {
                    *{
                        __slate_compound_2 = __SlateRecord_slab_h_532 {};
                        core::ptr::addr_of_mut!(__slate_compound_2)
                    }
                },
            );
            alloc_tag_restore!();
        } else {
            _res = _kmalloc_array_noprof(
                nr as u64,
                2352u64,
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
        }
        __v1 = _res;
        __v0 = __v1;
        cgc.buffer = __v0 as *mut u8;
        if !::slate_support::opaque_is_null(cgc.buffer) {
            break;
        }
        nr >>= 1i32;
        if nr == 0 {
            break;
        }
    }
    if nr == 0 {
        return ENOMEM.wrapping_neg();
    }
    cgc.data_direction = CGC_DATA_READ as u8;
    while nframes > 0 {
        if nr > nframes {
            nr = nframes;
        }
        ret = cdrom_read_block(
            cdi,
            core::ptr::addr_of_mut!(cgc),
            lba,
            nr,
            1i32,
            CD_FRAMESIZE_RAW,
        );
        if ret != 0 {
            break;
        }
        if copy_to_user(
            ubuf as *mut (),
            cgc.buffer as *const (),
            CD_FRAMESIZE_RAW.wrapping_mul(nr) as u64,
        ) != 0 {
            ret = EFAULT.wrapping_neg();
            break;
        }
        ubuf = ubuf.wrapping_offset(CD_FRAMESIZE_RAW.wrapping_mul(nr) as isize);
        nframes = nframes.wrapping_sub(nr);
        lba = lba.wrapping_add(nr);
    }
    unsafe { kfree(cgc.buffer as *const ()) };
    ret
}

fn cdrom_read_cdda_bpc(
    cdi: *mut cdrom_device_info,
    mut ubuf: *mut u8,
    mut lba: i32,
    mut nframes: i32,
) -> i32 {
    let max_frames: i32 = ((queue_max_sectors(
        unsafe { (*(*cdi).disk).queue as *const request_queue },
    ) << 9i32) / (CD_FRAMESIZE_RAW as u32)) as i32;
    let mut nr: i32 = 0;
    let mut ret: i32 = 0;
    unsafe {
        (*cdi).last_sense = 0;
    }
    while nframes != 0 {
        if (unsafe { (*cdi).cdda_method }) == CDDA_BPC_SINGLE {
            nr = 1;
        } else {
            let mut __v0: i32;
            let __UNIQUE_ID_x__609: i32 = nframes;
            let __UNIQUE_ID_y__610: i32 = max_frames;
            if __types_ok!(__UNIQUE_ID_x__609, __UNIQUE_ID_y__610) == 0 {
                unsafe { __compiletime_assert_611() };
                unsafe { core::hint::unreachable_unchecked() };
            }
            __v0 = if __UNIQUE_ID_x__609 < __UNIQUE_ID_y__610 {
                __UNIQUE_ID_x__609
            } else {
                __UNIQUE_ID_y__610
            };
            nr = __v0;
        }
        ret = unsafe {
            (*(*cdi).ops).read_cdda_bpc
                .unwrap()(
                cdi,
                ubuf as *mut (),
                lba as u32,
                nr as u32,
                core::ptr::addr_of_mut!((*cdi).last_sense),
            )
        };
        if ret != 0 {
            break;
        }
        nframes = nframes.wrapping_sub(nr);
        lba = lba.wrapping_add(nr);
        ubuf = ubuf.wrapping_offset(nr.wrapping_mul(CD_FRAMESIZE_RAW) as isize);
    }
    ret
}

fn cdrom_read_cdda(
    cdi: *mut cdrom_device_info,
    ubuf: *mut u8,
    lba: i32,
    nframes: i32,
) -> i32 {
    let mut ret: i32 = 0;
    if (unsafe { (*cdi).cdda_method }) == CDDA_OLD {
        return cdrom_read_cdda_old(cdi, ubuf, lba, nframes);
    }
    loop {
        ret = cdrom_read_cdda_bpc(
            cdi,
            ubuf,
            lba,
            nframes,
        ); // for anything else than success and io error, we need to retry
        if ret == 0 || ret != EIO.wrapping_neg() {
            return ret;
        }
        // I've seen drives get sense 4/8/3 udma crc errors on multi
        // frame dma, so drop to single frame dma if we need to
        if (unsafe { (*cdi).cdda_method }) == CDDA_BPC_FULL && nframes > 1 {
            printk__2!(
                c"\x016cdrom: dropping to single frame dma\n".as_ptr() as *mut u8
            );
            unsafe {
                (*cdi).cdda_method = CDDA_BPC_SINGLE;
            }
            continue;
        }
        break;
    }
    // so we have an io error of some sort with multi frame dma. if the
    // condition wasn't a hardware error
    // problems, not for any error
    if (unsafe { (*cdi).last_sense as i32 }) != 0x04
        && (unsafe { (*cdi).last_sense as i32 }) != 0x0b {
        return ret;
    }
    unsafe {
        printk__3!(
            c"\x016cdrom: dropping to old style cdda (sense=%x)\n".as_ptr() as *mut u8,
            (*cdi).last_sense as i32
        );
        (*cdi).cdda_method = CDDA_OLD;
    }
    cdrom_read_cdda_old(cdi, ubuf, lba, nframes)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_multisession")]
extern "C" fn cdrom_multisession(
    cdi: *mut cdrom_device_info,
    info: *mut cdrom_multisession,
) -> i32 {
    let mut requested_format: u8 = 0;
    let mut ret: i32 = 0;
    if (unsafe { (*(*cdi).ops).capability }) & CDC_MULTI_SESSION == 0 {
        return ENOSYS.wrapping_neg();
    }
    requested_format = unsafe { (*info).addr_format };
    if (requested_format as i32) != CDROM_MSF && (requested_format as i32) != CDROM_LBA {
        return EINVAL.wrapping_neg();
    }
    unsafe {
        (*info).addr_format = CDROM_LBA as u8;
    }
    ret = unsafe { (*(*cdi).ops).get_last_session.unwrap()(cdi, info) };
    if ret == 0 {
        unsafe {
            sanitize_format(
                core::ptr::addr_of_mut!((*info).addr),
                core::ptr::addr_of_mut!((*info).addr_format),
                requested_format,
            )
        };
    }
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_multisession_612: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut cdrom_multisession) -> i32>, *mut ()>(
        Some(cdrom_multisession),
    )
};

fn cdrom_ioctl_multisession(cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut info: cdrom_multisession = cdrom_multisession::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(info) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMMULTISESSION\n".as_ptr() as *mut u8);
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(info) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_multisession>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = cdrom_multisession(cdi, core::ptr::addr_of_mut!(info));
    if ret != 0 {
        return ret;
    }
    if copy_to_user(
        argp,
        core::ptr::addr_of_mut!(info) as *const (),
        core::mem::size_of::<cdrom_multisession>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: CDROMMULTISESSION successful\n".as_ptr() as *mut u8);
    }
    ret
}

fn cdrom_ioctl_eject(mut cdi: *mut cdrom_device_info) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMEJECT\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_OPEN_TRAY, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if (unsafe { (*cdi).use_count }) != 1
        || (unsafe { (*cdi).__slate_bits_1.__get_keeplocked() as i32 }) != 0 {
        return EBUSY.wrapping_neg();
    }
    if CDROM_CAN!(CDC_LOCK, cdi) != 0 {
        let ret: i32 = unsafe { (*(*cdi).ops).lock_door.unwrap()(cdi, 0i32) };
        if ret != 0 {
            return ret;
        }
    }
    unsafe { (*(*cdi).ops).tray_move.unwrap()(cdi, 1i32) }
}

fn cdrom_ioctl_closetray(mut cdi: *mut cdrom_device_info) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMCLOSETRAY\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_CLOSE_TRAY, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    unsafe { (*(*cdi).ops).tray_move.unwrap()(cdi, 0i32) }
}

fn cdrom_ioctl_eject_sw(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMEJECT_SW\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_OPEN_TRAY, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if (unsafe { (*cdi).__slate_bits_1.__get_keeplocked() as i32 }) != 0 {
        return EBUSY.wrapping_neg();
    }
    let __t0 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
        & !(CDO_AUTO_CLOSE | CDO_AUTO_EJECT)) as u32;
    unsafe { (*cdi).__slate_bits_0.__set_options(__t0) };
    if arg != 0 {
        let __t1 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
            | (CDO_AUTO_CLOSE | CDO_AUTO_EJECT)) as u32;
        unsafe { (*cdi).__slate_bits_0.__set_options(__t1) };
    }
    0
}

fn cdrom_ioctl_media_changed(mut cdi: *mut cdrom_device_info, mut arg: u64) -> i32 {
    let mut __slate_compound_6: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_7: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut info: *mut cdrom_changer_info = core::ptr::null_mut();
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_MEDIA_CHANGED\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_MEDIA_CHANGED, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    // cannot select disc or select current disc
    if CDROM_CAN!(CDC_SELECT_DISC, cdi) == 0 || arg == (CDSL_CURRENT as u64) {
        return media_changed(cdi, 1i32);
    }
    if arg >= unsafe { (*cdi).capacity as u64 } {
        return EINVAL.wrapping_neg();
    }
    // Prevent arg from speculatively bypassing the length check
    let mut __v1: u64;
    let _i: u64 = arg;
    let _s: i32 = unsafe { (*cdi).capacity };
    let mut __v2: u64;
    let __idx: u64 = _i;
    let __sz: u64 = _s as u64;
    let mut __mask: u64 = 0;
    unsafe {
        core::arch::asm!(
            "cmp {1:r},{2:r}; sbb {0:r},{0:r}",
            lateout(reg) __mask,
            in(reg) __sz,
            in(reg) __idx,
            options(nostack, att_syntax),
        );
    }
    __v2 = __mask;
    let _mask: u64 = __v2;
    if ((const { core::mem::size_of::<u64>() }) as u64)
        > ((const { core::mem::size_of::<i64>() }) as u64) {
        unsafe { __compiletime_assert_613() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    if ((const { core::mem::size_of::<i32>() }) as u64)
        > ((const { core::mem::size_of::<i64>() }) as u64) {
        unsafe { __compiletime_assert_614() };
        unsafe { core::hint::unreachable_unchecked() };
    }
    __v1 = (_i & _mask) as u64;
    arg = __v1;
    let mut __v3: *mut cdrom_changer_info;
    let __obj_size: u64 = size_mul(
        core::mem::size_of::<cdrom_changer_info>() as u64,
        1u64,
    );
    let mut __v4: *mut ();
    let mut __v5: *mut ();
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
                    __slate_compound_6 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_6)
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
                    __slate_compound_7 = __SlateRecord_slab_h_532 {};
                    core::ptr::addr_of_mut!(__slate_compound_7)
                }
            },
        );
    }
    __v5 = _res;
    __v4 = __v5;
    __v3 = __v4 as *mut cdrom_changer_info;
    info = __v3;
    if ::slate_support::opaque_is_null(info) {
        return ENOMEM.wrapping_neg();
    }
    ret = cdrom_read_mech_status(cdi, info);
    if ret == 0 {
        ret = unsafe {
            (*(*info).slots.as_mut_ptr().wrapping_offset(arg as isize)).__slate_bits_0
                .__get_change() as i32
        };
    }
    unsafe { kfree(info as *const ()) };
    ret
}

/// Media change detection with timing information.
///
/// arg is a pointer to a cdrom_timed_media_change_info struct.
/// arg->last_media_change may be set by calling code to signal
/// the timestamp (in ms) of the last known media change (by the caller).
/// Upon successful return, ioctl call will set arg->last_media_change
/// to the latest media change timestamp known by the kernel/driver
/// and set arg->has_changed to 1 if that timestamp is more recent
/// than the timestamp set by the caller.
fn cdrom_ioctl_timed_media_change(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    let mut ret: i32 = 0;
    let mut info: *mut cdrom_timed_media_change_info = core::ptr::null_mut();
    let mut tmp_info: cdrom_timed_media_change_info = cdrom_timed_media_change_info::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tmp_info) as *mut _)
            as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    if CDROM_CAN!(CDC_MEDIA_CHANGED, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    info = arg as *mut cdrom_timed_media_change_info;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering CDROM_TIMED_MEDIA_CHANGE\n".as_ptr() as *mut u8
        );
    }
    ret = cdrom_ioctl_media_changed(cdi, CDSL_CURRENT as u64);
    if ret < 0 {
        return ret;
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(tmp_info) as *mut (),
        info as *const (),
        core::mem::size_of::<cdrom_timed_media_change_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    tmp_info.media_flags = 0;
    if (unsafe { (*cdi).last_media_change_ms }) > tmp_info.last_media_change {
        tmp_info.media_flags |= MEDIA_CHANGED_FLAG as u64;
    }
    tmp_info.last_media_change = unsafe { (*cdi).last_media_change_ms };
    if copy_to_user(
        info as *mut (),
        core::ptr::addr_of_mut!(tmp_info) as *const (),
        core::mem::size_of::<cdrom_timed_media_change_info>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn cdrom_ioctl_set_options(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_SET_OPTIONS\n".as_ptr() as *mut u8);
    }
    // Options need to be in sync with capability.
    // Too late for that, so we have to check each one separately.
    match arg {
        0x4 | 0x10 => {}
        0x8 => {
            if CDROM_CAN!(CDC_LOCK, cdi) == 0 {
                return ENOSYS.wrapping_neg();
            }
        }
        0 => {
            return unsafe { (*cdi).__slate_bits_0.__get_options() as i32 };
            // default is basically CDO_[AUTO_CLOSE|AUTO_EJECT]
        }
        _ => {
            if CDROM_CAN__2!(arg, cdi) == 0 {
                return ENOSYS.wrapping_neg();
            }
        }
    }
    unsafe {
        (*cdi).__slate_bits_0
            .__set_options(
                (((*cdi).__slate_bits_0.__get_options() as i32) | (arg as i32)) as u32,
            )
    };
    unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }
}

fn cdrom_ioctl_clear_options(cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_CLEAR_OPTIONS\n".as_ptr() as *mut u8);
    }
    unsafe {
        (*cdi).__slate_bits_0
            .__set_options(
                (((*cdi).__slate_bits_0.__get_options() as i32) & !(arg as i32)) as u32,
            )
    };
    unsafe { (*cdi).__slate_bits_0.__get_options() as i32 }
}

fn cdrom_ioctl_select_speed(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_SELECT_SPEED\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_SELECT_SPEED, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    unsafe { (*(*cdi).ops).select_speed.unwrap()(cdi, arg) }
}

fn cdrom_ioctl_select_disc(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_SELECT_DISC\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_SELECT_DISC, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if arg != (CDSL_CURRENT as u64) && arg != (CDSL_NONE!() as u64) {
        if arg >= unsafe { (*cdi).capacity as u64 } {
            return EINVAL.wrapping_neg();
        }
    }
    if 0x1 & CD_CHANGER != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: Using generic cdrom_select_disc()\n".as_ptr() as *mut u8
        );
    }
    cdrom_select_disc(cdi, arg as i32)
}

fn cdrom_ioctl_reset(mut cdi: *mut cdrom_device_info, bdev: *mut block_device) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_RESET\n".as_ptr() as *mut u8);
    }
    if !unsafe { capable(CAP_SYS_ADMIN) } {
        return EACCES.wrapping_neg();
    }
    if CDROM_CAN!(CDC_RESET, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    unsafe { invalidate_bdev(bdev) };
    unsafe { (*(*cdi).ops).reset.unwrap()(cdi) }
}

fn cdrom_ioctl_lock_door(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk!(
            c"\x017cdrom: %socking door\n".as_ptr() as *mut u8,
            if arg != 0 { c"L".as_ptr() as *mut u8 } else { c"Unl".as_ptr() as *mut u8 }
        );
    }
    if CDROM_CAN!(CDC_LOCK, cdi) == 0 {
        return EDRIVE_CANT_DO_THIS.wrapping_neg();
    }
    unsafe { (*cdi).__slate_bits_1.__set_keeplocked(((arg != 0) as i32) as u8) };
    // Don't unlock the door on multiple opens by default, but allow
    // root to do so.
    if (unsafe { (*cdi).use_count }) != 1 && arg == 0
        && !unsafe { capable(CAP_SYS_ADMIN) } {
        return EBUSY.wrapping_neg();
    }
    unsafe { (*(*cdi).ops).lock_door.unwrap()(cdi, arg as i32) }
}

fn cdrom_ioctl_debug(cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk!(
            c"\x017cdrom: %sabling debug\n".as_ptr() as *mut u8,
            if arg != 0 { c"En".as_ptr() as *mut u8 } else { c"Dis".as_ptr() as *mut u8 }
        );
    }
    if !unsafe { capable(CAP_SYS_ADMIN) } {
        return EACCES.wrapping_neg();
    }
    unsafe {
        debug = arg != 0;
    }
    unsafe { debug as i32 }
}

fn cdrom_ioctl_get_capability(cdi: *mut cdrom_device_info) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering CDROM_GET_CAPABILITY\n".as_ptr() as *mut u8
        );
    }
    (unsafe { (*(*cdi).ops).capability }) & !unsafe { (*cdi).mask }
}

/// The following function is implemented, although very few audio
/// discs give Universal Product Code information, which should just be
/// the Medium Catalog Number on the box.  Note, that the way the code
/// is written on the CD is /not/ uniform across all discs!
fn cdrom_ioctl_get_mcn(cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut mcn: cdrom_mcn = cdrom_mcn::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(mcn) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 14usize) };
    }
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_GET_MCN\n".as_ptr() as *mut u8);
    }
    if (unsafe { (*(*cdi).ops).capability }) & CDC_MCN == 0 {
        return ENOSYS.wrapping_neg();
    }
    ret = unsafe { (*(*cdi).ops).get_mcn.unwrap()(cdi, core::ptr::addr_of_mut!(mcn)) };
    if ret != 0 {
        return ret;
    }
    if copy_to_user(
        argp,
        core::ptr::addr_of_mut!(mcn) as *const (),
        core::mem::size_of::<cdrom_mcn>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: CDROM_GET_MCN successful\n".as_ptr() as *mut u8);
    }
    0
}

fn cdrom_ioctl_drive_status(mut cdi: *mut cdrom_device_info, arg: u64) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_DRIVE_STATUS\n".as_ptr() as *mut u8);
    }
    if (unsafe { (*(*cdi).ops).capability }) & CDC_DRIVE_STATUS == 0 {
        return ENOSYS.wrapping_neg();
    }
    if CDROM_CAN!(CDC_SELECT_DISC, cdi) == 0
        || (arg == (CDSL_CURRENT as u64) || arg == (CDSL_NONE!() as u64)) {
        return unsafe { (*(*cdi).ops).drive_status.unwrap()(cdi, CDSL_CURRENT) };
    }
    if arg >= unsafe { (*cdi).capacity as u64 } {
        return EINVAL.wrapping_neg();
    }
    cdrom_slot_status(cdi, arg as i32)
}

/// Ok, this is where problems start.  The current interface for the
/// CDROM_DISC_STATUS ioctl is flawed.  It makes the false assumption that
/// CDs are all CDS_DATA_1 or all CDS_AUDIO, etc.  Unfortunately, while this
/// is often the case, it is also very common for CDs to have some tracks
/// with data, and some tracks with audio.  Just because I feel like it,
/// I declare the following to be the best way to cope.  If the CD has ANY
/// data tracks on it, it will be returned as a data CD.  If it has any XA
/// tracks, I will return it as that.  Now I could simplify this interface
/// by combining these  returns with the above, but this more clearly
/// demonstrates the problem with the current interface.  Too bad this
/// wasn't designed to use bitmasks...         -Erik
///
/// Well, now we have the option CDS_MIXED: a mixed-type CD.
/// User level programmers might feel the ioctl is not very useful.
/// 					---david
fn cdrom_ioctl_disc_status(cdi: *mut cdrom_device_info) -> i32 {
    let mut tracks: __SlateRecord_cdrom_h_115 = __SlateRecord_cdrom_h_115::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(tracks) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_DISC_STATUS\n".as_ptr() as *mut u8);
    }
    cdrom_count_tracks(cdi, &mut tracks);
    if tracks.error != 0 {
        return tracks.error as i32;
    }
    // Policy mode on
    if tracks.audio > 0 {
        if tracks.data == 0 && tracks.cdi == 0 && tracks.xa == 0 {
            return CDS_AUDIO;
        } else {
            return CDS_MIXED;
        }
    }
    if tracks.cdi > 0 {
        return CDS_XA_2_2;
    }
    if tracks.xa > 0 {
        return CDS_XA_2_1;
    }
    if tracks.data > 0 {
        return CDS_DATA_1;
    }
    // Policy mode off
    if 0x1 & CD_WARNING != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: This disc doesn't have any tracks I recognize!\n".as_ptr()
                as *mut u8
        );
    }
    CDS_NO_INFO
}

fn cdrom_ioctl_changer_nslots(cdi: *mut cdrom_device_info) -> i32 {
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering CDROM_CHANGER_NSLOTS\n".as_ptr() as *mut u8
        );
    }
    unsafe { (*cdi).capacity }
}

fn cdrom_ioctl_get_subchnl(cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut q: cdrom_subchnl = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(q) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut requested: u8 = 0;
    let mut back: u8 = 0;
    let mut ret: i32 = 0;
    // cd_dbg(CD_DO_IOCTL,"entering CDROMSUBCHNL\n");
    if copy_from_user(
        core::ptr::addr_of_mut!(q) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_subchnl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    requested = q.cdsc_format;
    if (requested as i32) != CDROM_MSF && (requested as i32) != CDROM_LBA {
        return EINVAL.wrapping_neg();
    }
    q.cdsc_format = CDROM_MSF as u8;
    ret = unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(cdi, CDROMSUBCHNL as u32, core::ptr::addr_of_mut!(q) as *mut ())
    };
    if ret != 0 {
        return ret;
    }
    back = q.cdsc_format; // local copy
    sanitize_format(
        core::ptr::addr_of_mut!(q.cdsc_absaddr),
        core::ptr::addr_of_mut!(back),
        requested,
    );
    sanitize_format(
        core::ptr::addr_of_mut!(q.cdsc_reladdr),
        core::ptr::addr_of_mut!(q.cdsc_format),
        requested,
    );
    if copy_to_user(
        argp,
        core::ptr::addr_of_mut!(q) as *const (),
        core::mem::size_of::<cdrom_subchnl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    // cd_dbg(CD_DO_IOCTL, "CDROMSUBCHNL successful\n");
    0
}

fn cdrom_ioctl_read_tochdr(cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut header: cdrom_tochdr = cdrom_tochdr::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(header) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 2usize) };
    }
    let mut ret: i32 = 0;
    // cd_dbg(CD_DO_IOCTL, "entering CDROMREADTOCHDR\n");
    if copy_from_user(
        core::ptr::addr_of_mut!(header) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_tochdr>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(
            cdi,
            CDROMREADTOCHDR as u32,
            core::ptr::addr_of_mut!(header) as *mut (),
        )
    };
    if ret != 0 {
        return ret;
    }
    if copy_to_user(
        argp,
        core::ptr::addr_of_mut!(header) as *const (),
        core::mem::size_of::<cdrom_tochdr>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    // cd_dbg(CD_DO_IOCTL, "CDROMREADTOCHDR successful\n");
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_read_tocentry")]
extern "C" fn cdrom_read_tocentry(
    cdi: *mut cdrom_device_info,
    entry: *mut cdrom_tocentry,
) -> i32 {
    let requested_format: u8 = unsafe { (*entry).cdte_format };
    let mut ret: i32 = 0;
    if (requested_format as i32) != CDROM_MSF && (requested_format as i32) != CDROM_LBA {
        return EINVAL.wrapping_neg();
    }
    // make interface to low-level uniform
    unsafe {
        (*entry).cdte_format = CDROM_MSF as u8;
    }
    ret = unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(cdi, CDROMREADTOCENTRY as u32, entry as *mut ())
    };
    if ret == 0 {
        unsafe {
            sanitize_format(
                core::ptr::addr_of_mut!((*entry).cdte_addr),
                core::ptr::addr_of_mut!((*entry).cdte_format),
                requested_format,
            )
        };
    }
    ret
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_read_tocentry_615: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut cdrom_tocentry) -> i32>, *mut ()>(
        Some(cdrom_read_tocentry),
    )
};

fn cdrom_ioctl_read_tocentry(cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut entry: cdrom_tocentry = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(entry) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    let mut ret: i32 = 0;
    if copy_from_user(
        core::ptr::addr_of_mut!(entry) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_tocentry>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = cdrom_read_tocentry(cdi, core::ptr::addr_of_mut!(entry));
    if ret == 0
        && copy_to_user(
            argp,
            core::ptr::addr_of_mut!(entry) as *const (),
            core::mem::size_of::<cdrom_tocentry>() as u64,
        ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret
}

fn cdrom_ioctl_play_msf(mut cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut msf: cdrom_msf = cdrom_msf::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(msf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 6usize) };
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMPLAYMSF\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(msf) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_msf>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(cdi, CDROMPLAYMSF as u32, core::ptr::addr_of_mut!(msf) as *mut ())
    }
}

fn cdrom_ioctl_play_trkind(mut cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut ti: cdrom_ti = cdrom_ti::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ti) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    }
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMPLAYTRKIND\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(ti) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_ti>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = check_for_audio_disc(cdi, unsafe { (*cdi).ops });
    if ret != 0 {
        return ret;
    }
    unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(
            cdi,
            CDROMPLAYTRKIND as u32,
            core::ptr::addr_of_mut!(ti) as *mut (),
        )
    }
}

fn cdrom_ioctl_volctrl(mut cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut volume: cdrom_volctrl = cdrom_volctrl::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(volume) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMVOLCTRL\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(volume) as *mut (),
        argp as *const (),
        core::mem::size_of::<cdrom_volctrl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(
            cdi,
            CDROMVOLCTRL as u32,
            core::ptr::addr_of_mut!(volume) as *mut (),
        )
    }
}

fn cdrom_ioctl_volread(mut cdi: *mut cdrom_device_info, argp: *mut ()) -> i32 {
    let mut volume: cdrom_volctrl = cdrom_volctrl::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(volume) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    }
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMVOLREAD\n".as_ptr() as *mut u8);
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    ret = unsafe {
        (*(*cdi).ops).audio_ioctl
            .unwrap()(
            cdi,
            CDROMVOLREAD as u32,
            core::ptr::addr_of_mut!(volume) as *mut (),
        )
    };
    if ret != 0 {
        return ret;
    }
    if copy_to_user(
        argp,
        core::ptr::addr_of_mut!(volume) as *const (),
        core::mem::size_of::<cdrom_volctrl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

fn cdrom_ioctl_audioctl(mut cdi: *mut cdrom_device_info, cmd: u32) -> i32 {
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: doing audio ioctl (start/stop/pause/resume)\n".as_ptr()
                as *mut u8
        );
    }
    if CDROM_CAN!(CDC_PLAY_AUDIO, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    ret = check_for_audio_disc(cdi, unsafe { (*cdi).ops });
    if ret != 0 {
        return ret;
    }
    unsafe { (*(*cdi).ops).audio_ioctl.unwrap()(cdi, cmd, core::ptr::null_mut::<()>()) }
}

/// Required when we need to use READ_10 to issue other than 2048 block
/// reads
fn cdrom_switch_blocksize(cdi: *mut cdrom_device_info, size: i32) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut mh: modesel_head = modesel_head::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(mh) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 12usize) };
    }
    unsafe {
        memset(
            core::ptr::addr_of_mut!(mh) as *mut (),
            0i32,
            core::mem::size_of::<modesel_head>() as u64,
        )
    };
    mh.block_desc_length = 0x08;
    mh.block_length_med = (size >> 8i32 & 0xff) as u8;
    mh.block_length_lo = (size & 0xff) as u8;
    unsafe {
        memset(
            core::ptr::addr_of_mut!(cgc) as *mut (),
            0i32,
            core::mem::size_of::<packet_command>() as u64,
        )
    };
    cgc.cmd[0] = 0x15;
    cgc.cmd[1] = (1i32 << 4i32) as u8;
    cgc.cmd[4] = 12;
    cgc.buflen = core::mem::size_of::<modesel_head>() as u32;
    cgc.buffer = core::ptr::addr_of_mut!(mh) as *mut u8;
    cgc.data_direction = CGC_DATA_WRITE as u8;
    mh.block_desc_length = 0x08;
    mh.block_length_med = (size >> 8i32 & 0xff) as u8;
    mh.block_length_lo = (size & 0xff) as u8;
    unsafe { (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) }
}

fn cdrom_get_track_info(
    cdi: *mut cdrom_device_info,
    track: u16,
    r#type: u8,
    ti: *mut __SlateRecord_cdrom_h_878,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let mut ret: i32 = 0;
    let mut buflen: i32 = 0;
    init_cdrom_command(core::ptr::addr_of_mut!(cgc), ti as *mut (), 8i32, CGC_DATA_READ);
    cgc.cmd[0] = GPCMD_READ_TRACK_RZONE_INFO as u8;
    cgc.cmd[1] = ((r#type as i32) & 3) as u8;
    cgc.cmd[4] = (((track as i32) & 0xff00) >> 8i32) as u8;
    cgc.cmd[5] = ((track as i32) & 0xff) as u8;
    cgc.cmd[8] = 8;
    cgc.quiet = 1;
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    if ret != 0 {
        return ret;
    }
    buflen = unsafe {
        ((__swab16!((*ti).track_information_length as u16) as i32) as u64)
            .wrapping_add(core::mem::size_of::<u16>() as u64) as i32
    };
    if (buflen as u64) > (core::mem::size_of::<__SlateRecord_cdrom_h_878>() as u64) {
        buflen = core::mem::size_of::<__SlateRecord_cdrom_h_878>() as i32;
    }
    let __v0: u32 = buflen as u32;
    cgc.buflen = __v0;
    cgc.cmd[8] = __v0 as u8;
    ret = unsafe { (*cdo).generic_packet.unwrap()(cdi, core::ptr::addr_of_mut!(cgc)) };
    if ret != 0 {
        return ret;
    }
    // return actual fill size
    buflen
}

// return the last written block on the CD-R media. this is for the udf
// file system.
#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_get_last_written_616: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut i64) -> i32>, *mut ()>(
        Some(cdrom_get_last_written),
    )
};

/// return the next writable block. also for udf file system.
fn cdrom_get_next_writable(
    mut cdi: *mut cdrom_device_info,
    next_writable: *mut i64,
) -> i32 {
    let mut di: __SlateRecord_cdrom_h_832 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(di) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 36usize) };
    }
    let mut ti: __SlateRecord_cdrom_h_878 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ti) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 32usize) };
    }
    let mut last_track: u16 = 0;
    let mut ret: i32 = 0;
    let mut ti_size: i32 = 0;
    '__slate_break_0: {
        if CDROM_CAN!(CDC_GENERIC_PACKET, cdi) != 0 {
            ret = cdrom_get_disc_info(cdi, core::ptr::addr_of_mut!(di));
            if !(ret < 0
                || (ret as u64)
                    < offsetof__37!().wrapping_add(core::mem::size_of::<u8>() as u64)) {
                // if unit didn't return msb, it's zeroed by cdrom_get_disc_info
                last_track = ((di.last_track_msb as i32) << 8i32
                    | (di.last_track_lsb as i32)) as u16;
                ti_size = cdrom_get_track_info(
                    cdi,
                    last_track,
                    1u8,
                    core::ptr::addr_of_mut!(ti),
                );
                if !(ti_size < 0 || (ti_size as u64) < offsetof__45!()) {
                    // if this track is blank, try the previous.
                    if (ti.__slate_bits_0.__get_blank() as i32) != 0 {
                        if (last_track as i32) == 1 {
                            break '__slate_break_0;
                        }
                        last_track = (last_track as i32).wrapping_sub(1) as u16;
                        ti_size = cdrom_get_track_info(
                            cdi,
                            last_track,
                            1u8,
                            core::ptr::addr_of_mut!(ti),
                        );
                        if ti_size < 0 {
                            break '__slate_break_0;
                        }
                    }
                    // if next recordable address field is valid, use it.
                    if (ti.__slate_bits_0.__get_nwa_v() as i32) != 0
                        && (ti_size as u64)
                            >= offsetof__110!()
                                .wrapping_add(core::mem::size_of::<u32>() as u64) {
                        unsafe {
                            *next_writable = __swab32!(ti.next_writable as u32) as i64;
                        }
                        return 0;
                    }
                }
            }
        }
    }
    ret = cdrom_get_last_written(cdi, next_writable);
    if ret != 0 {
        unsafe {
            *next_writable = 0;
        }
        return ret;
    } else {
        unsafe {
            *next_writable = (*next_writable).wrapping_add(7);
        }
        return 0;
    }
}

#[inline(never)]
fn mmc_ioctl_cdrom_read_data(
    cdi: *mut cdrom_device_info,
    arg: *mut (),
    cgc: *mut packet_command,
    cmd: i32,
) -> i32 {
    let mut __slate_compound_3: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut __slate_compound_4: __SlateRecord_slab_h_532 = unsafe {
        core::mem::zeroed()
    };
    let mut sshdr: scsi_sense_hdr = scsi_sense_hdr::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(sshdr) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    let mut msf: cdrom_msf = cdrom_msf::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(msf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 6usize) };
    }
    let mut blocksize: i32 = 0;
    let mut format: i32 = 0;
    let mut lba: i32 = 0;
    let mut ret: i32 = 0;
    match cmd {
        0x5314 => {
            blocksize = CD_FRAMESIZE_RAW;
        }
        0x530d => {
            blocksize = CD_FRAMESIZE;
            format = 2;
        }
        0x530c => {
            blocksize = CD_FRAMESIZE_RAW0!();
        }
        _ => {}
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(msf) as *mut (),
        (arg as *mut cdrom_msf) as *const (),
        core::mem::size_of::<cdrom_msf>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    lba = msf_to_lba(msf.cdmsf_min0, msf.cdmsf_sec0, msf.cdmsf_frame0);
    // FIXME: we need upper bound checking, too!!
    if lba < 0 {
        return EINVAL.wrapping_neg();
    }
    let mut __v1: *mut ();
    let mut __v2: *mut ();
    let mut _res: *mut () = core::ptr::null_mut();
    if mem_alloc_profiling_enabled() {
        let mut _old: *mut alloc_tag = core::ptr::null_mut();
        _old = core::ptr::null_mut::<alloc_tag>();
        _res = _kzalloc_noprof(
            blocksize as u64,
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
            blocksize as u64,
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
    unsafe {
        (*cgc).buffer = __v1 as *mut u8;
    }
    if ::slate_support::opaque_is_null(unsafe { (*cgc).buffer }) {
        return ENOMEM.wrapping_neg();
    }
    unsafe {
        memset(
            core::ptr::addr_of_mut!(sshdr) as *mut (),
            0i32,
            core::mem::size_of::<scsi_sense_hdr>() as u64,
        )
    };
    unsafe {
        (*cgc).sshdr = core::ptr::addr_of_mut!(sshdr);
        (*cgc).data_direction = CGC_DATA_READ as u8;
    }
    ret = cdrom_read_block(cdi, cgc, lba, 1i32, format, blocksize);
    '__slate_break_5: {
        if ret != 0 && (sshdr.sense_key as i32) == 0x05 && (sshdr.asc as i32) == 0x20
            && (sshdr.ascq as i32) == 0x00 {
            // SCSI-II devices are not required to support
            // READ_CD, so let's try switching block size
            if blocksize != CD_FRAMESIZE {
                ret = cdrom_switch_blocksize(cdi, blocksize);
                if ret != 0 {
                    break '__slate_break_5;
                }
            }
            unsafe {
                (*cgc).sshdr = core::ptr::null_mut::<scsi_sense_hdr>();
            }
            ret = cdrom_read_cd(cdi, cgc, lba, blocksize, 1i32);
            if blocksize != CD_FRAMESIZE {
                ret |= cdrom_switch_blocksize(cdi, CD_FRAMESIZE);
            }
        }
        if ret == 0
            && copy_to_user(arg, unsafe { (*cgc).buffer as *const () }, blocksize as u64)
                != 0 {
            ret = EFAULT.wrapping_neg();
        }
    }
    unsafe { kfree((*cgc).buffer as *const ()) };
    ret
}

#[inline(never)]
fn mmc_ioctl_cdrom_read_audio(cdi: *mut cdrom_device_info, arg: *mut ()) -> i32 {
    let mut __slate_compound_0: cdrom_read_audio = unsafe { core::mem::zeroed() };
    let mut ra: cdrom_read_audio = cdrom_read_audio::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ra) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 24usize) };
    }
    let mut lba: i32 = 0;
    if in_compat_syscall() {
        let mut ra32: compat_cdrom_read_audio = compat_cdrom_read_audio::ZERO;
        {
            let __slate_auto_bytes = (core::ptr::addr_of_mut!(ra32) as *mut _)
                as *mut u8;
            unsafe {
                core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize)
            };
        }
        if copy_from_user(
            core::ptr::addr_of_mut!(ra32) as *mut (),
            arg as *const (),
            core::mem::size_of::<compat_cdrom_read_audio>() as u64,
        ) != 0 {
            return EFAULT.wrapping_neg();
        }
        ra = unsafe {
            *{
                __slate_compound_0 = {
                    let mut __t0: cdrom_read_audio = core::mem::zeroed();
                    __t0.addr = ra32.addr;
                    __t0.addr_format = ra32.addr_format;
                    __t0.nframes = ra32.nframes;
                    __t0.buf = compat_ptr(ra32.buf) as *mut u8;
                    __t0
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        };
    } else {
        if copy_from_user(
            core::ptr::addr_of_mut!(ra) as *mut (),
            (arg as *mut cdrom_read_audio) as *const (),
            core::mem::size_of::<cdrom_read_audio>() as u64,
        ) != 0 {
            return EFAULT.wrapping_neg();
        }
    }
    if (ra.addr_format as i32) == CDROM_MSF {
        lba = unsafe {
            msf_to_lba(ra.addr.msf.minute, ra.addr.msf.second, ra.addr.msf.frame)
        };
    } else {
        if (ra.addr_format as i32) == CDROM_LBA {
            lba = unsafe { ra.addr.lba };
        } else {
            return EINVAL.wrapping_neg();
        }
    }
    // FIXME: we need upper bound checking, too!!
    if lba < 0 || ra.nframes <= 0 || ra.nframes > CD_FRAMES {
        return EINVAL.wrapping_neg();
    }
    cdrom_read_cdda(cdi, ra.buf, lba, ra.nframes)
}

#[inline(never)]
fn mmc_ioctl_cdrom_subchannel(cdi: *mut cdrom_device_info, arg: *mut ()) -> i32 {
    let mut ret: i32 = 0;
    let mut q: cdrom_subchnl = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(q) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    let mut requested: u8 = 0;
    let mut back: u8 = 0;
    if copy_from_user(
        core::ptr::addr_of_mut!(q) as *mut (),
        (arg as *mut cdrom_subchnl) as *const (),
        core::mem::size_of::<cdrom_subchnl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    requested = q.cdsc_format;
    if !((requested as i32) == CDROM_MSF || (requested as i32) == CDROM_LBA) {
        return EINVAL.wrapping_neg();
    }
    ret = cdrom_read_subchannel(cdi, core::ptr::addr_of_mut!(q), 0i32);
    if ret != 0 {
        return ret;
    }
    back = q.cdsc_format; // local copy
    sanitize_format(
        core::ptr::addr_of_mut!(q.cdsc_absaddr),
        core::ptr::addr_of_mut!(back),
        requested,
    );
    sanitize_format(
        core::ptr::addr_of_mut!(q.cdsc_reladdr),
        core::ptr::addr_of_mut!(q.cdsc_format),
        requested,
    );
    if copy_to_user(
        (arg as *mut cdrom_subchnl) as *mut (),
        core::ptr::addr_of_mut!(q) as *const (),
        core::mem::size_of::<cdrom_subchnl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    // cd_dbg(CD_DO_IOCTL, "CDROMSUBCHNL successful\n");
    0
}

#[inline(never)]
fn mmc_ioctl_cdrom_play_msf(
    cdi: *mut cdrom_device_info,
    arg: *mut (),
    cgc: *mut packet_command,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut msf: cdrom_msf = cdrom_msf::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(msf) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 6usize) };
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMPLAYMSF\n".as_ptr() as *mut u8);
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(msf) as *mut (),
        (arg as *mut cdrom_msf) as *const (),
        core::mem::size_of::<cdrom_msf>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_PLAY_AUDIO_MSF
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(3 as isize) = msf.cdmsf_min0;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(4 as isize) = msf.cdmsf_sec0;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(5 as isize) = msf.cdmsf_frame0;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(6 as isize) = msf.cdmsf_min1;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = msf.cdmsf_sec1;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = msf.cdmsf_frame1;
        (*cgc).data_direction = CGC_DATA_NONE as u8;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

#[inline(never)]
fn mmc_ioctl_cdrom_play_blk(
    cdi: *mut cdrom_device_info,
    arg: *mut (),
    cgc: *mut packet_command,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    let mut blk: cdrom_blk = cdrom_blk::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(blk) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 8usize) };
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMPLAYBLK\n".as_ptr() as *mut u8);
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(blk) as *mut (),
        (arg as *mut cdrom_blk) as *const (),
        core::mem::size_of::<cdrom_blk>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_PLAY_AUDIO_10 as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(2 as isize) = (blk.from >> 24i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(3 as isize) = (blk.from >> 16i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(4 as isize) = (blk.from >> 8i32 & 0xff)
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(5 as isize) = (blk.from & 0xff) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(7 as isize) = ((blk.len as i32) >> 8i32
            & 0xff) as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = ((blk.len as i32) & 0xff)
            as u8;
        (*cgc).data_direction = CGC_DATA_NONE as u8;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

#[inline(never)]
fn mmc_ioctl_cdrom_volume(
    cdi: *mut cdrom_device_info,
    arg: *mut (),
    cgc: *mut packet_command,
    cmd: u32,
) -> i32 {
    let mut volctrl: cdrom_volctrl = cdrom_volctrl::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(volctrl) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 4usize) };
    }
    let mut buffer: __SlateAlign16<[u8; 32]> = __SlateAlign16([0u8; 32]);
    let mut mask: __SlateAlign16<[u8; 32]> = __SlateAlign16([0u8; 32]);
    let mut offset: u16 = 0;
    let mut ret: i32 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROMVOLUME\n".as_ptr() as *mut u8);
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(volctrl) as *mut (),
        (arg as *mut cdrom_volctrl) as *const (),
        core::mem::size_of::<cdrom_volctrl>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    unsafe {
        (*cgc).buffer = buffer.0.as_mut_ptr();
        (*cgc).buflen = 24;
    }
    ret = cdrom_mode_sense(cdi, cgc, GPMODE_AUDIO_CTL_PAGE, 0i32);
    if ret != 0 {
        return ret;
    }
    // originally the code depended on buffer[1] to determine
    // how much data is available for transfer. buffer[1] is
    // unfortunately ambigious and the only reliable way seem
    // to be to simply skip over the block descriptor...
    offset = 8i32
        .wrapping_add(
            unsafe {
                __swab16!(
                    *(buffer.0.as_mut_ptr().wrapping_offset(6 as isize) as *mut u16)
                        as u16
                ) as i32
            },
        ) as u16;
    if ((offset as i32).wrapping_add(16) as u64)
        > (core::mem::size_of::<[u8; 32]>() as u64) {
        return E2BIG.wrapping_neg();
    }
    if ((offset as i32).wrapping_add(16) as u32) > unsafe { (*cgc).buflen } {
        unsafe {
            (*cgc).buflen = (offset as i32).wrapping_add(16) as u32;
        }
        ret = cdrom_mode_sense(cdi, cgc, GPMODE_AUDIO_CTL_PAGE, 0i32);
        if ret != 0 {
            return ret;
        }
    }
    // sanity check
    if (buffer.0[offset as usize] as i32) & 0x3f != GPMODE_AUDIO_CTL_PAGE
        || (buffer.0[(offset as i32).wrapping_add(1) as usize] as i32) < 14 {
        return EINVAL.wrapping_neg();
    }
    // now we have the current volume settings. if it was only
    // a CDROMVOLREAD, return these values
    if cmd == (CDROMVOLREAD as u32) {
        volctrl.channel0 = buffer.0[(offset as i32).wrapping_add(9) as usize];
        volctrl.channel1 = buffer.0[(offset as i32).wrapping_add(11) as usize];
        volctrl.channel2 = buffer.0[(offset as i32).wrapping_add(13) as usize];
        volctrl.channel3 = buffer.0[(offset as i32).wrapping_add(15) as usize];
        if copy_to_user(
            (arg as *mut cdrom_volctrl) as *mut (),
            core::ptr::addr_of_mut!(volctrl) as *const (),
            core::mem::size_of::<cdrom_volctrl>() as u64,
        ) != 0 {
            return EFAULT.wrapping_neg();
        }
        return 0;
    }
    // get the volume mask
    unsafe {
        (*cgc).buffer = mask.0.as_mut_ptr();
    }
    ret = cdrom_mode_sense(cdi, cgc, GPMODE_AUDIO_CTL_PAGE, 1i32);
    if ret != 0 {
        return ret;
    }
    buffer.0[(offset as i32).wrapping_add(9) as usize] = ((volctrl.channel0 as i32)
        & (mask.0[(offset as i32).wrapping_add(9) as usize] as i32)) as u8;
    buffer.0[(offset as i32).wrapping_add(11) as usize] = ((volctrl.channel1 as i32)
        & (mask.0[(offset as i32).wrapping_add(11) as usize] as i32)) as u8;
    buffer.0[(offset as i32).wrapping_add(13) as usize] = ((volctrl.channel2 as i32)
        & (mask.0[(offset as i32).wrapping_add(13) as usize] as i32)) as u8;
    buffer.0[(offset as i32).wrapping_add(15) as usize] = ((volctrl.channel3 as i32)
        & (mask.0[(offset as i32).wrapping_add(15) as usize] as i32)) as u8;
    // set volume
    unsafe {
        (*cgc).buffer = buffer.0
            .as_mut_ptr()
            .wrapping_offset(offset as isize)
            .wrapping_offset(-(8 as isize));
        (*cgc).buflen = (*cgc).buflen
            .wrapping_sub((offset as i32).wrapping_sub(8) as u32);
    }
    unsafe { memset((*cgc).buffer as *mut (), 0i32, 8u64) };
    cdrom_mode_select(cdi, cgc)
}

#[inline(never)]
fn mmc_ioctl_cdrom_start_stop(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
    cmd: i32,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering CDROMSTART/CDROMSTOP\n".as_ptr() as *mut u8
        );
    }
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_START_STOP_UNIT
            as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(1 as isize) = 1;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(4 as isize) = ((cmd == CDROMSTART)
            as i32) as u8;
        (*cgc).data_direction = CGC_DATA_NONE as u8;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

#[inline(never)]
fn mmc_ioctl_cdrom_pause_resume(
    cdi: *mut cdrom_device_info,
    cgc: *mut packet_command,
    cmd: i32,
) -> i32 {
    let cdo: *const cdrom_device_ops = unsafe { (*cdi).ops };
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(
            c"\x017cdrom: entering CDROMPAUSE/CDROMRESUME\n".as_ptr() as *mut u8
        );
    }
    unsafe {
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(0 as isize) = GPCMD_PAUSE_RESUME as u8;
        *(*cgc).cmd.as_mut_ptr().wrapping_offset(8 as isize) = ((cmd == CDROMRESUME)
            as i32) as u8;
        (*cgc).data_direction = CGC_DATA_NONE as u8;
    }
    unsafe { (*cdo).generic_packet.unwrap()(cdi, cgc) }
}

#[inline(never)]
fn mmc_ioctl_dvd_read_struct(
    mut cdi: *mut cdrom_device_info,
    arg: *mut (),
    cgc: *mut packet_command,
) -> i32 {
    let mut ret: i32 = 0;
    let mut s: *mut __SlateRecord_cdrom_h_603 = core::ptr::null_mut();
    let size: i32 = core::mem::size_of::<__SlateRecord_cdrom_h_603>() as i32;
    if CDROM_CAN!(CDC_DVD, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    s = unsafe {
        memdup_user(arg as *const (), size as u64) as *mut __SlateRecord_cdrom_h_603
    };
    if IS_ERR(s as *const ()) {
        return PTR_ERR(s as *const ()) as i32;
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering DVD_READ_STRUCT\n".as_ptr() as *mut u8);
    }
    ret = dvd_read_struct(cdi, s, cgc);
    if ret == 0 {
        if copy_to_user(arg, s as *const (), size as u64) != 0 {
            ret = EFAULT.wrapping_neg();
        }
    }
    unsafe { kfree(s as *const ()) };
    ret
}

#[inline(never)]
fn mmc_ioctl_dvd_auth(mut cdi: *mut cdrom_device_info, arg: *mut ()) -> i32 {
    let mut ret: i32 = 0;
    let mut ai: __SlateRecord_cdrom_h_706 = unsafe { core::mem::zeroed() };
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(ai) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 16usize) };
    }
    if CDROM_CAN!(CDC_DVD, cdi) == 0 {
        return ENOSYS.wrapping_neg();
    }
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering DVD_AUTH\n".as_ptr() as *mut u8);
    }
    if copy_from_user(
        core::ptr::addr_of_mut!(ai) as *mut (),
        (arg as *mut __SlateRecord_cdrom_h_706) as *const (),
        core::mem::size_of::<__SlateRecord_cdrom_h_706>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    ret = dvd_do_auth(cdi, core::ptr::addr_of_mut!(ai));
    if ret != 0 {
        return ret;
    }
    if copy_to_user(
        (arg as *mut __SlateRecord_cdrom_h_706) as *mut (),
        core::ptr::addr_of_mut!(ai) as *const (),
        core::mem::size_of::<__SlateRecord_cdrom_h_706>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[inline(never)]
fn mmc_ioctl_cdrom_next_writable(cdi: *mut cdrom_device_info, arg: *mut ()) -> i32 {
    let mut ret: i32 = 0;
    let mut next: i64 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_NEXT_WRITABLE\n".as_ptr() as *mut u8);
    }
    ret = cdrom_get_next_writable(cdi, core::ptr::addr_of_mut!(next));
    if ret != 0 {
        return ret;
    }
    if copy_to_user(
        (arg as *mut i64) as *mut (),
        core::ptr::addr_of_mut!(next) as *const (),
        core::mem::size_of::<i64>() as u64,
    ) != 0 {
        return EFAULT.wrapping_neg();
    }
    0
}

#[inline(never)]
fn mmc_ioctl_cdrom_last_written(cdi: *mut cdrom_device_info, arg: *mut ()) -> i32 {
    let mut ret: i32 = 0;
    let mut last: i64 = 0;
    if 0x1 & CD_DO_IOCTL != 0 || (unsafe { debug as i32 }) == 1 {
        no_printk__2!(c"\x017cdrom: entering CDROM_LAST_WRITTEN\n".as_ptr() as *mut u8);
    }
    ret = cdrom_get_last_written(cdi, core::ptr::addr_of_mut!(last));
    if ret != 0 {
        return ret;
    }
    if in_compat_syscall() {
        let mut __v1: i64;
        might_fault();
        let mut __v2: i64;
        let mut __ret_pu: i32 = 0;
        let mut __ptr_pu: *mut () = core::ptr::null_mut();
        let mut __val_pu: i32 = 0;
        let mut __x: i32 = last as i32;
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
        return __v1 as i32;
    }
    let mut __v3: i64;
    might_fault();
    let mut __v4: i64;
    let mut __ret_pu: i32 = 0;
    let mut __ptr_pu: *mut () = core::ptr::null_mut();
    let mut __val_pu: i64 = 0;
    let mut __x: i64 = last;
    let __ptr: *mut i64 = arg as *mut i64;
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
    instrument_put_user__6!(__x, __ptr);
    __v4 = __ret_pu as i64;
    __v3 = __v4;
    __v3 as i32
}

fn mmc_ioctl(cdi: *mut cdrom_device_info, cmd: u32, arg: u64) -> i32 {
    let mut cgc: packet_command = packet_command::ZERO;
    {
        let __slate_auto_bytes = (core::ptr::addr_of_mut!(cgc) as *mut _) as *mut u8;
        unsafe { core::ptr::write_bytes(__slate_auto_bytes.add(0usize), 0u8, 64usize) };
    }
    let userptr: *mut () = arg as *mut ();
    unsafe {
        memset(
            core::ptr::addr_of_mut!(cgc) as *mut (),
            0i32,
            core::mem::size_of::<packet_command>() as u64,
        )
    };
    // build a unified command and queue it through
    // cdo->generic_packet()
    match cmd {
        0x530c | 0x530d | 0x5314 => {
            return mmc_ioctl_cdrom_read_data(
                cdi,
                userptr,
                core::ptr::addr_of_mut!(cgc),
                cmd as i32,
            );
        }
        0x530e => {
            return mmc_ioctl_cdrom_read_audio(cdi, userptr);
        }
        0x530b => {
            return mmc_ioctl_cdrom_subchannel(cdi, userptr);
        }
        0x5303 => {
            return mmc_ioctl_cdrom_play_msf(cdi, userptr, core::ptr::addr_of_mut!(cgc));
        }
        0x5317 => {
            return mmc_ioctl_cdrom_play_blk(cdi, userptr, core::ptr::addr_of_mut!(cgc));
        }
        0x530a | 0x5313 => {
            return mmc_ioctl_cdrom_volume(
                cdi,
                userptr,
                core::ptr::addr_of_mut!(cgc),
                cmd,
            );
        }
        0x5307 | 0x5308 => {
            return mmc_ioctl_cdrom_start_stop(
                cdi,
                core::ptr::addr_of_mut!(cgc),
                cmd as i32,
            );
        }
        0x5301 | 0x5302 => {
            return mmc_ioctl_cdrom_pause_resume(
                cdi,
                core::ptr::addr_of_mut!(cgc),
                cmd as i32,
            );
        }
        0x5390 => {
            return mmc_ioctl_dvd_read_struct(cdi, userptr, core::ptr::addr_of_mut!(cgc));
        }
        0x5392 => {
            return mmc_ioctl_dvd_auth(cdi, userptr);
        }
        0x5394 => {
            return mmc_ioctl_cdrom_next_writable(cdi, userptr);
        }
        0x5395 => {
            return mmc_ioctl_cdrom_last_written(cdi, userptr);
        }
        _ => {}
    }
    ENOTTY.wrapping_neg()
}

/// Just about every imaginable ioctl is supported in the Uniform layer
/// these days.
/// ATAPI / SCSI specific code now mainly resides in mmc_ioctl().
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_ioctl")]
extern "C" fn cdrom_ioctl(
    mut cdi: *mut cdrom_device_info,
    bdev: *mut block_device,
    cmd: u32,
    arg: u64,
) -> i32 {
    let argp: *mut () = arg as *mut ();
    let mut ret: i32 = 0;
    match cmd {
        0x5310 => {
            return cdrom_ioctl_multisession(cdi, argp);
        }
        0x5309 => {
            return cdrom_ioctl_eject(cdi);
        }
        0x5319 => {
            return cdrom_ioctl_closetray(cdi);
        }
        0x530f => {
            return cdrom_ioctl_eject_sw(cdi, arg);
        }
        0x5325 => {
            return cdrom_ioctl_media_changed(cdi, arg);
        }
        0x5396 => {
            return cdrom_ioctl_timed_media_change(cdi, arg);
        }
        0x5320 => {
            return cdrom_ioctl_set_options(cdi, arg);
        }
        0x5321 => {
            return cdrom_ioctl_clear_options(cdi, arg);
        }
        0x5322 => {
            return cdrom_ioctl_select_speed(cdi, arg);
        }
        0x5323 => {
            return cdrom_ioctl_select_disc(cdi, arg);
        }
        0x5312 => {
            return cdrom_ioctl_reset(cdi, bdev);
        }
        0x5329 => {
            return cdrom_ioctl_lock_door(cdi, arg);
        }
        0x5330 => {
            return cdrom_ioctl_debug(cdi, arg);
        }
        0x5331 => {
            return cdrom_ioctl_get_capability(cdi);
        }
        0x5311 => {
            return cdrom_ioctl_get_mcn(cdi, argp);
        }
        0x5326 => {
            return cdrom_ioctl_drive_status(cdi, arg);
        }
        0x5327 => {
            return cdrom_ioctl_disc_status(cdi);
        }
        0x5328 => {
            return cdrom_ioctl_changer_nslots(cdi);
        }
        _ => {}
    }
    // Use the ioctls that are implemented through the generic_packet()
    // interface. this may look at bit funny, but if -ENOTTY is
    // returned that particular ioctl is not implemented and we
    // let it go through the device specific ones.
    if CDROM_CAN!(CDC_GENERIC_PACKET, cdi) != 0 {
        ret = mmc_ioctl(cdi, cmd, arg);
        if ret != ENOTTY.wrapping_neg() {
            return ret;
        }
    }
    // Note: most of the cd_dbg() calls are commented out here,
    // because they fill up the sys log when CD players poll
    // the drive.
    match cmd {
        0x530b => {
            return cdrom_ioctl_get_subchnl(cdi, argp);
        }
        0x5305 => {
            return cdrom_ioctl_read_tochdr(cdi, argp);
        }
        0x5306 => {
            return cdrom_ioctl_read_tocentry(cdi, argp);
        }
        0x5303 => {
            return cdrom_ioctl_play_msf(cdi, argp);
        }
        0x5304 => {
            return cdrom_ioctl_play_trkind(cdi, argp);
        }
        0x530a => {
            return cdrom_ioctl_volctrl(cdi, argp);
        }
        0x5313 => {
            return cdrom_ioctl_volread(cdi, argp);
        }
        0x5301 | 0x5302 | 0x5307 | 0x5308 => {
            return cdrom_ioctl_audioctl(cdi, cmd);
        }
        _ => {}
    }
    ENOSYS.wrapping_neg()
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_ioctl_617: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn(*mut cdrom_device_info, *mut block_device, u32, u64) -> i32>, *mut ()>(
        Some(cdrom_ioctl),
    )
};

#[repr(C)]
#[derive(Clone, Copy)]
struct cdrom_sysctl_settings {
    /// general info
    info: [u8; 1000],
    /// close tray upon mount, etc
    autoclose: i32,
    /// eject on umount
    autoeject: i32,
    /// turn on debugging messages
    debug: i32,
    /// lock the door on device open
    lock: i32,
    /// check media type
    check: i32,
}

impl cdrom_sysctl_settings {
    const ZERO: Self = Self {
        info: [0u8; 1000],
        autoclose: 0i32,
        autoeject: 0i32,
        debug: 0i32,
        lock: 0i32,
        check: 0i32,
    };
}

static mut cdrom_sysctl_settings: cdrom_sysctl_settings = cdrom_sysctl_settings::ZERO;

fn cdrom_print_info(
    header: *const u8,
    val: i32,
    info: *mut u8,
    pos: &mut i32,
    option: u32,
) -> i32 {
    let max_size: i32 = core::mem::size_of::<[u8; 1000]>() as i32;
    let mut cdi: *mut cdrom_device_info = core::ptr::null_mut();
    let mut ret: i32 = 0;
    ret = unsafe {
        scnprintf(
            info.wrapping_offset(*pos as isize),
            max_size.wrapping_sub(*pos) as u64,
            header,
        )
    };
    if ret == 0 {
        return 1;
    }
    *pos = (*pos).wrapping_add(ret);
    cdi = list_first_entry__17!(core::ptr::addr_of_mut!(cdrom_list));
    while list_entry_is_head!(cdi, core::ptr::addr_of_mut!(cdrom_list), list) == 0 {
        match option {
            CTL_NAME => {
                ret = unsafe {
                    scnprintf(
                        info.wrapping_offset(*pos as isize),
                        max_size.wrapping_sub(*pos) as u64,
                        c"\t%s".as_ptr() as *const u8,
                        (*cdi).name.as_mut_ptr(),
                    )
                };
            }
            CTL_SPEED => {
                ret = unsafe {
                    scnprintf(
                        info.wrapping_offset(*pos as isize),
                        max_size.wrapping_sub(*pos) as u64,
                        c"\t%d".as_ptr() as *const u8,
                        (*cdi).speed,
                    )
                };
            }
            CTL_SLOTS => {
                ret = unsafe {
                    scnprintf(
                        info.wrapping_offset(*pos as isize),
                        max_size.wrapping_sub(*pos) as u64,
                        c"\t%d".as_ptr() as *const u8,
                        (*cdi).capacity,
                    )
                };
            }
            CTL_CAPABILITY => {
                ret = unsafe {
                    scnprintf(
                        info.wrapping_offset(*pos as isize),
                        max_size.wrapping_sub(*pos) as u64,
                        c"\t%d".as_ptr() as *const u8,
                        (CDROM_CAN!(val, cdi) != 0) as i32,
                    )
                };
            }
            _ => {
                printk__3!(
                    c"\x016cdrom: invalid option%d\n".as_ptr() as *mut u8,
                    option
                );
                return 1;
            }
        }
        if ret == 0 {
            return 1;
        }
        *pos = (*pos).wrapping_add(ret);
        cdi = list_next_entry__31!(cdi, list);
    }
    0
}

#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_sysctl_info")]
extern "C" fn cdrom_sysctl_info(
    ctl: *const ctl_table,
    write: i32,
    buffer: *mut (),
    lenp: *mut u64,
    ppos: *mut i64,
) -> i32 {
    let mut pos: i32 = 0;
    let info: *mut u8 = unsafe {
        core::ptr::addr_of_mut!(cdrom_sysctl_settings.info) as *mut u8
    };
    let max_size: i32 = core::mem::size_of::<[u8; 1000]>() as i32;
    if (unsafe { *lenp }) == 0 || (unsafe { *ppos }) != 0 && write == 0 {
        unsafe {
            *lenp = 0;
        }
        return 0;
    }
    unsafe { mutex_lock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    pos = unsafe {
        sprintf(
            info,
            c"CD-ROM information, Id: cdrom.c 3.20 2003/12/17\n".as_ptr() as *const u8,
        )
    };
    '__join_1: {
        if cdrom_print_info(
            c"\ndrive name:\t".as_ptr() as *const u8,
            0i32,
            info,
            &mut pos,
            CTL_NAME,
        ) == 0 {
            if cdrom_print_info(
                c"\ndrive speed:\t".as_ptr() as *const u8,
                0i32,
                info,
                &mut pos,
                CTL_SPEED,
            ) == 0 {
                if cdrom_print_info(
                    c"\ndrive # of slots:".as_ptr() as *const u8,
                    0i32,
                    info,
                    &mut pos,
                    CTL_SLOTS,
                ) == 0 {
                    if cdrom_print_info(
                        c"\nCan close tray:\t".as_ptr() as *const u8,
                        CDC_CLOSE_TRAY,
                        info,
                        &mut pos,
                        CTL_CAPABILITY,
                    ) == 0 {
                        if cdrom_print_info(
                            c"\nCan open tray:\t".as_ptr() as *const u8,
                            CDC_OPEN_TRAY,
                            info,
                            &mut pos,
                            CTL_CAPABILITY,
                        ) == 0 {
                            if cdrom_print_info(
                                c"\nCan lock tray:\t".as_ptr() as *const u8,
                                CDC_LOCK,
                                info,
                                &mut pos,
                                CTL_CAPABILITY,
                            ) == 0 {
                                if cdrom_print_info(
                                    c"\nCan change speed:".as_ptr() as *const u8,
                                    CDC_SELECT_SPEED,
                                    info,
                                    &mut pos,
                                    CTL_CAPABILITY,
                                ) == 0 {
                                    if cdrom_print_info(
                                        c"\nCan select disk:".as_ptr() as *const u8,
                                        CDC_SELECT_DISC,
                                        info,
                                        &mut pos,
                                        CTL_CAPABILITY,
                                    ) == 0 {
                                        if cdrom_print_info(
                                            c"\nCan read multisession:".as_ptr() as *const u8,
                                            CDC_MULTI_SESSION,
                                            info,
                                            &mut pos,
                                            CTL_CAPABILITY,
                                        ) == 0 {
                                            if cdrom_print_info(
                                                c"\nCan read MCN:\t".as_ptr() as *const u8,
                                                CDC_MCN,
                                                info,
                                                &mut pos,
                                                CTL_CAPABILITY,
                                            ) == 0 {
                                                if cdrom_print_info(
                                                    c"\nReports media changed:".as_ptr() as *const u8,
                                                    CDC_MEDIA_CHANGED,
                                                    info,
                                                    &mut pos,
                                                    CTL_CAPABILITY,
                                                ) == 0 {
                                                    if cdrom_print_info(
                                                        c"\nCan play audio:\t".as_ptr() as *const u8,
                                                        CDC_PLAY_AUDIO,
                                                        info,
                                                        &mut pos,
                                                        CTL_CAPABILITY,
                                                    ) == 0 {
                                                        if cdrom_print_info(
                                                            c"\nCan write CD-R:\t".as_ptr() as *const u8,
                                                            CDC_CD_R,
                                                            info,
                                                            &mut pos,
                                                            CTL_CAPABILITY,
                                                        ) == 0 {
                                                            if cdrom_print_info(
                                                                c"\nCan write CD-RW:".as_ptr() as *const u8,
                                                                CDC_CD_RW,
                                                                info,
                                                                &mut pos,
                                                                CTL_CAPABILITY,
                                                            ) == 0 {
                                                                if cdrom_print_info(
                                                                    c"\nCan read DVD:\t".as_ptr() as *const u8,
                                                                    CDC_DVD,
                                                                    info,
                                                                    &mut pos,
                                                                    CTL_CAPABILITY,
                                                                ) == 0 {
                                                                    if cdrom_print_info(
                                                                        c"\nCan write DVD-R:".as_ptr() as *const u8,
                                                                        CDC_DVD_R,
                                                                        info,
                                                                        &mut pos,
                                                                        CTL_CAPABILITY,
                                                                    ) == 0 {
                                                                        if cdrom_print_info(
                                                                            c"\nCan write DVD-RAM:".as_ptr() as *const u8,
                                                                            CDC_DVD_RAM,
                                                                            info,
                                                                            &mut pos,
                                                                            CTL_CAPABILITY,
                                                                        ) == 0 {
                                                                            if cdrom_print_info(
                                                                                c"\nCan read MRW:\t".as_ptr() as *const u8,
                                                                                CDC_MRW,
                                                                                info,
                                                                                &mut pos,
                                                                                CTL_CAPABILITY,
                                                                            ) == 0 {
                                                                                if cdrom_print_info(
                                                                                    c"\nCan write MRW:\t".as_ptr() as *const u8,
                                                                                    CDC_MRW_W,
                                                                                    info,
                                                                                    &mut pos,
                                                                                    CTL_CAPABILITY,
                                                                                ) == 0 {
                                                                                    if cdrom_print_info(
                                                                                        c"\nCan write RAM:\t".as_ptr() as *const u8,
                                                                                        CDC_RAM,
                                                                                        info,
                                                                                        &mut pos,
                                                                                        CTL_CAPABILITY,
                                                                                    ) == 0 {
                                                                                        if (unsafe {
                                                                                            scnprintf(
                                                                                                info.wrapping_offset(pos as isize),
                                                                                                max_size.wrapping_sub(pos) as u64,
                                                                                                c"\n\n".as_ptr() as *const u8,
                                                                                            )
                                                                                        }) != 0 {
                                                                                            break '__join_1;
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
                }
            }
        }
        printk__2!(c"\x016cdrom: info buffer too small\n".as_ptr() as *mut u8);
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    unsafe { proc_dostring(ctl, write, buffer, lenp, ppos) }
}

/// Unfortunately, per device settings are not implemented through
/// procfs/sysctl yet. When they are, this will naturally disappear. For now
/// just update all drives. Later this will become the template on which
/// new registered drives will be based.
fn cdrom_update_settings() {
    let mut cdi: *mut cdrom_device_info = core::ptr::null_mut();
    unsafe { mutex_lock(core::ptr::addr_of_mut!(cdrom_mutex)) };
    cdi = list_first_entry__17!(core::ptr::addr_of_mut!(cdrom_list));
    while list_entry_is_head!(cdi, core::ptr::addr_of_mut!(cdrom_list), list) == 0 {
        if (unsafe { autoclose }) && CDROM_CAN!(CDC_CLOSE_TRAY, cdi) != 0 {
            let __t0 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                | CDO_AUTO_CLOSE) as u32;
            unsafe { (*cdi).__slate_bits_0.__set_options(__t0) };
        } else {
            if !unsafe { autoclose } {
                let __t1 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                    & !CDO_AUTO_CLOSE) as u32;
                unsafe { (*cdi).__slate_bits_0.__set_options(__t1) };
            }
        }
        if (unsafe { autoeject }) && CDROM_CAN!(CDC_OPEN_TRAY, cdi) != 0 {
            let __t2 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                | CDO_AUTO_EJECT) as u32;
            unsafe { (*cdi).__slate_bits_0.__set_options(__t2) };
        } else {
            if !unsafe { autoeject } {
                let __t3 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                    & !CDO_AUTO_EJECT) as u32;
                unsafe { (*cdi).__slate_bits_0.__set_options(__t3) };
            }
        }
        if (unsafe { lockdoor }) && CDROM_CAN!(CDC_LOCK, cdi) != 0 {
            let __t4 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                | CDO_LOCK) as u32;
            unsafe { (*cdi).__slate_bits_0.__set_options(__t4) };
        } else {
            if !unsafe { lockdoor } {
                let __t5 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                    & !CDO_LOCK) as u32;
                unsafe { (*cdi).__slate_bits_0.__set_options(__t5) };
            }
        }
        if unsafe { check_media_type } {
            let __t6 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                | CDO_CHECK_TYPE) as u32;
            unsafe { (*cdi).__slate_bits_0.__set_options(__t6) };
        } else {
            let __t7 = ((unsafe { (*cdi).__slate_bits_0.__get_options() as i32 })
                & !CDO_CHECK_TYPE) as u32;
            unsafe { (*cdi).__slate_bits_0.__set_options(__t7) };
        }
        cdi = list_next_entry__31!(cdi, list);
    }
    unsafe { mutex_unlock(core::ptr::addr_of_mut!(cdrom_mutex)) };
}

#[unsafe(link_section = ".text.slate_distinct.cdrom.cdrom_sysctl_handler")]
extern "C" fn cdrom_sysctl_handler(
    ctl: *const ctl_table,
    write: i32,
    buffer: *mut (),
    lenp: *mut u64,
    ppos: *mut i64,
) -> i32 {
    let mut ret: i32 = 0;
    ret = unsafe { proc_dointvec(ctl, write, buffer, lenp, ppos) };
    if write != 0 {
        // we only care for 1 or 0.
        unsafe {
            autoclose = cdrom_sysctl_settings.autoclose != 0;
            autoeject = cdrom_sysctl_settings.autoeject != 0;
            debug = cdrom_sysctl_settings.debug != 0;
            lockdoor = cdrom_sysctl_settings.lock != 0;
            check_media_type = cdrom_sysctl_settings.check != 0;
        }
        // update the option flags according to the changes. we
        // don't have per device options through sysctl yet,
        // but we will have and then this will disappear.
        cdrom_update_settings();
    }
    ret
}

// Place files in /proc/sys/dev/cdrom
static cdrom_table: __SlateAlign16<[ctl_table; 6]> = __SlateAlign16(
    [
        {
            let mut __t0: ctl_table = unsafe { core::mem::zeroed() };
            __t0.procname = c"info".as_ptr() as *const u8;
            __t0.data = unsafe {
                core::ptr::addr_of_mut!(cdrom_sysctl_settings.info) as *mut ()
            };
            __t0.maxlen = 1000i32;
            __t0.mode = 0o444u16;
            __t0.proc_handler = Some(cdrom_sysctl_info);
            __t0
        },
        {
            let mut __t1: ctl_table = unsafe { core::mem::zeroed() };
            __t1.procname = c"autoclose".as_ptr() as *const u8;
            __t1.data = unsafe {
                core::ptr::addr_of_mut!(cdrom_sysctl_settings.autoclose) as *mut ()
            };
            __t1.maxlen = core::mem::size_of::<i32>() as i32;
            __t1.mode = 0o644u16;
            __t1.proc_handler = Some(cdrom_sysctl_handler);
            __t1
        },
        {
            let mut __t2: ctl_table = unsafe { core::mem::zeroed() };
            __t2.procname = c"autoeject".as_ptr() as *const u8;
            __t2.data = unsafe {
                core::ptr::addr_of_mut!(cdrom_sysctl_settings.autoeject) as *mut ()
            };
            __t2.maxlen = core::mem::size_of::<i32>() as i32;
            __t2.mode = 0o644u16;
            __t2.proc_handler = Some(cdrom_sysctl_handler);
            __t2
        },
        {
            let mut __t3: ctl_table = unsafe { core::mem::zeroed() };
            __t3.procname = c"debug".as_ptr() as *const u8;
            __t3.data = unsafe {
                core::ptr::addr_of_mut!(cdrom_sysctl_settings.debug) as *mut ()
            };
            __t3.maxlen = core::mem::size_of::<i32>() as i32;
            __t3.mode = 0o644u16;
            __t3.proc_handler = Some(cdrom_sysctl_handler);
            __t3
        },
        {
            let mut __t4: ctl_table = unsafe { core::mem::zeroed() };
            __t4.procname = c"lock".as_ptr() as *const u8;
            __t4.data = unsafe {
                core::ptr::addr_of_mut!(cdrom_sysctl_settings.lock) as *mut ()
            };
            __t4.maxlen = core::mem::size_of::<i32>() as i32;
            __t4.mode = 0o644u16;
            __t4.proc_handler = Some(cdrom_sysctl_handler);
            __t4
        },
        {
            let mut __t5: ctl_table = unsafe { core::mem::zeroed() };
            __t5.procname = c"check_media".as_ptr() as *const u8;
            __t5.data = unsafe {
                core::ptr::addr_of_mut!(cdrom_sysctl_settings.check) as *mut ()
            };
            __t5.maxlen = core::mem::size_of::<i32>() as i32;
            __t5.mode = 0o644u16;
            __t5.proc_handler = Some(cdrom_sysctl_handler);
            __t5
        },
    ],
);

static mut cdrom_sysctl_header: *mut ctl_table_header = unsafe { core::mem::zeroed() };

fn cdrom_sysctl_register() {
    if !atomic_add_unless(core::ptr::addr_of_mut!(initialized), 1i32, 1i32) {
        return;
    }
    unsafe {
        cdrom_sysctl_header = register_sysctl!(
            c"dev/cdrom".as_ptr() as *mut u8,
            core::ptr::addr_of!(cdrom_table.0) as *const ctl_table
        );
    }
    // set the defaults
    unsafe {
        cdrom_sysctl_settings.autoclose = autoclose as i32;
        cdrom_sysctl_settings.autoeject = autoeject as i32;
        cdrom_sysctl_settings.debug = debug as i32;
        cdrom_sysctl_settings.lock = lockdoor as i32;
        cdrom_sysctl_settings.check = check_media_type as i32;
    }
}

static mut initialized: __SlateRecord_types_h_188 = __SlateRecord_types_h_188 {
    counter: 0i32,
};

fn cdrom_sysctl_unregister() {
    unsafe { unregister_sysctl_table(cdrom_sysctl_header) };
}

#[unsafe(link_section = ".init.text")]
extern "C" fn cdrom_init() -> i32 {
    cdrom_sysctl_register();
    0
}

#[unsafe(link_section = ".exit.text")]
extern "C" fn cdrom_exit() {
    printk__2!(c"\x016cdrom: Uniform CD-ROM driver unloaded\n".as_ptr() as *mut u8);
    cdrom_sysctl_unregister();
}

#[used(compiler)]
#[unsafe(link_section = ".discard.addressable")]
static mut __UNIQUE_ID_addressable_cdrom_init_619: *mut () = unsafe {
    core::mem::transmute::<Option<unsafe extern "C" fn() -> i32>, *mut ()>(
        Some(cdrom_init),
    )
};

#[unsafe(link_section = ".exitcall.exit")]
static mut __exitcall_cdrom_exit: Option<unsafe extern "C" fn()> = Some(cdrom_exit);

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_620: [u8; 40] = *b"cdrom.description=Uniform CD-ROM driver\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_621: [u8; 31] = *b"cdrom.file=drivers/cdrom/cdrom\0";

#[used(compiler)]
#[unsafe(link_section = ".modinfo")]
static __UNIQUE_ID_modinfo_622: [u8; 18] = *b"cdrom.license=GPL\0";

static __slate_asm_string___kmalloc_index_0: [u8; 1] = *b"\0";

static __slate_asm_string___kmalloc_index_1: [u8; 50] = *b"/home/takashi/c-corpus/linux/include/linux/slab.h\0";

static __slate_asm_string_check_copy_size_1: [u8; 1] = *b"\0";

static __slate_asm_string_check_copy_size_2: [u8; 55] = *b"/home/takashi/c-corpus/linux/include/linux/ucopysize.h\0";

static __slate_asm_string_instrument_atomic_check_alignment_0: [u8; 1] = *b"\0";

static __slate_asm_string_instrument_atomic_check_alignment_1: [u8; 58] = *b"/home/takashi/c-corpus/linux/include/linux/instrumented.h\0";

static __slate_asm_string_ktime_divns_0: [u8; 1] = *b"\0";

static __slate_asm_string_ktime_divns_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/include/linux/ktime.h\0";

static __slate_asm_string_media_changed_0: [u8; 1] = *b"\0";

static __slate_asm_string_media_changed_1: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_10: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_11: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_12: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_13: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_14: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_15: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_16: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_17: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_18: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_19: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_2: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_20: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_21: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_3: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_4: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_5: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_6: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_7: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";

static __slate_asm_string_register_cdrom_8: [u8; 1] = *b"\0";

static __slate_asm_string_register_cdrom_9: [u8; 51] = *b"/home/takashi/c-corpus/linux/drivers/cdrom/cdrom.c\0";
