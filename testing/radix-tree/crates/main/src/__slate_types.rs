#[repr(C)]
#[derive(Clone, Copy)]
pub struct __pthread_internal_list {
    pub __prev: *mut __pthread_internal_list,
    pub __next: *mut __pthread_internal_list,
}

impl __pthread_internal_list {
    pub const ZERO: Self = Self {
        __prev: core::ptr::null_mut(),
        __next: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct __pthread_mutex_s {
    pub __lock: i32,
    pub __count: u32,
    pub __owner: i32,
    pub __nusers: u32,
    pub __kind: i32,
    pub __spins: i16,
    pub __glibc_reserved: i16,
    pub __list: __pthread_internal_list,
}

impl __pthread_mutex_s {
    pub const ZERO: Self = Self {
        __lock: 0i32,
        __count: 0u32,
        __owner: 0i32,
        __nusers: 0u32,
        __kind: 0i32,
        __spins: 0i16,
        __glibc_reserved: 0i16,
        __list: __pthread_internal_list::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union __SlateRecord_pthreadtypes_h_67 {
    pub __data: __pthread_mutex_s,
    pub __size: [i8; 40],
    pub __align: i64,
}

impl __SlateRecord_pthreadtypes_h_67 {
    pub const ZERO: Self = Self {
        __data: __pthread_mutex_s::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct cds_wfcq_node {
    pub next: *mut cds_wfcq_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rcu_head {
    pub next: cds_wfcq_node,
    pub func: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xarray {
    pub xa_lock: __SlateRecord_pthreadtypes_h_67,
    pub xa_flags: u32,
    pub xa_head: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct item {
    pub rcu_head: rcu_head,
    pub index: u64,
    pub order: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct list_head {
    pub next: *mut list_head,
    pub prev: *mut list_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct __SlateRecord_find_h_42 {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct list_lru {}

#[repr(C)]
#[derive(Clone, Copy)]
pub union __SlateRecord_xarray_h_1175 {
    pub private_list: list_head,
    pub rcu_head: rcu_head,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union __SlateRecord_xarray_h_1180 {
    pub tags: [[u64; 1]; 3],
    pub marks: [[u64; 1]; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct cds_list_head {
    pub next: *mut cds_list_head,
    pub prev: *mut cds_list_head,
}

#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub struct urcu_gp {
    pub ctr: u64,
    pub futex: i32,
}

#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub struct urcu_reader {
    pub ctr: u64,
    pub need_mb: i8,
    pub __slate_pad_2: [u8; 119],
    pub node: cds_list_head,
    pub tid: u64,
    pub __slate_bits_0: __slate_bits::__SlateBits14U0,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct kmem_cache {
    pub lock: __SlateRecord_pthreadtypes_h_67,
    pub size: u32,
    pub align: u32,
    pub sheaf_capacity: u32,
    pub nr_objs: i32,
    pub objs: *mut (),
    pub ctor: Option<unsafe extern "C-unwind" fn(*mut ())>,
    pub non_kernel_enabled: bool,
    pub non_kernel: u32,
    pub nr_allocated: u64,
    pub nr_tallocated: u64,
    pub exec_callback: bool,
    pub callback: Option<unsafe extern "C-unwind" fn(*mut ())>,
    pub private: *mut (),
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xa_limit {
    pub max: u32,
    pub min: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xa_node {
    pub shift: u8,
    pub offset: u8,
    pub count: u8,
    pub nr_values: u8,
    pub parent: *mut xa_node,
    pub array: *mut xarray,
    pub __slate_anon_6: __SlateRecord_xarray_h_1175,
    pub slots: [*mut (); 8],
    pub __slate_anon_8: __SlateRecord_xarray_h_1180,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xa_state {
    pub xa: *mut xarray,
    pub xa_index: u64,
    pub xa_shift: u8,
    pub xa_sibs: u8,
    pub xa_offset: u8,
    pub xa_pad: u8,
    pub xa_node: *mut xa_node,
    pub xa_alloc: *mut xa_node,
    pub xa_update: Option<unsafe extern "C-unwind" fn(*mut xa_node)>,
    pub xa_lru: *mut list_lru,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct radix_tree_preload {
    pub lock: __SlateRecord_find_h_42,
    pub nr: u32,
    pub nodes: *mut xa_node,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct radix_tree_iter {
    pub index: u64,
    pub next_index: u64,
    pub tags: u64,
    pub node: *mut xa_node,
}

impl radix_tree_iter {
    pub const ZERO: Self = Self {
        index: 0u64,
        next_index: 0u64,
        tags: 0u64,
        node: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct idr {
    pub idr_rt: xarray,
    pub idr_base: u32,
    pub idr_next: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct kmem_cache_args {
    pub align: u32,
    pub sheaf_capacity: u32,
    pub useroffset: u32,
    pub usersize: u32,
    pub freeptr_offset: u32,
    pub use_freeptr_offset: bool,
    pub ctor: Option<unsafe extern "C-unwind" fn(*mut ())>,
}

impl kmem_cache_args {
    pub const ZERO: Self = Self {
        align: 0u32,
        sheaf_capacity: 0u32,
        useroffset: 0u32,
        usersize: 0u32,
        freeptr_offset: 0u32,
        use_freeptr_offset: false,
        ctor: None,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ida {
    pub xa: xarray,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union __SlateRecord_pthreadtypes_h_32 {
    pub __size: [i8; 4],
    pub __align: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct slab_sheaf {
    pub __slate_anon_0: __SlateRecord_slab_h_127,
    pub cache: *mut kmem_cache,
    pub size: u32,
    pub node: i32,
    pub objects: [*mut (); 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union __SlateRecord_slab_h_127 {
    pub barn_list: list_head,
    pub capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct __SlateRecord_x86_h_50 {
    pub v: [i8; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct __SlateRecord_x86_h_51 {
    pub v: [i8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct __SlateRecord_x86_h_52 {
    pub v: [i8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct __SlateRecord_x86_h_53 {
    pub v: [i8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union __SlateRecord_pthreadtypes_h_108 {
    pub __size: [i8; 32],
    pub __align: i64,
}

pub mod __slate_bits {
    #[bitfields::bitfield(u8, c_names = true, new = false, from_into_bits = false, from_traits = false, default = false, debug = false, builder = false, bit_ops = false)]
    pub struct __SlateBits14U0 {
        #[bits(1)]
        pub registered: u32,
        #[bits(7, access = na)]
        pub __slate_pad_1: u8,
    }
}
