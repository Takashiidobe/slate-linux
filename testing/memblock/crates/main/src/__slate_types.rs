#[repr(C)]
#[derive(Clone, Copy)]
pub struct __SlateRecord_types_h_88 {
    pub counter: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct zone {
    pub managed_pages: __SlateRecord_types_h_88,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pglist_data {
    pub node_zones: [zone; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct memblock_region {
    pub base: u64,
    pub size: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct memblock_type {
    pub cnt: u64,
    pub max: u64,
    pub total_size: u64,
    pub regions: *mut memblock_region,
    pub name: *mut i8,
}

impl memblock_type {
    pub const ZERO: Self = Self {
        cnt: 0u64,
        max: 0u64,
        total_size: 0u64,
        regions: core::ptr::null_mut(),
        name: core::ptr::null_mut(),
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct memblock {
    pub bottom_up: bool,
    pub current_limit: u64,
    pub memory: memblock_type,
    pub reserved: memblock_type,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct region {
    pub base: u64,
    pub size: u64,
}

impl region {
    pub const ZERO: Self = Self {
        base: 0u64,
        size: 0u64,
    };
}
