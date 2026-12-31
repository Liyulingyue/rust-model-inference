//! `VK_KHR_cooperative_matrix`: the parts of the extension the Vulkan headers
//! this crate builds against do not carry.
//!
//! The extension postdates the headers, so its feature structure, its
//! per-shape properties and the query that returns them are spelled out
//! here. The shapes the device supports decide which matrix multiply a
//! shader can use at all, so the query is the first thing to ask a device:
//! a cooperative matrix of a shape the device does not have no way to
//! emulate, and the shader would not even build.
//!
//! The extension is never promoted to core, so the name has to be requested
//! whenever the feature is enabled.

use ash::vk;

/// The device extension that carries the feature.
pub(crate) const EXTENSION_NAME: &std::ffi::CStr = c"VK_KHR_cooperative_matrix";

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR`.
const FEATURES_STRUCTURE_TYPE: i32 = 1000506000;

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR`.
const PROPERTIES_STRUCTURE_TYPE: i32 = 1000506002;

/// `VK_COMPONENT_TYPE_FLOAT16_KHR`.
pub(crate) const COMPONENT_FLOAT16: u32 = 0;

/// `VK_COMPONENT_TYPE_FLOAT32_KHR`.
pub(crate) const COMPONENT_FLOAT32: u32 = 1;

/// `VK_SCOPE_SUBGROUP_KHR`.
pub(crate) const SCOPE_SUBGROUP: u32 = 3;

/// `VkPhysicalDeviceCooperativeMatrixFeaturesKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Features {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::os::raw::c_void,
    /// The device can run cooperative matrix instructions.
    pub(crate) cooperative_matrix: vk::Bool32,
    /// The device can read a cooperative matrix out of a buffer that another
    /// invocation is writing at the same time.
    pub(crate) cooperative_matrix_robust_buffer_access: vk::Bool32,
}

impl Features {
    pub(crate) fn new() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(FEATURES_STRUCTURE_TYPE),
            p_next: std::ptr::null_mut(),
            cooperative_matrix: vk::FALSE,
            cooperative_matrix_robust_buffer_access: vk::FALSE,
        }
    }
}

// The structure extends the feature chain of `VkPhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Features {}

/// `VkCooperativeMatrixPropertiesKHR`: one shape the device can multiply.
///
/// The shape is an M by N by K multiply of the matrices A, B and C, with the
/// component types named here. A device reports one entry per combination it
/// supports, so the list is the device's answer to "which matrix multiply
/// can this shader use".
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::os::raw::c_void,
    pub(crate) m_size: u32,
    pub(crate) n_size: u32,
    pub(crate) k_size: u32,
    pub(crate) a_type: u32,
    pub(crate) b_type: u32,
    pub(crate) c_type: u32,
    pub(crate) result_type: u32,
    pub(crate) saturating_accumulation: vk::Bool32,
    pub(crate) scope: u32,
}

impl Shape {
    fn new() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(PROPERTIES_STRUCTURE_TYPE),
            p_next: std::ptr::null_mut(),
            m_size: 0,
            n_size: 0,
            k_size: 0,
            a_type: 0,
            b_type: 0,
            c_type: 0,
            result_type: 0,
            saturating_accumulation: vk::FALSE,
            scope: 0,
        }
    }
}

/// `PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`.
pub(crate) type ShapeQuery = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut Shape,
) -> vk::Result;

/// Load the query for the device's shapes.
///
/// The loader exports it only when the instance knows the extension, so the
/// lookup can come back empty.
pub(crate) unsafe fn load_shape_query(
    entry: &ash::Entry,
    instance: vk::Instance,
) -> Option<ShapeQuery> {
    let name = std::ffi::CString::new("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR").ok()?;
    let raw = entry.get_instance_proc_addr(instance, name.as_ptr());
    if raw.is_none() {
        return None;
    }
    Some(std::mem::transmute(raw))
}

/// Ask the device which shapes it can multiply.
///
/// The query has two rounds: the first counts the entries, the second fills
/// them. A device that grows the list between the two rounds answers
/// `VK_INCOMPLETE`, and the answer is asked again until it is complete.
pub(crate) unsafe fn query_shapes(
    physical_device: vk::PhysicalDevice,
    query: ShapeQuery,
) -> Vec<Shape> {
    let mut count = 0u32;
    if query(physical_device, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS {
        return Vec::new();
    }
    let mut shapes = vec![Shape::new(); count as usize];
    if shapes.is_empty() {
        return shapes;
    }
    let mut filled = count;
    let mut attempt = 0;
    loop {
        let result = query(physical_device, &mut filled, shapes.as_mut_ptr());
        if result == vk::Result::SUCCESS {
            break;
        }
        if result != vk::Result::INCOMPLETE || attempt >= 4 {
            return Vec::new();
        }
        // The device has more shapes than it said: ask for the new count and
        // try again.
        let mut wanted = 0u32;
        if query(physical_device, &mut wanted, std::ptr::null_mut()) != vk::Result::SUCCESS {
            return Vec::new();
        }
        shapes.resize(wanted as usize, Shape::new());
        filled = wanted;
        attempt += 1;
    }
    shapes.truncate(filled as usize);
    shapes
}

/// The name of a component type, for the diagnostics.
pub(crate) fn component_name(component: u32) -> &'static str {
    match component {
        COMPONENT_FLOAT16 => "f16",
        COMPONENT_FLOAT32 => "f32",
        2 => "f64",
        3 => "s8",
        4 => "s16",
        5 => "s32",
        6 => "s64",
        7 => "u8",
        8 => "u16",
        9 => "u32",
        10 => "u64",
        _ => "other",
    }
}

/// The name of a scope, for the diagnostics.
pub(crate) fn scope_name(scope: u32) -> &'static str {
    match scope {
        1 => "device",
        2 => "workgroup",
        SCOPE_SUBGROUP => "subgroup",
        5 => "queue",
        _ => "other",
    }
}
