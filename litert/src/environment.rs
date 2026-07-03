//! LiteRT execution environment — the hardware context shared across models.
//!
//! Environment options code was largely inspired by https://github.com/google-ai-edge/LiteRT/blob/2be31bca23cd79e9c1b5f9f488c1dcaf160bec15/litert/rust/src/environment.rs#L24

use std::any::{Any, TypeId};
use std::ffi::CString;
use std::ptr::NonNull;

use litert_sys as sys;

use crate::{check, Result};

/// Options for environment Tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionTag {
    CompilerPluginLibraryDir,
    DispatchLibraryDir,
    ClDeviceId,
    ClPlatformId,
    ClContext,
    ClCommandQueue,
    EglContext,
    EglDisplay,
    WebGpuDevice,
    WebGpuQueue,
    MetalDevice,
    MetalCommandQueue,
}

impl OptionTag {
    fn to_c_enum(self) -> sys::LiteRtEnvOptionTag {
        match self {
            Self::CompilerPluginLibraryDir => sys::kLiteRtEnvOptionTagCompilerPluginLibraryDir,
            Self::DispatchLibraryDir => sys::kLiteRtEnvOptionTagDispatchLibraryDir,
            Self::ClDeviceId => sys::kLiteRtEnvOptionTagOpenClDeviceId,
            Self::ClPlatformId => sys::kLiteRtEnvOptionTagOpenClPlatformId,
            Self::ClContext => sys::kLiteRtEnvOptionTagOpenClContext,
            Self::ClCommandQueue => sys::kLiteRtEnvOptionTagOpenClCommandQueue,
            Self::EglContext => sys::kLiteRtEnvOptionTagEglContext,
            Self::EglDisplay => sys::kLiteRtEnvOptionTagEglDisplay,
            Self::WebGpuDevice => sys::kLiteRtEnvOptionTagWebGpuDevice,
            Self::WebGpuQueue => sys::kLiteRtEnvOptionTagWebGpuQueue,
            Self::MetalDevice => sys::kLiteRtEnvOptionTagMetalDevice,
            Self::MetalCommandQueue => sys::kLiteRtEnvOptionTagMetalCommandQueue,
        }
    }
}

#[derive(Default)]
pub struct EnvironmentBuilder {
    options: Vec<sys::LiteRtEnvOption>,
    cstring_storage: Vec<CString>,
}

impl EnvironmentBuilder {
    pub fn new() -> Self {
        Self {
            options: Vec::new(),
            cstring_storage: Vec::new(),
        }
    }

    pub fn add_option<T: 'static>(mut self, tag: OptionTag, value: T) -> Result<Self> {
        let val = build_lite_rt_any(&mut self.cstring_storage, value)?;
        self.options.push(sys::LiteRtEnvOption {
            tag: tag.to_c_enum(),
            value: val,
        });
        Ok(self)
    }

    pub fn build(self) -> Result<Environment> {
        Environment::from_builder(self)
    }

    pub fn build_default() -> Result<Environment> {
        Environment::from_builder(Self::default())
    }
}

fn build_lite_rt_any<T: 'static>(
    cstring_storage: &mut Vec<CString>,
    value: T,
) -> Result<sys::LiteRtAny> {
    let type_id = TypeId::of::<T>();
    let any_value: &dyn Any = &value;

    if type_id == TypeId::of::<bool>() {
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeBool,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                bool_value: *any_value.downcast_ref::<bool>().unwrap(),
            },
        })
    } else if type_id == TypeId::of::<i32>() {
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeInt,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                int_value: *any_value.downcast_ref::<i32>().unwrap() as i64,
            },
        })
    } else if type_id == TypeId::of::<i64>() {
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeInt,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                int_value: *any_value.downcast_ref::<i64>().unwrap(),
            },
        })
    } else if type_id == TypeId::of::<f32>() {
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeReal,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                real_value: *any_value.downcast_ref::<f32>().unwrap() as f64,
            },
        })
    } else if type_id == TypeId::of::<f64>() {
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeReal,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 {
                real_value: *any_value.downcast_ref::<f64>().unwrap(),
            },
        })
    } else if type_id == TypeId::of::<&str>() {
        let str_value = *any_value.downcast_ref::<&str>().unwrap();
        let cstr = CString::new(str_value).expect("string contains a null byte");
        let ptr = cstr.as_ptr();
        cstring_storage.push(cstr);
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeString,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 { str_value: ptr },
        })
    } else if type_id == TypeId::of::<String>() {
        let str_value = any_value.downcast_ref::<String>().unwrap();
        let cstr = CString::new(str_value.as_str()).expect("string contains a null byte");
        let ptr = cstr.as_ptr();
        cstring_storage.push(cstr);
        Ok(sys::LiteRtAny {
            type_: sys::kLiteRtAnyTypeString,
            __bindgen_anon_1: sys::LiteRtAny__bindgen_ty_1 { str_value: ptr },
        })
    } else {
        Err(crate::Error::Status {
            code: sys::kLiteRtStatusErrorInvalidArgument,
            message: format!("unsupported option value type: {:?}", TypeId::of::<T>()),
        })
    }
}

/// Holds the hardware context (device handles, caches, delegates).
///
/// One [`Environment`] is typically created at application startup and shared
/// across every [`CompiledModel`](crate::CompiledModel). It is internally
/// reference-counted by LiteRT; cloning the [`std::sync::Arc`] is cheap.
pub struct Environment {
    ptr: NonNull<sys::LiteRtEnvironmentT>,
    // If a LiteRtEnvOption has a string value, we need to store the CString in a separate vector
    // and keep it alive until the environment is destroyed.
    #[allow(dead_code)]
    cstring_storage: Vec<CString>,
}

impl std::fmt::Debug for Environment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Environment")
            .field("ptr", &self.ptr.as_ptr())
            .finish()
    }
}

impl Environment {
    /// Creates a new environment with default (empty) options. Enough for CPU
    /// and the default GPU/Metal backends on desktop.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Status`](crate::Error::Status) if LiteRT reports an
    /// initialisation failure.
    pub fn new() -> Result<Self> {
        EnvironmentBuilder::build_default()
    }

    fn from_builder(builder: EnvironmentBuilder) -> Result<Self> {
        let mut raw: sys::LiteRtEnvironment = std::ptr::null_mut();
        check(unsafe {
            sys::LiteRtCreateEnvironment(
                builder.options.len() as _,
                builder.options.as_ptr(),
                &mut raw,
            )
        })?;
        let ptr = NonNull::new(raw).ok_or(crate::Error::NullPointer)?;
        Ok(Self {
            ptr,
            cstring_storage: builder.cstring_storage,
        })
    }

    pub(crate) fn as_raw(&self) -> sys::LiteRtEnvironment {
        self.ptr.as_ptr()
    }
}

impl Drop for Environment {
    fn drop(&mut self) {
        unsafe { sys::LiteRtDestroyEnvironment(self.ptr.as_ptr()) }
    }
}

// Safety: the environment is an opaque refcounted context safe for concurrent
// read access across threads. Destructive operations (`Drop`) require unique
// ownership, which Rust's borrow checker enforces.
unsafe impl Send for Environment {}
unsafe impl Sync for Environment {}
