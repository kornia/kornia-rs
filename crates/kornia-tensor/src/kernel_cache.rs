//! Cache of compiled CUDA kernels with one entry per device.
//!
//! Hidden: for the launchers of kornia's own crates.

use std::sync::OnceLock;

use cudarc::driver::CudaContext;

/// The result of the only compilation on one device.
type Slot<T> = OnceLock<Result<T, String>>;

/// Why a [`KernelCache`] has no kernel for a device.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum KernelCacheError {
    /// The driver could not count the devices. Not kept: the next call tries again.
    #[error("{0}")]
    DeviceCount(String),
    /// The ordinal of the context is not one of the counted devices.
    #[error("CUDA device {0} not enumerated")]
    UnknownDevice(usize),
    /// The kernel could not be made on this device. Kept for the life of the process.
    #[error("{0}")]
    Init(String),
}

/// Compiled kernels (`T` is one kernel or a suite), one entry per device ordinal.
///
/// A CUDA function belongs to the context that loaded it, so a kernel compiled
/// for device 0 cannot launch on a stream of device 1. Any failed compilation is
/// kept too, for the life of the process. After the first call on a device a
/// lookup takes no lock.
///
/// Only one context per device is supported: the key is the ordinal, so a second
/// context of a device would get the kernel loaded in the first, invalid there.
pub struct KernelCache<T> {
    /// One slot per device, allocated by the first call: the number of devices
    /// is not known in a `const`.
    slots: OnceLock<Box<[Slot<T>]>>,
}

impl<T> KernelCache<T> {
    /// An empty cache, for a `static`.
    pub const fn new() -> Self {
        Self {
            slots: OnceLock::new(),
        }
    }

    /// The entry of `ctx`'s device, made by `init` on the first call there.
    ///
    /// `init` must load the kernel in `ctx` itself: the cache cannot check it, and
    /// a kernel of another context fails at launch. The reference borrows the
    /// cache, so it is `&'static` for a cache in a `static`.
    ///
    /// Concurrent first calls on one device wait for a single `init`.
    ///
    /// # Errors
    ///
    /// - [`KernelCacheError::Init`]: the error of `init`, again on every later
    ///   call for that device.
    /// - [`KernelCacheError::DeviceCount`]: the driver cannot count the devices.
    /// - [`KernelCacheError::UnknownDevice`]: the device of `ctx` is not among them.
    pub fn get_or_init(
        &self,
        ctx: &CudaContext,
        init: impl FnOnce() -> Result<T, String>,
    ) -> Result<&T, KernelCacheError> {
        let device_count = || {
            let n = CudaContext::device_count().map_err(|e| e.to_string())?;
            usize::try_from(n).map_err(|e| e.to_string())
        };
        self.get_or_init_at(ctx.ordinal(), device_count, init)
    }

    /// [`Self::get_or_init`] without a driver.
    fn get_or_init_at(
        &self,
        ordinal: usize,
        device_count: impl FnOnce() -> Result<usize, String>,
        init: impl FnOnce() -> Result<T, String>,
    ) -> Result<&T, KernelCacheError> {
        let slots = match self.slots.get() {
            Some(slots) => slots,
            None => {
                let n = device_count().map_err(KernelCacheError::DeviceCount)?;
                self.slots
                    .get_or_init(|| (0..n).map(|_| Slot::new()).collect())
            }
        };
        slots
            .get(ordinal)
            .ok_or(KernelCacheError::UnknownDevice(ordinal))?
            .get_or_init(init)
            .as_ref()
            .map_err(|e| KernelCacheError::Init(e.clone()))
    }
}

impl<T> Default for KernelCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

// No GPU needed: these pass the ordinal and the device count themselves.
#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn each_device_gets_one_entry() {
        let cache = KernelCache::new();
        let inits = Cell::new(0);
        let get = |ordinal| {
            let init = || {
                inits.set(inits.get() + 1);
                Ok(format!("kernel of device {ordinal}"))
            };
            cache.get_or_init_at(ordinal, || Ok(2), init).unwrap()
        };

        let (first, second) = (get(0), get(1));
        assert_eq!(first, "kernel of device 0");
        assert_eq!(second, "kernel of device 1");
        assert!(std::ptr::eq(first, get(0)));
        assert!(std::ptr::eq(second, get(1)));
        assert_eq!(inits.get(), 2);
    }

    #[test]
    fn failed_init_is_cached_for_its_device_only() {
        let cache = KernelCache::new();
        let error = Err(KernelCacheError::Init("no compiler".into()));
        let failed = cache.get_or_init_at(0, || Ok(2), || Err("no compiler".into()));
        assert_eq!(failed, error);

        let again = cache.get_or_init_at(0, || Ok(2), || Ok(1));
        assert_eq!(again, error);
        assert_eq!(cache.get_or_init_at(1, || Ok(2), || Ok(1)), Ok(&1));
    }

    #[test]
    fn failed_device_count_is_retried() {
        let cache = KernelCache::new();
        let failed = cache.get_or_init_at(0, || Err("no driver".into()), || Ok(1));
        assert_eq!(
            failed,
            Err(KernelCacheError::DeviceCount("no driver".into()))
        );
        assert_eq!(cache.get_or_init_at(0, || Ok(1), || Ok(1)), Ok(&1));
    }

    #[test]
    fn unknown_ordinal_is_an_error() {
        let cache = KernelCache::new();
        let unknown = cache.get_or_init_at(1, || Ok(1), || Ok(1));
        assert_eq!(unknown, Err(KernelCacheError::UnknownDevice(1)));
    }
}
