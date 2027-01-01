use crate::error::ImageError;
use alloc::{sync::Arc, vec, vec::Vec};
use core::any::Any;
use kornia_tensor::{host_alloc, AllocHandle, Tensor, Tensor2, Tensor3};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Image size in pixels
///
/// A struct to represent the size of an image in pixels.
///
/// # Examples
///
/// ```
/// use kornia_image::ImageSize;
///
/// let image_size = ImageSize {
///   width: 10,
///   height: 20,
/// };
///
/// assert_eq!(image_size.width, 10);
/// assert_eq!(image_size.height, 20);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSize {
    /// Width of the image in pixels
    pub width: usize,
    /// Height of the image in pixels
    pub height: usize,
}

/// Pixel data type stored in an image buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Unsigned 8-bit integer pixels.
    U8,
    /// Unsigned 16-bit integer pixels.
    U16,
    /// 32-bit floating point pixels.
    F32,
}

impl PixelFormat {
    /// Returns the size in bytes of a single element for this pixel format.
    ///
    /// - [`PixelFormat::U8`] → 1
    /// - [`PixelFormat::U16`] → 2
    /// - [`PixelFormat::F32`] → 4
    pub const fn element_size(self) -> usize {
        match self {
            PixelFormat::U8 => 1,
            PixelFormat::U16 => 2,
            PixelFormat::F32 => 4,
        }
    }
}

/// Interpolation mode for the image operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolationMode {
    /// Bilinear interpolation
    Bilinear,
    /// Nearest neighbor interpolation
    Nearest,
    /// Lanczos interpolation
    Lanczos,
    /// Bicubic interpolation
    Bicubic,
}

/// Image layout metadata (size, channels, pixel format).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    /// Image size in pixels.
    pub image_size: ImageSize,
    /// Number of channels per pixel.
    pub channels: u8,
    /// Pixel data format.
    pub pixel_format: PixelFormat,
}

impl ImageLayout {
    /// Create a new image layout descriptor.
    pub fn new(image_size: ImageSize, channels: u8, pixel_format: PixelFormat) -> Self {
        Self {
            image_size,
            channels,
            pixel_format,
        }
    }
}

impl core::fmt::Display for ImageSize {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(
            f,
            "ImageSize {{ width: {}, height: {} }}",
            self.width, self.height
        )
    }
}

impl From<[usize; 2]> for ImageSize {
    fn from(size: [usize; 2]) -> Self {
        ImageSize {
            width: size[0],
            height: size[1],
        }
    }
}

impl From<ImageSize> for [u32; 2] {
    fn from(size: ImageSize) -> Self {
        [size.width as u32, size.height as u32]
    }
}

impl ImageSize {
    /// Converts (y, x) coordinates to a flat index (row-major order).
    #[inline]
    pub fn index(&self, y: usize, x: usize) -> usize {
        y * self.width + x
    }

    /// Converts a flat index to (y, x) coordinates (row-major order).
    #[inline]
    pub fn coords(&self, idx: usize) -> (usize, usize) {
        let y = idx / self.width;
        let x = idx % self.width;
        (y, x)
    }

    /// Computes the number of elements `height * width * channels` of an image
    /// of this size, checking for overflow.
    ///
    /// # Arguments
    ///
    /// * `channels` - Number of channels (or elements) per pixel.
    ///
    /// # Returns
    ///
    /// The total number of elements, or `0` if any dimension is zero.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidImageShape`] wrapping
    /// [`kornia_tensor::TensorError::ShapeOverflow`] if the product overflows `usize`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_image::ImageSize;
    ///
    /// let size = ImageSize { width: 4, height: 2 };
    /// assert_eq!(size.checked_len(3).unwrap(), 24);
    ///
    /// let huge = ImageSize { width: usize::MAX, height: 2 };
    /// assert!(huge.checked_len(1).is_err());
    /// ```
    pub fn checked_len(&self, channels: usize) -> Result<usize, ImageError> {
        Ok(kornia_tensor::tensor::checked_numel(&[
            self.height,
            self.width,
            channels,
        ])?)
    }
}

/// Maps `src` element-wise into a new vector in parallel (serially without the
/// `rayon` feature), stopping at the first error.
///
/// The output is pre-sized and zipped with the input, so rayon splits both sides by
/// index and writes in place. (Collecting a `Result<Vec<_>, _>` from a parallel
/// iterator is not indexed: it goes through a linked list of chunks plus a final copy.)
fn par_map_try<T, U, F>(src: &[T], f: F) -> Result<Vec<U>, ImageError>
where
    T: Copy + Sync,
    U: num_traits::NumCast + Copy + Send,
    F: Fn(T) -> Result<U, ImageError> + Sync,
{
    let zero = U::from(0u8).ok_or(ImageError::CastError)?;
    let mut dst = vec![zero; src.len()];
    #[cfg(feature = "rayon")]
    src.par_iter()
        .zip(dst.par_iter_mut())
        .try_for_each(|(&x, d)| f(x).map(|v| *d = v))?;
    #[cfg(not(feature = "rayon"))]
    src.iter()
        .zip(dst.iter_mut())
        .try_for_each(|(&x, d)| f(x).map(|v| *d = v))?;
    Ok(dst)
}

#[derive(Clone)]
/// Represents an image with pixel data.
///
/// The image is represented as a 3D Tensor with shape (H, W, C), where H is the height of the image,
pub struct Image<T, const C: usize>(pub Tensor3<T>);

/// helper to deference the inner tensor
impl<T, const C: usize> core::ops::Deref for Image<T, C> {
    type Target = Tensor3<T>;

    // Define the deref method to return a reference to the inner Tensor3<T>.
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// helper to deference the inner tensor
impl<T, const C: usize> core::ops::DerefMut for Image<T, C> {
    // Define the deref_mut method to return a mutable reference to the inner Tensor3<T>.
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T, const C: usize> Image<T, C> {
    /// Create a new image from pixel data.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the image in pixels.
    /// * `data` - The pixel data of the image.
    ///
    /// # Returns
    ///
    /// A new image with the given pixel data.
    ///
    /// # Errors
    ///
    /// If the length of the pixel data does not match the image size, an error is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use kornia_image::{Image, ImageSize};
    ///
    /// let image = Image::<u8, 3>::new(
    ///    ImageSize {
    ///       width: 10,
    ///      height: 20,
    ///  },
    /// vec![0u8; 10 * 20 * 3],
    /// ).unwrap();
    ///
    /// assert_eq!(image.size().width, 10);
    /// assert_eq!(image.size().height, 20);
    /// assert_eq!(image.num_channels(), 3);
    /// ```
    pub fn new(size: ImageSize, data: Vec<T>) -> Result<Self, ImageError> {
        Self::new_in(size, data, host_alloc())
    }

    /// Like [`new`](Self::new) but with an explicit allocator handle.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the image in pixels.
    /// * `data` - The pixel data of the image.
    /// * `alloc` - The allocator handle to associate with the image.
    ///
    /// # Returns
    ///
    /// A new image with the given pixel data.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidImageShape`] if `width * height * C` overflows, or
    /// [`ImageError::InvalidChannelShape`] if it does not match `data.len()`.
    pub fn new_in(size: ImageSize, data: Vec<T>, alloc: AllocHandle) -> Result<Self, ImageError> {
        // check if the data length matches the image size
        let expected = size.checked_len(C)?;
        if data.len() != expected {
            return Err(ImageError::InvalidChannelShape(data.len(), expected));
        }

        // allocate the image data
        Ok(Self(Tensor3::from_shape_vec_in(
            [size.height, size.width, C],
            data,
            alloc,
        )?))
    }

    /// Create a new image with the given size and default pixel data.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the image in pixels.
    /// * `val` - The default value of the pixel data.
    ///
    /// # Returns
    ///
    /// A new image with the given size and default pixel data.
    ///
    /// # Errors
    ///
    /// If the length of the pixel data does not match the image size, an error is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use kornia_image::{Image, ImageSize};
    ///
    /// let image = Image::<u8, 3>::from_size_val(
    ///   ImageSize {
    ///     width: 10,
    ///    height: 20,
    /// }, 0u8).unwrap();
    ///
    /// assert_eq!(image.size().width, 10);
    /// assert_eq!(image.size().height, 20);
    /// assert_eq!(image.num_channels(), 3);
    /// ```
    pub fn from_size_val(size: ImageSize, val: T) -> Result<Self, ImageError>
    where
        T: Clone,
    {
        Self::from_size_val_in(size, val, host_alloc())
    }

    /// Like [`from_size_val`](Self::from_size_val) but with an explicit allocator handle.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the image in pixels.
    /// * `val` - The default value of the pixel data.
    /// * `alloc` - The allocator handle to associate with the image.
    ///
    /// # Returns
    ///
    /// A new image with the given size and default pixel data.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidImageShape`] if `width * height * C` overflows.
    pub fn from_size_val_in(size: ImageSize, val: T, alloc: AllocHandle) -> Result<Self, ImageError>
    where
        T: Clone,
    {
        let data = vec![val; size.checked_len(C)?];
        let image = Image::new_in(size, data, alloc)?;

        Ok(image)
    }

    /// Create a new image from raw parts.
    ///
    /// The image does not own the memory.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the image in pixels.
    /// * `data` - A pointer to the pixel data.
    /// * `len` - The length of the pixel buffer in **bytes** (not elements); it must be
    ///   exactly `width * height * C * size_of::<T>()`.
    /// * `alloc` - The allocator handle to associate with the image.
    ///
    /// # Returns
    ///
    /// A new image created from the given size and pixel data.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidImageShape`] if `data` is null, the size
    /// computation overflows, or `len` is smaller than the image needs, and
    /// [`ImageError::InvalidChannelShape`] if `len` is larger than the image needs.
    ///
    /// # Safety
    ///
    /// `data` must be non-null, aligned for `T`, and valid for reads and writes of
    /// `len` bytes for the whole lifetime of the image (the image does not keep the
    /// memory alive). The caller must also prevent conflicting access through
    /// other aliases while the image is alive.
    pub unsafe fn from_raw_parts(
        size: ImageSize,
        data: *const T,
        len: usize,
        alloc: AllocHandle,
    ) -> Result<Self, ImageError>
    where
        T: Clone,
    {
        // SAFETY: the caller guarantees alignment and exclusive access to the
        // `len` bytes for the lifetime of the returned image.
        let tensor =
            unsafe { Tensor::from_raw_parts([size.height, size.width, C], data, len, alloc) }?;
        tensor.try_into()
    }

    /// Create a new image from a slice of pixel data.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the image in pixels.
    /// * `data` - A slice containing the pixel data.
    ///
    /// # Returns
    ///
    /// A new image created from the given size and pixel data.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of the data slice doesn't match the image dimensions,
    /// or if there's an issue creating the tensor or image.
    pub fn from_size_slice(size: ImageSize, data: &[T]) -> Result<Self, ImageError>
    where
        T: Clone,
    {
        Self::from_size_slice_in(size, data, host_alloc())
    }

    /// Like [`from_size_slice`](Self::from_size_slice) but with an explicit allocator handle.
    pub fn from_size_slice_in(
        size: ImageSize,
        data: &[T],
        alloc: AllocHandle,
    ) -> Result<Self, ImageError>
    where
        T: Clone,
    {
        Image::new_in(size, data.to_vec(), alloc)
    }

    /// Wrap a foreign buffer without copying, specifying its memory domain, specifying its memory domain.
    /// `keepalive` must own whatever keeps `data` valid.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the Image.
    /// * `data` - A pointer to the data of the Image.
    /// * `domain` - The memory domain (Host or Device) where the data resides.
    /// * `keepalive` - A thread safe pointer to the buffer.
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and aligned for `T`.
    /// - `data` must be valid for `size.width * size.height * C` elements of `T`
    /// - `domain` must correctly describe where `data` lives.
    /// - the memory must stay valid for as long as `keepalive` is alive
    pub unsafe fn from_borrowed(
        size: ImageSize,
        data: *const T,
        domain: kornia_tensor::resource::MemoryDomain,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, ImageError> {
        let len = size.checked_len(C)?;

        // SAFETY: the caller guarantees that the buffer holds `len` elements in
        // `domain` and stays valid for the lifetime of `keepalive`.
        let tensor = unsafe {
            Tensor3::from_borrowed([size.height, size.width, C], data, len, domain, keepalive)
        }?;

        Ok(Self(tensor))
    }

    /// Wrap a foreign buffer without copying and ensures Read-only access, specifying its memory domain.
    /// `keepalive` must own whatever keeps `data` valid.
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the Image.
    /// * `data` - A pointer to the data of the Image.
    /// * `domain` - The memory domain (Host or Device) where the data resides.
    /// * `keepalive` - A thread safe pointer to the buffer.
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and aligned for `T`.
    /// - `data` must be valid for `size.width * size.height * C` elements of `T`
    /// - `domain` must correctly describe where `data` lives.
    /// - the memory must stay valid for as long as `keepalive` is alive
    pub unsafe fn from_borrowed_readonly(
        size: ImageSize,
        data: *const T,
        domain: kornia_tensor::resource::MemoryDomain,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, ImageError> {
        let len = size.checked_len(C)?;

        // SAFETY: the caller guarantees that `len` elements in `domain` remain
        // readable for the lifetime of `keepalive`.
        let tensor = unsafe {
            Tensor3::from_borrowed_readonly(
                [size.height, size.width, C],
                data,
                len,
                domain,
                keepalive,
            )
        }?;

        Ok(Self(tensor))
    }

    /// Wrap a foreign host buffer without copying. `keepalive` must own whatever
    /// keeps `data` valid (mmap, GstBuffer, refcounted driver frame, ...).
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the Image.
    /// * `data` - A pointer to the data of the Image.
    /// * `keepalive` - A thread safe pointer to the host buffer.
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and aligned for `T`.
    /// - `data` must be valid for `size.width * size.height * C` elements of `T`
    /// - the memory must stay valid for as long as `keepalive` is alive
    pub unsafe fn from_borrowed_host(
        size: ImageSize,
        data: *const T,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, ImageError> {
        // SAFETY: the caller supplies a host buffer valid for the full image
        // and we forward its size, pointer, and keepalive together.
        unsafe {
            Self::from_borrowed(
                size,
                data,
                kornia_tensor::resource::MemoryDomain::Host,
                keepalive,
            )
        }
    }

    /// Wrap a foreign host buffer without copying and ensures Read-only access. `keepalive` must own whatever
    /// keeps `data` valid (mmap, GstBuffer, refcounted driver frame, ...).
    ///
    /// # Arguments
    ///
    /// * `size` - The size of the Image.
    /// * `data` - A pointer to the data of the Image.
    /// * `keepalive` - A thread safe pointer to the host buffer.
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and aligned for `T`.
    /// - `data` must be valid for `size.width * size.height * C` elements of `T`
    /// - the memory must stay valid for as long as `keepalive` is alive
    pub unsafe fn from_borrowed_host_readonly(
        size: ImageSize,
        data: *const T,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, ImageError> {
        // SAFETY: the caller supplies a host buffer valid for the full image
        // and we forward its size, pointer, and keepalive together.
        unsafe {
            Self::from_borrowed_readonly(
                size,
                data,
                kornia_tensor::resource::MemoryDomain::Host,
                keepalive,
            )
        }
    }

    /// Map the pixel data of the image to a different type.
    ///
    /// # Arguments
    ///
    /// * `f` - A function that takes a pixel value and returns a new pixel value.
    ///
    /// # Returns
    ///
    /// A new image with the pixel data mapped to the new type.
    pub fn map<U>(&self, f: impl Fn(&T) -> U) -> Result<Image<U, C>, ImageError> {
        let data = self.as_slice().iter().map(f).collect::<Vec<U>>();
        let alloc = self.storage.alloc();
        Image::<U, C>::new_in(self.size(), data, alloc.clone())
    }

    /// Cast the pixel data of the image to a different type.
    ///
    /// Each pixel value is converted using [`num_traits::NumCast`], which supports
    /// lossy casts (e.g. `f32` → `u8` via truncation). If any value cannot be
    /// represented in the target type, the entire operation returns
    /// [`ImageError::CastError`].
    ///
    /// The output image has the same shape (height × width × channels) as the
    /// source image and uses the same allocator.
    ///
    /// # Returns
    ///
    /// A new image with the pixel data cast to the target type `U`.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::CastError`] if any pixel value cannot be represented
    /// as type `U` (e.g. `f32::MAX` cast to `u8`).
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_image::{Image, ImageSize};
    ///
    /// let image_u8 = Image::<u8, 3>::new(
    ///     ImageSize { width: 2, height: 1 },
    ///     vec![0u8, 128, 255, 10, 20, 30],
    /// ).unwrap();
    ///
    /// let image_f32 = image_u8.cast::<f32>().unwrap();
    /// assert_eq!(image_f32.as_slice()[2], 255.0f32);
    /// ```
    pub fn cast<U>(&self) -> Result<Image<U, C>, ImageError>
    where
        U: num_traits::NumCast + Copy,
        T: num_traits::NumCast + Copy,
    {
        let data = self
            .as_slice()
            .iter()
            .map(|&x| U::from(x).ok_or(ImageError::CastError))
            .collect::<Result<Vec<U>, ImageError>>()?;

        let alloc = self.storage.alloc().clone();
        let tensor = Tensor3::from_shape_vec_in(self.0.shape, data, alloc)?;
        Ok(Image(tensor))
    }

    /// Get a channel of the image.
    /// # Arguments
    ///
    /// * `channel` - The channel to get.
    ///
    /// # Returns
    ///
    /// A new image with the given channel.
    ///
    /// # Errors
    ///
    /// If the channel index is out of bounds, an error is returned.
    pub fn channel(&self, channel: usize) -> Result<Image<T, 1>, ImageError>
    where
        T: Clone,
    {
        if channel >= C {
            return Err(ImageError::ChannelIndexOutOfBounds(channel, C));
        }

        let channel_data = self
            .as_slice()
            .iter()
            .skip(channel)
            .step_by(C)
            .cloned()
            .collect();

        let alloc = self.storage.alloc();

        Image::new_in(self.size(), channel_data, alloc.clone())
    }

    /// Split the image into its channels.
    ///
    /// # Returns
    ///
    /// A vector of images, each containing one channel of the original image.
    ///
    /// # Examples
    ///
    /// ```
    /// use kornia_image::{Image, ImageSize};
    ///
    /// let image = Image::<f32, 2>::from_size_val(
    ///   ImageSize {
    ///    width: 10,
    ///   height: 20,
    /// },
    /// 0.0f32).unwrap();
    ///
    /// let channels = image.split_channels().unwrap();
    /// assert_eq!(channels.len(), 2);
    /// ```
    pub fn split_channels(&self) -> Result<Vec<Image<T, 1>>, ImageError>
    where
        T: Copy,
    {
        let mut channels = Vec::with_capacity(C);

        for i in 0..C {
            channels.push(self.channel(i)?);
        }

        Ok(channels)
    }

    /// Returns `true` if the image borrows read-only memory.
    ///
    /// Such an image can be an operation's source, but not its destination.
    /// Clone it to get a writable image.
    pub fn is_readonly(&self) -> bool {
        self.storage.is_readonly()
    }

    /// Get the size of the image in pixels.
    pub fn size(&self) -> ImageSize {
        ImageSize {
            width: self.shape[1],
            height: self.shape[0],
        }
    }

    /// Get the number of columns of the image.
    pub fn cols(&self) -> usize {
        self.shape[1]
    }

    /// Get the number of rows of the image.
    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    /// Get the width of the image in pixels.
    pub fn width(&self) -> usize {
        self.cols()
    }

    /// Get the height of the image in pixels.
    pub fn height(&self) -> usize {
        self.rows()
    }

    /// Get the number of channels in the image.
    pub fn num_channels(&self) -> usize {
        C
    }

    /// Cast the pixel data to a different type and scale it.
    ///
    /// # Arguments
    ///
    /// * `scale` - The scale to multiply the pixel data with.
    ///
    /// # Returns
    ///
    /// A new image with the pixel data cast to the new type and scaled.
    ///
    /// # Errors
    ///
    /// If the pixel data cannot be cast to the new type, an error is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use kornia_image::{Image, ImageSize};
    ///
    /// let data = vec![0u8, 0, 255, 0, 0, 255];
    ///
    /// let image_u8 = Image::<u8, 3>::new(
    /// ImageSize {
    ///   height: 2,
    ///   width: 1,
    /// },
    /// data,
    /// ).unwrap();
    ///
    /// let image_f32 = image_u8.cast_and_scale::<f32>(1. / 255.0).unwrap();
    ///
    /// assert_eq!(image_f32.get([1, 0, 2]), Some(&1.0f32));
    /// ```
    pub fn cast_and_scale<U>(self, scale: U) -> Result<Image<U, C>, ImageError>
    where
        U: num_traits::NumCast + core::ops::Mul<Output = U> + Clone + Copy + Send + Sync,
        T: num_traits::NumCast + Clone + Copy + Send + Sync,
    {
        let casted_data = par_map_try(self.as_slice(), |x| {
            U::from(x).map(|xu| xu * scale).ok_or(ImageError::CastError)
        })?;

        let alloc = self.storage.alloc();
        Image::new_in(self.size(), casted_data, alloc.clone())
    }

    /// Cast the pixel data to a different type and scale it.
    ///
    /// # Arguments
    ///
    /// * `scale` - The scale to multiply the pixel data with.
    ///
    /// # Returns
    ///
    /// A new image with the pixel data cast to the new type and scaled.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::CastError`] if a scaled value cannot be represented as `U`.
    pub fn scale_and_cast<U>(&self, scale: T) -> Result<Image<U, C>, ImageError>
    where
        U: num_traits::NumCast + Clone + Copy + Send + Sync,
        T: num_traits::NumCast + core::ops::Mul<Output = T> + Clone + Copy + Send + Sync,
    {
        let casted_data = par_map_try(self.as_slice(), |x| {
            U::from(x * scale).ok_or(ImageError::CastError)
        })?;

        let alloc = self.storage.alloc();
        Image::new_in(self.size(), casted_data, alloc.clone())
    }

    /// Get the pixel data of the image.
    ///
    /// NOTE: this is method is for convenience and not optimized for performance.
    /// We recommend using iterators over the data slice.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinate of the pixel.
    /// * `y` - The y-coordinate of the pixel.
    /// * `ch` - The channel index of the pixel.
    ///
    /// # Returns
    ///
    /// The pixel value at the given coordinates.
    pub fn get_pixel(&self, x: usize, y: usize, ch: usize) -> Result<&T, ImageError> {
        if x >= self.width() || y >= self.height() {
            return Err(ImageError::PixelIndexOutOfBounds(
                x,
                y,
                self.width(),
                self.height(),
            ));
        }

        if ch >= C {
            return Err(ImageError::ChannelIndexOutOfBounds(ch, C));
        }

        let val = match self.get([y, x, ch]) {
            Some(v) => v,
            None => return Err(ImageError::ImageDataNotContiguous),
        };

        Ok(val)
    }

    /// Set the pixel value at the given coordinates.
    ///
    /// NOTE: this is method is for convenience and not optimized for performance.
    /// We recommend creating a mutable slice and operating on it directly.
    ///
    /// # Arguments
    ///
    /// * `x` - The x-coordinate of the pixel.
    /// * `y` - The y-coordinate of the pixel.
    /// * `ch` - The channel index of the pixel.
    /// * `val` - The value to set the pixel to.
    ///
    /// # Returns
    ///
    /// The pixel value at the given coordinates.
    pub fn set_pixel(&mut self, x: usize, y: usize, ch: usize, val: T) -> Result<(), ImageError> {
        if x >= self.width() || y >= self.height() {
            return Err(ImageError::PixelIndexOutOfBounds(
                x,
                y,
                self.width(),
                self.height(),
            ));
        }

        if ch >= C {
            return Err(ImageError::ChannelIndexOutOfBounds(ch, C));
        }

        let idx = y * self.width() * C + x * C + ch;
        self.as_slice_mut()[idx] = val;

        Ok(())
    }

    /// Convert the image to a vector.
    pub fn into_vec(self) -> Vec<T> {
        self.0.into_vec()
    }

    /// Get a copy of the image data as a vector.
    pub fn to_vec(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.as_slice().to_vec()
    }
}

/// helper to convert a single-channel tensor to a kornia image with try into
impl<T> TryFrom<Tensor2<T>> for Image<T, 1> {
    type Error = ImageError;

    fn try_from(value: Tensor2<T>) -> Result<Self, Self::Error> {
        let alloc = value.storage.alloc().clone();
        let size = ImageSize {
            width: value.shape[1],
            height: value.shape[0],
        };
        Self::new_in(size, value.storage.into_vec(), alloc)
    }
}

/// helper to convert an multi channel tensor to a kornia image with try into
///
/// Image code assumes a dense row-major `(H, W, C)` buffer whose storage holds
/// exactly `H * W * C` elements, so the tensor is validated accordingly.
impl<T, const C: usize> TryFrom<Tensor3<T>> for Image<T, C> {
    type Error = ImageError;

    fn try_from(value: Tensor3<T>) -> Result<Self, Self::Error> {
        if value.shape[2] != C {
            return Err(ImageError::InvalidChannelShape(value.shape[2], C));
        }
        let expected = kornia_tensor::tensor::checked_numel(&value.shape)?;
        if value.numel() != expected {
            return Err(ImageError::InvalidChannelShape(value.numel(), expected));
        }
        if !value.is_standard_layout() {
            return Err(ImageError::ImageDataNotContiguous);
        }
        Ok(Self(value))
    }
}

impl<T, const C: usize> TryInto<Tensor3<T>> for Image<T, C> {
    type Error = ImageError;

    fn try_into(self) -> Result<Tensor3<T>, Self::Error> {
        Ok(self.0)
    }
}

#[cfg(test)]
mod tests {
    use crate::image::{Image, ImageError, ImageSize};
    use kornia_tensor::{host_alloc, Tensor};

    use alloc::sync::Arc;
    use core::any::Any;
    use core::sync::atomic::{AtomicBool, Ordering};

    struct MockForeignBuffer {
        ptr: *mut f32,
        len: usize,
        is_dropped: Arc<AtomicBool>,
    }

    unsafe impl Send for MockForeignBuffer {}
    unsafe impl Sync for MockForeignBuffer {}

    impl MockForeignBuffer {
        fn new(data: Vec<f32>, flag: Arc<AtomicBool>) -> Self {
            let mut leaked_data = core::mem::ManuallyDrop::new(data);

            Self {
                ptr: leaked_data.as_mut_ptr(),
                len: leaked_data.len(),
                is_dropped: flag,
            }
        }
    }

    impl Drop for MockForeignBuffer {
        fn drop(&mut self) {
            unsafe {
                let _ = Vec::from_raw_parts(self.ptr, self.len, self.len);
            }

            self.is_dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn test_image_borrowed_host_lifecycle() -> Result<(), ImageError> {
        let dropped_flag = Arc::new(AtomicBool::new(false));

        let data = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let buffer = MockForeignBuffer::new(data, dropped_flag.clone());
        let ptr = buffer.ptr as *const f32;

        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(buffer);

        {
            let image = unsafe {
                Image::<f32, 3>::from_borrowed_host(
                    ImageSize {
                        width: 2,
                        height: 2,
                    },
                    ptr,
                    keepalive.clone(),
                )?
            };

            // Dropping the keepalive to check if Image data persists.
            drop(keepalive);

            assert!(!dropped_flag.load(Ordering::SeqCst));

            assert_eq!(image.width(), 2);
            assert_eq!(image.height(), 2);
            assert_eq!(image.num_channels(), 3);

            assert_eq!(image.shape, [2, 2, 3]);
            assert_eq!(image.as_slice()[0], 1.0);
            assert_eq!(image.as_slice()[11], 12.0);
        } // `image` goes out of scope.

        assert!(dropped_flag.load(Ordering::SeqCst));

        Ok(())
    }

    #[test]
    fn test_image_borrowed_host_readonly_reads() -> Result<(), ImageError> {
        let data = vec![150.0, 200.0];
        let ptr = data.as_ptr();
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(data);

        let image = unsafe {
            Image::<f32, 1>::from_borrowed_host_readonly(
                ImageSize {
                    width: 2,
                    height: 1,
                },
                ptr,
                keepalive,
            )?
        };

        assert_eq!(image.as_slice(), &[150.0, 200.0]);
        Ok(())
    }

    #[test]
    #[should_panic(expected = "read-only")]
    fn test_image_borrowed_host_readonly_prevents_mutation() {
        let data = vec![150.0, 200.0];
        let ptr = data.as_ptr();
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(data);

        let mut image = unsafe {
            Image::<f32, 1>::from_borrowed_host_readonly(
                ImageSize {
                    width: 2,
                    height: 1,
                },
                ptr,
                keepalive,
            )
            .unwrap()
        };

        let _mut_slice = image.as_slice_mut();
    }

    #[test]
    fn test_image_size() {
        let image_size = ImageSize {
            width: 10,
            height: 20,
        };
        assert_eq!(image_size.width, 10);
        assert_eq!(image_size.height, 20);
    }

    #[test]
    fn test_image_size_index_coords() {
        let size = ImageSize {
            width: 8,
            height: 6,
        };
        // Test (y, x) -> idx
        assert_eq!(size.index(0, 0), 0);
        assert_eq!(size.index(1, 0), 8);
        assert_eq!(size.index(2, 3), 2 * 8 + 3);
        assert_eq!(size.index(5, 7), 5 * 8 + 7);

        // Test idx -> (y, x)
        assert_eq!(size.coords(0), (0, 0));
        assert_eq!(size.coords(8), (1, 0));
        assert_eq!(size.coords(19), (2, 3));
        assert_eq!(size.coords(47), (5, 7));
    }

    #[test]
    fn test_image_smoke() -> Result<(), ImageError> {
        let image = Image::<u8, 3>::new(
            ImageSize {
                width: 10,
                height: 20,
            },
            vec![0u8; 10 * 20 * 3],
        )?;
        assert_eq!(image.size().width, 10);
        assert_eq!(image.size().height, 20);
        assert_eq!(image.num_channels(), 3);

        Ok(())
    }

    #[test]
    fn test_image_from_vec() -> Result<(), ImageError> {
        let image: Image<f32, 3> = Image::new(
            ImageSize {
                height: 3,
                width: 2,
            },
            vec![0.0; 3 * 2 * 3],
        )?;
        assert_eq!(image.size().width, 2);
        assert_eq!(image.size().height, 3);
        assert_eq!(image.num_channels(), 3);

        Ok(())
    }

    #[test]
    fn test_image_from_empty_vec() -> Result<(), ImageError> {
        let image: Result<Image<f32, 1>, ImageError> = Image::new(
            ImageSize {
                height: 0,
                width: 0,
            },
            vec![0.0; 0],
        );
        assert!(
            image.is_ok(),
            "Image::new should create an empty image and drop it without segfault"
        );

        Ok(())
    }

    #[test]
    fn test_image_cast() -> Result<(), ImageError> {
        let data = vec![0, 1, 2, 3, 4, 5];
        let image_u8 = Image::<_, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            data,
        )?;
        assert_eq!(image_u8.get([1, 0, 2]), Some(&5u8));

        let image_i32: Image<i32, 3> = image_u8.cast()?;
        assert_eq!(image_i32.get([1, 0, 2]), Some(&5i32));

        Ok(())
    }

    #[test]
    fn test_image_rgbd() -> Result<(), ImageError> {
        let image = Image::<f32, 4>::new(
            ImageSize {
                height: 2,
                width: 3,
            },
            vec![0f32; 2 * 3 * 4],
        )?;
        assert_eq!(image.size().width, 3);
        assert_eq!(image.size().height, 2);
        assert_eq!(image.num_channels(), 4);

        Ok(())
    }

    #[test]
    fn test_image_channel() -> Result<(), ImageError> {
        let image = Image::<f32, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            vec![0., 1., 2., 3., 4., 5.],
        )?;

        let channel = image.channel(2)?;
        assert_eq!(channel.get([1, 0, 0]), Some(&5.0f32));

        Ok(())
    }

    #[test]
    fn test_image_split_channels() -> Result<(), ImageError> {
        let image = Image::<f32, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            vec![0., 1., 2., 3., 4., 5.],
        )
        .unwrap();
        let channels = image.split_channels()?;
        assert_eq!(channels.len(), 3);
        assert_eq!(channels[0].get([1, 0, 0]), Some(&3.0f32));
        assert_eq!(channels[1].get([1, 0, 0]), Some(&4.0f32));
        assert_eq!(channels[2].get([1, 0, 0]), Some(&5.0f32));

        Ok(())
    }

    #[test]
    fn test_scale_and_cast() -> Result<(), ImageError> {
        let data = vec![0u8, 0, 255, 0, 0, 255];
        let image_u8 = Image::<u8, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            data,
        )?;
        let image_f32 = image_u8.cast_and_scale::<f32>(1. / 255.0)?;
        assert_eq!(image_f32.get([1, 0, 2]), Some(&1.0f32));

        Ok(())
    }

    #[test]
    fn test_cast_and_scale() -> Result<(), ImageError> {
        let data = vec![0u8, 0, 255, 0, 0, 255];
        let image_u8 = Image::<u8, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            data,
        )?;
        let image_f32 = image_u8.cast_and_scale::<f32>(1. / 255.0)?;
        assert_eq!(image_f32.get([1, 0, 2]), Some(&1.0f32));

        Ok(())
    }

    #[test]
    fn test_image_from_tensor() -> Result<(), ImageError> {
        let data = vec![0u8, 1, 2, 3, 4, 5];
        let tensor = Tensor::<u8, 2>::from_shape_vec([2, 3], data)?;

        let image = Image::<u8, 1>::try_from(tensor.clone())?;
        assert_eq!(image.size().width, 3);
        assert_eq!(image.size().height, 2);
        assert_eq!(image.num_channels(), 1);

        let image_2: Image<u8, 1> = tensor.try_into()?;
        assert_eq!(image_2.size().width, 3);
        assert_eq!(image_2.size().height, 2);
        assert_eq!(image_2.num_channels(), 1);

        Ok(())
    }

    #[test]
    fn test_image_from_tensor_3d() -> Result<(), ImageError> {
        let tensor = Tensor::<u8, 3>::from_shape_vec([2, 3, 4], vec![0u8; 2 * 3 * 4])?;

        let image = Image::<u8, 4>::try_from(tensor.clone())?;
        assert_eq!(image.size().width, 3);
        assert_eq!(image.size().height, 2);
        assert_eq!(image.num_channels(), 4);

        let image_2: Image<u8, 4> = tensor.try_into()?;
        assert_eq!(image_2.size().width, 3);
        assert_eq!(image_2.size().height, 2);
        assert_eq!(image_2.num_channels(), 4);

        Ok(())
    }

    #[test]
    fn test_image_new_overflow() {
        // Regression (F3/F6): `width * height * C` wrapped to 0 in release builds, so a
        // (1<<32)x(1<<32) image was accepted with an empty buffer.
        let big = 1usize << (usize::BITS / 2);
        let size = ImageSize {
            width: big,
            height: big,
        };
        assert!(Image::<u8, 1>::new(size, vec![]).is_err());
        assert!(Image::<u8, 3>::from_size_val(size, 0).is_err());
        let size = ImageSize {
            width: usize::MAX,
            height: 1,
        };
        assert!(Image::<u8, 3>::new(size, vec![]).is_err());
    }

    #[test]
    fn test_try_from_tensor_validates_layout() -> Result<(), ImageError> {
        // Regression (F3): only `shape[2] == C` was checked.
        let mut t = Tensor::<u8, 3>::from_shape_vec([1, 1, 1], vec![1])?;
        t.shape = [4, 4, 1];
        t.strides = [4, 1, 1];
        assert!(Image::<u8, 1>::try_from(t).is_err());

        // Non-contiguous layouts are rejected as well.
        let mut t = Tensor::<u8, 3>::from_shape_vec([2, 2, 1], vec![1, 2, 3, 4])?;
        t.strides = [1, 2, 1];
        assert!(matches!(
            Image::<u8, 1>::try_from(t),
            Err(ImageError::ImageDataNotContiguous)
        ));

        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 1], vec![1, 2, 3, 4])?;
        let img = Image::<u8, 1>::try_from(t)?;
        assert_eq!(img.as_slice(), &[1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn test_image_from_raw_parts_validates_len() {
        let data = [0f32; 6];
        // `len` is in bytes: passing the element count is too short and rejected.
        // SAFETY: the buffer is valid for 24 bytes; the call must fail before use.
        let res = unsafe {
            Image::<f32, 1>::from_raw_parts([2, 3].into(), data.as_ptr(), data.len(), host_alloc())
        };
        assert!(res.is_err());
        // SAFETY: the buffer is valid for exactly 6 * 4 bytes and outlives the image.
        let res = unsafe {
            Image::<f32, 1>::from_raw_parts(
                [2, 3].into(),
                data.as_ptr(),
                data.len() * core::mem::size_of::<f32>(),
                host_alloc(),
            )
        };
        assert!(res.is_ok());
    }

    #[test]
    fn test_cast_and_scale_error_and_values() -> Result<(), ImageError> {
        let img = Image::<f32, 1>::new([3, 1].into(), vec![1.0, 2.0, 300.0])?;
        // 300 cannot be represented as u8.
        assert!(matches!(
            img.scale_and_cast::<u8>(1.0),
            Err(ImageError::CastError)
        ));
        let out = img.scale_and_cast::<u16>(2.0)?;
        assert_eq!(out.as_slice(), &[2, 4, 600]);
        let out = img.cast_and_scale::<f64>(0.5)?;
        assert_eq!(out.as_slice(), &[0.5, 1.0, 150.0]);
        Ok(())
    }

    #[test]
    fn test_image_from_raw_parts() -> Result<(), ImageError> {
        let data = vec![0u8, 1, 2, 3, 4, 5];
        let image = unsafe {
            Image::<_, 1>::from_raw_parts([2, 3].into(), data.as_ptr(), data.len(), host_alloc())?
        };
        core::mem::forget(data);
        assert_eq!(image.size().width, 2);
        assert_eq!(image.size().height, 3);
        assert_eq!(image.num_channels(), 1);
        Ok(())
    }

    #[test]
    fn test_get_pixel() -> Result<(), ImageError> {
        let image = Image::<u8, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            vec![1, 2, 5, 19, 255, 128],
        )?;
        assert_eq!(image.get_pixel(0, 0, 0)?, &1);
        assert_eq!(image.get_pixel(0, 0, 1)?, &2);
        assert_eq!(image.get_pixel(0, 0, 2)?, &5);
        assert_eq!(image.get_pixel(0, 1, 0)?, &19);
        assert_eq!(image.get_pixel(0, 1, 1)?, &255);
        assert_eq!(image.get_pixel(0, 1, 2)?, &128);
        Ok(())
    }

    #[test]
    fn test_set_pixel() -> Result<(), ImageError> {
        let mut image = Image::<u8, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            vec![1, 2, 5, 19, 255, 128],
        )?;

        image.set_pixel(0, 0, 0, 128)?;
        image.set_pixel(0, 1, 1, 25)?;

        assert_eq!(image.get_pixel(0, 0, 0)?, &128);
        assert_eq!(image.get_pixel(0, 1, 1)?, &25);

        Ok(())
    }

    #[test]
    fn test_image_map() -> Result<(), ImageError> {
        let image_u8 = Image::<u8, 1>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            vec![0, 128],
        )?;

        let image_f32 = image_u8.map(|x| (x + 2) as f32)?;

        assert_eq!(image_f32.size().width, 1);
        assert_eq!(image_f32.size().height, 2);
        assert_eq!(image_f32.num_channels(), 1);
        assert_eq!(image_f32.get([0, 0, 0]), Some(&2.0f32));
        assert_eq!(image_f32.get([1, 0, 0]), Some(&130.0f32));

        Ok(())
    }

    #[test]
    fn test_cast_round_trip() -> Result<(), ImageError> {
        // f32 → u8 → f32: values representable as u8 should survive the round trip.
        let data_f32 = vec![0.0f32, 128.0, 255.0, 10.0, 20.0, 30.0];
        let image_f32 = Image::<f32, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            data_f32.clone(),
        )?;

        let image_u8 = image_f32.cast::<u8>()?;
        let image_f32_rt = image_u8.cast::<f32>()?;

        assert_eq!(image_f32_rt.size(), image_f32.size());
        assert_eq!(image_f32_rt.num_channels(), 3);
        for (original, round_tripped) in data_f32.iter().zip(image_f32_rt.as_slice()) {
            assert!((*original - round_tripped).abs() < 1.0);
        }

        Ok(())
    }

    #[test]
    fn test_cast_out_of_range() -> Result<(), ImageError> {
        // f32::MAX cannot be represented as u8, so cast must fail.
        let image_f32 = Image::<f32, 1>::new(
            ImageSize {
                height: 1,
                width: 1,
            },
            vec![f32::MAX],
        )?;

        let result = image_f32.cast::<u8>();
        assert!(
            matches!(result, Err(ImageError::CastError)),
            "expected CastError for out-of-range f32 value"
        );

        Ok(())
    }

    #[test]
    fn test_cast_shape_preservation() -> Result<(), ImageError> {
        // Cast a 2×1 image with C=3; result must have identical size and correct values.
        let data = vec![0u8, 64, 128, 192, 200, 255];
        let image_u8 = Image::<u8, 3>::new(
            ImageSize {
                height: 2,
                width: 1,
            },
            data.clone(),
        )?;

        let image_f32 = image_u8.cast::<f32>()?;

        assert_eq!(image_f32.size(), image_u8.size());
        assert_eq!(image_f32.num_channels(), 3);
        for (original, casted) in data.iter().zip(image_f32.as_slice()) {
            assert_eq!(*casted, *original as f32);
        }

        Ok(())
    }
}
