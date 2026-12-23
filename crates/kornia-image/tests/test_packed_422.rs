use kornia_image::{
    color_spaces::{Uyvy8, Yuyv8, Yvyu8},
    ImageError, ImageSize,
};

#[test]
fn packed_422_from_size_val_and_as_slice_mut() -> Result<(), ImageError> {
    let size = ImageSize {
        width: 6,
        height: 4,
    };

    let mut uyvy = Uyvy8::from_size_val(size, 0x7F)?;
    assert_eq!(uyvy.size(), size);
    assert_eq!(uyvy.as_slice().len(), 6 * 4 * 2);
    assert!(uyvy.as_slice().iter().all(|&b| b == 0x7F));
    uyvy.as_slice_mut()[0] = 0x12;
    assert_eq!(uyvy.as_slice()[0], 0x12);

    let mut yuyv = Yuyv8::from_size_val(size, 0x34)?;
    assert_eq!(yuyv.as_slice().len(), 6 * 4 * 2);
    yuyv.as_slice_mut()[3] = 0x56;
    assert_eq!(yuyv.as_slice()[3], 0x56);

    let mut yvyu = Yvyu8::from_size_val(size, 0x9A)?;
    assert_eq!(yvyu.as_slice().len(), 6 * 4 * 2);
    yvyu.as_slice_mut()[5] = 0xBC;
    assert_eq!(yvyu.as_slice()[5], 0xBC);

    Ok(())
}

#[test]
fn packed_422_from_size_val_rejects_odd_width_and_overflow() {
    let odd = ImageSize {
        width: 5,
        height: 4,
    };
    assert!(matches!(
        Uyvy8::from_size_val(odd, 0),
        Err(ImageError::InvalidImageSize(..))
    ));
    assert!(matches!(
        Yuyv8::from_size_val(odd, 0),
        Err(ImageError::InvalidImageSize(..))
    ));
    assert!(matches!(
        Yvyu8::from_size_val(odd, 0),
        Err(ImageError::InvalidImageSize(..))
    ));

    let overflow = ImageSize {
        width: usize::MAX - 1,
        height: 2,
    };
    assert!(matches!(
        Uyvy8::from_size_val(overflow, 0),
        Err(ImageError::InvalidImageShape(..))
    ));
    assert!(matches!(
        Yuyv8::from_size_val(overflow, 0),
        Err(ImageError::InvalidImageShape(..))
    ));
    assert!(matches!(
        Yvyu8::from_size_val(overflow, 0),
        Err(ImageError::InvalidImageShape(..))
    ));
}
