`Image::is_readonly` and `TensorStorage::is_readonly` tell if an image or a storage borrows read-only memory. The new `ImageError::ReadOnlyDestination` variant reports a read-only destination image.
