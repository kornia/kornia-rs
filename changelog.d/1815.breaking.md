`Image.decode(data)` now infers the PNG channel layout instead of requesting
RGB. Grayscale depth maps retain their single 16-bit channel, and transparent
indexed PNGs now include alpha. Pass `mode="RGB"` to request the previous
behavior or `mode="L"` to keep palette indices. Other formats still default to RGB.
