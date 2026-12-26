Reflect padding is faster on thin images with wide borders. On an Intel Core
i7-13700HX with four threads, padding a 2 × 1024 grayscale image to a square
took 0.242 ms instead of 26.7 ms for `Reflect` and 0.241 ms instead of 118.0 ms
for `Reflect101`.
