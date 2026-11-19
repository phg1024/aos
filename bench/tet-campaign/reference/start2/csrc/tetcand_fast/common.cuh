// The one number the two files must agree on.
//
// The candidate walk writes each hit straight into the pixel-major workspace at
//
//     slot = pixel * kCompCap + (that pixel's counter, before this hit)
//
// so kCompCap is both the stride each pixel's part of the workspace has and the longest run the
// composite kernel can hold. A hit whose slot number reaches it means the pixel's run is longer than
// the kernel's shared memory, which is the band's overflow: the band is rendered by the PyTorch path
// instead. Keeping it in one place is what makes the stride and the sort capacity the same condition.

#ifndef TETCAND_FAST_COMMON_CUH
#define TETCAND_FAST_COMMON_CUH

constexpr int kCompCap = 2048;  // slots per pixel = the longest run composite_kernel holds

#endif  // TETCAND_FAST_COMMON_CUH
