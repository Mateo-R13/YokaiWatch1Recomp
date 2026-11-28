// Area-filtered downsampling of the virtual framebuffer onto the window back buffer.
#pragma once
#include <stdbool.h>

// Draws `src_tex` (src_w x src_h, GL_TEXTURE_2D) into the currently bound draw framebuffer at the
// destination rectangle using a box/area filter whose footprint matches the src/dst ratio.
// glBlitFramebuffer(GL_LINEAR) only reads a 2x2 neighbourhood, so ratios above ~2:1 (3x/4x internal
// resolution on a 1080p or 1440p screen) skip source pixels and shimmer; this pass averages them all.
// Saves and restores every piece of GL state it touches. Returns false (caller should fall back to
// glBlitFramebuffer) when the pass is unavailable, e.g. a missing proc or a shader compile failure.
bool gl_downscale_draw(unsigned src_tex, int src_w, int src_h, int dst_x, int dst_y, int dst_w, int dst_h);

// True when the src/dst ratio is large enough that the area filter visibly beats a bilinear blit.
bool gl_downscale_wanted(int src_w, int src_h, int dst_w, int dst_h);

void gl_downscale_reset(void);
