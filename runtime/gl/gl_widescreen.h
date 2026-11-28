// Guest shader rewriting for widescreen (Hor+) rendering and resolution-independent gl_FragCoord.
#pragma once
#include <stdbool.h>
#include <stddef.h>

// Uniforms injected into guest shaders (set per draw by gl_hle.c):
//   vertex   `uniform vec4 yw_ws;`  x = horizontal clip-space factor (1 = unchanged)
//   fragment `uniform vec4 yw_fc;`  xy = host pixel offset, zw = host->guest pixel scale; every
//            `gl_FragCoord.xy` becomes `(gl_FragCoord.xy - yw_fc.xy) * yw_fc.zw`, i.e. guest pixels
#define YW_WS_UNIFORM "yw_ws"
#define YW_FC_UNIFORM "yw_fc"

// Returns a malloc'd patched copy of `src` (and its length), or NULL when the shader needs no change.
//
// Vertex shaders: main() is renamed and wrapped. After the original main runs, clip-space x is
// multiplied by yw_ws.x for perspective draws (the game's unf_vtx_cmr_prj projection has a non-zero
// w row), which widens the field of view in a wider framebuffer while keeping the centre identical.
// Orthographic / pass-through draws (UI) are scaled the same way so they stay a centred 16:9 layout,
// except vertices already on the left/right screen edge, which stay on the (now wider) edge so
// full-screen backgrounds and fades keep covering the whole frame.
char *yw_ws_patch_shader(const char *src, size_t len, bool is_vertex, size_t *out_len);

// Preferred vertex path: returns the vertex shader with its outputs renamed plus (in *gs_out, malloc'd)
// a geometry shader that applies the widescreen transform per triangle and re-emits the outputs under
// their original names. Full-screen-wide 2D triangles stay stretched; other 2D and all perspective
// triangles are compressed. NULL when the shader can't be handled (use yw_ws_patch_shader instead).
char *yw_ws_patch_vertex_gs(const char *src, size_t len, size_t *out_len, char **gs_out);
