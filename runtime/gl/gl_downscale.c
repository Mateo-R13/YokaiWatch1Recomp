// Area-filtered downsampling of the virtual framebuffer (see gl_downscale.h).
#include <SDL3/SDL_opengl.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>

#include "../rt.h"
#include "gl_backend.h"
#include "gl_downscale.h"

#ifndef APIENTRY
#define APIENTRY
#endif

#define DS_GL_FRAGMENT_SHADER      0x8B30
#define DS_GL_VERTEX_SHADER        0x8B31
#define DS_GL_COMPILE_STATUS       0x8B81
#define DS_GL_LINK_STATUS          0x8B82
#define DS_GL_CURRENT_PROGRAM      0x8B8D
#define DS_GL_VERTEX_ARRAY_BINDING 0x85B5
#define DS_GL_ACTIVE_TEXTURE       0x84E0
#define DS_GL_TEXTURE0             0x84C0
#define DS_GL_TEXTURE_BINDING_2D   0x8069
#define DS_GL_SAMPLER_BINDING      0x8919
#define DS_GL_VIEWPORT             0x0BA2
#define DS_GL_BLEND                0x0BE2
#define DS_GL_DEPTH_TEST           0x0B71
#define DS_GL_STENCIL_TEST         0x0B90
#define DS_GL_CULL_FACE            0x0B44
#define DS_GL_SCISSOR_TEST         0x0C11
#define DS_GL_FRAMEBUFFER_SRGB     0x8DB9
#define DS_GL_RASTERIZER_DISCARD   0x8C89
#define DS_GL_COLOR_LOGIC_OP       0x0BF2
#define DS_GL_TRIANGLES            0x0004

typedef unsigned (APIENTRY *ds_CreateShader)(unsigned);
typedef void (APIENTRY *ds_ShaderSource)(unsigned, int, const char *const *, const int *);
typedef void (APIENTRY *ds_CompileShader)(unsigned);
typedef void (APIENTRY *ds_GetShaderiv)(unsigned, unsigned, int *);
typedef void (APIENTRY *ds_GetInfoLog)(unsigned, int, int *, char *);
typedef unsigned (APIENTRY *ds_CreateProgram)(void);
typedef void (APIENTRY *ds_AttachShader)(unsigned, unsigned);
typedef void (APIENTRY *ds_LinkProgram)(unsigned);
typedef void (APIENTRY *ds_GetProgramiv)(unsigned, unsigned, int *);
typedef void (APIENTRY *ds_DeleteShader)(unsigned);
typedef void (APIENTRY *ds_UseProgram)(unsigned);
typedef int (APIENTRY *ds_GetUniformLocation)(unsigned, const char *);
typedef void (APIENTRY *ds_Uniform1i)(int, int);
typedef void (APIENTRY *ds_Uniform2i)(int, int, int);
typedef void (APIENTRY *ds_Uniform2f)(int, float, float);
typedef void (APIENTRY *ds_Uniform4f)(int, float, float, float, float);
typedef void (APIENTRY *ds_GenVertexArrays)(int, unsigned *);
typedef void (APIENTRY *ds_BindVertexArray)(unsigned);
typedef void (APIENTRY *ds_ActiveTexture)(unsigned);
typedef void (APIENTRY *ds_BindTexture)(unsigned, unsigned);
typedef void (APIENTRY *ds_BindSampler)(unsigned, unsigned);
typedef void (APIENTRY *ds_GetIntegerv)(unsigned, int *);
typedef unsigned char (APIENTRY *ds_IsEnabled)(unsigned);
typedef void (APIENTRY *ds_Enable)(unsigned);
typedef void (APIENTRY *ds_Disable)(unsigned);
typedef void (APIENTRY *ds_Viewport)(int, int, int, int);
typedef void (APIENTRY *ds_DrawArrays)(unsigned, int, int);

#define DS_PROCS(X)                                                                                  \
    X(CreateShader, glCreateShader) X(ShaderSource, glShaderSource) X(CompileShader, glCompileShader) \
    X(GetShaderiv, glGetShaderiv) X(GetInfoLog, glGetShaderInfoLog) X(CreateProgram, glCreateProgram) \
    X(AttachShader, glAttachShader) X(LinkProgram, glLinkProgram) X(GetProgramiv, glGetProgramiv)     \
    X(DeleteShader, glDeleteShader) X(UseProgram, glUseProgram)                                      \
    X(GetUniformLocation, glGetUniformLocation) X(Uniform1i, glUniform1i) X(Uniform2i, glUniform2i)   \
    X(Uniform2f, glUniform2f) X(Uniform4f, glUniform4f) X(GenVertexArrays, glGenVertexArrays)         \
    X(BindVertexArray, glBindVertexArray) X(ActiveTexture, glActiveTexture)                          \
    X(BindTexture, glBindTexture) X(BindSampler, glBindSampler) X(GetIntegerv, glGetIntegerv)         \
    X(IsEnabled, glIsEnabled) X(Enable, glEnable) X(Disable, glDisable) X(Viewport, glViewport)       \
    X(DrawArrays, glDrawArrays)

static struct {
#define X(type, name) ds_##type p_##type;
    DS_PROCS(X)
#undef X
} g_ds;

static bool g_ds_ready;
static bool g_ds_failed;
static unsigned g_ds_prog;
static unsigned g_ds_vao;
static int g_loc_src, g_loc_inv_src, g_loc_ratio, g_loc_taps, g_loc_dst;

// Fullscreen triangle generated from gl_VertexID (no vertex buffers, isolated in our own VAO).
static const char *k_vs =
    "#version 330 core\n"
    "void main() {\n"
    "    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
    "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
    "}\n";

// Box filter over the exact source footprint of each destination pixel. Samples are averaged in an
// approximately linear space (gamma 2.0) so thin bright edges keep their weight when downsampled.
static const char *k_fs =
    "#version 330 core\n"
    "uniform sampler2D u_src;\n"
    "uniform vec2 u_inv_src;\n"
    "uniform vec2 u_ratio;\n"
    "uniform ivec2 u_taps;\n"
    "uniform vec4 u_dst;\n"
    "out vec4 o_color;\n"
    "void main() {\n"
    "    vec2 p = gl_FragCoord.xy - u_dst.xy;\n"
    "    vec2 step = u_ratio / vec2(u_taps);\n"
    "    vec2 start = (p - 0.5) * u_ratio + 0.5 * step;\n"
    "    vec3 acc = vec3(0.0);\n"
    "    for (int y = 0; y < u_taps.y; y++) {\n"
    "        for (int x = 0; x < u_taps.x; x++) {\n"
    "            vec3 c = textureLod(u_src, (start + vec2(x, y) * step) * u_inv_src, 0.0).rgb;\n"
    "            acc += c * c;\n"
    "        }\n"
    "    }\n"
    "    o_color = vec4(sqrt(acc / float(u_taps.x * u_taps.y)), 1.0);\n"
    "}\n";

static unsigned compile_stage(unsigned type, const char *src) {
    unsigned sh = g_ds.p_CreateShader(type);
    if (!sh) return 0;
    g_ds.p_ShaderSource(sh, 1, &src, NULL);
    g_ds.p_CompileShader(sh);
    int ok = 0;
    g_ds.p_GetShaderiv(sh, DS_GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512] = {0};
        g_ds.p_GetInfoLog(sh, (int)sizeof log - 1, NULL, log);
        LOG("[gl] downscale: %s shader compile failed: %s\n", type == DS_GL_VERTEX_SHADER ? "vertex" : "fragment", log);
        g_ds.p_DeleteShader(sh);
        return 0;
    }
    return sh;
}

static bool ds_init(void) {
    if (g_ds_ready) return true;
    if (g_ds_failed) return false;
    g_ds_failed = true;  // cleared on success
#define X(type, name)                                                     \
    g_ds.p_##type = (ds_##type)gl_backend_get_proc_address(#name);        \
    if (!g_ds.p_##type) {                                                 \
        LOG("[gl] downscale: missing %s, using bilinear blit\n", #name);  \
        return false;                                                     \
    }
    DS_PROCS(X)
#undef X

    int prev_prog = 0, prev_vao = 0;
    g_ds.p_GetIntegerv(DS_GL_CURRENT_PROGRAM, &prev_prog);
    g_ds.p_GetIntegerv(DS_GL_VERTEX_ARRAY_BINDING, &prev_vao);

    unsigned vs = compile_stage(DS_GL_VERTEX_SHADER, k_vs);
    unsigned fs = vs ? compile_stage(DS_GL_FRAGMENT_SHADER, k_fs) : 0;
    if (!vs || !fs) {
        if (vs) g_ds.p_DeleteShader(vs);
        return false;
    }
    unsigned prog = g_ds.p_CreateProgram();
    g_ds.p_AttachShader(prog, vs);
    g_ds.p_AttachShader(prog, fs);
    g_ds.p_LinkProgram(prog);
    g_ds.p_DeleteShader(vs);
    g_ds.p_DeleteShader(fs);
    int linked = 0;
    g_ds.p_GetProgramiv(prog, DS_GL_LINK_STATUS, &linked);
    if (!linked) {
        LOG("[gl] downscale: program link failed, using bilinear blit\n");
        return false;
    }
    g_ds_prog = prog;
    g_loc_src = g_ds.p_GetUniformLocation(prog, "u_src");
    g_loc_inv_src = g_ds.p_GetUniformLocation(prog, "u_inv_src");
    g_loc_ratio = g_ds.p_GetUniformLocation(prog, "u_ratio");
    g_loc_taps = g_ds.p_GetUniformLocation(prog, "u_taps");
    g_loc_dst = g_ds.p_GetUniformLocation(prog, "u_dst");
    g_ds.p_GenVertexArrays(1, &g_ds_vao);

    g_ds.p_UseProgram((unsigned)prev_prog);
    g_ds.p_BindVertexArray((unsigned)prev_vao);
    g_ds_failed = false;
    g_ds_ready = true;
    LOG("[gl] downscale: area-filter pass ready (prog=%u vao=%u)\n", g_ds_prog, g_ds_vao);
    return true;
}

bool gl_downscale_wanted(int src_w, int src_h, int dst_w, int dst_h) {
    if (dst_w <= 0 || dst_h <= 0) return false;
    // A bilinear tap covers 2 source pixels, so it is exact up to a 2:1 ratio.
    return src_w > dst_w * 2 || src_h > dst_h * 2;
}

static int taps_for(float ratio) {
    int t = (int)ceilf(ratio - 0.01f);
    if (t < 1) t = 1;
    if (t > 8) t = 8;
    return t;
}

bool gl_downscale_draw(unsigned src_tex, int src_w, int src_h, int dst_x, int dst_y, int dst_w, int dst_h) {
    if (!src_tex || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    if (!ds_init()) return false;

    int prev_prog = 0, prev_vao = 0, prev_active = DS_GL_TEXTURE0, prev_tex = 0, prev_sampler = 0;
    int prev_vp[4] = {0, 0, 0, 0};
    g_ds.p_GetIntegerv(DS_GL_CURRENT_PROGRAM, &prev_prog);
    g_ds.p_GetIntegerv(DS_GL_VERTEX_ARRAY_BINDING, &prev_vao);
    g_ds.p_GetIntegerv(DS_GL_ACTIVE_TEXTURE, &prev_active);
    g_ds.p_ActiveTexture(DS_GL_TEXTURE0);
    g_ds.p_GetIntegerv(DS_GL_TEXTURE_BINDING_2D, &prev_tex);
    g_ds.p_GetIntegerv(DS_GL_SAMPLER_BINDING, &prev_sampler);
    g_ds.p_GetIntegerv(DS_GL_VIEWPORT, prev_vp);

    static const unsigned k_caps[] = {DS_GL_BLEND,          DS_GL_DEPTH_TEST,         DS_GL_STENCIL_TEST,
                                      DS_GL_CULL_FACE,      DS_GL_SCISSOR_TEST,       DS_GL_FRAMEBUFFER_SRGB,
                                      DS_GL_RASTERIZER_DISCARD, DS_GL_COLOR_LOGIC_OP};
    enum { N_CAPS = sizeof k_caps / sizeof k_caps[0] };
    unsigned char was_on[N_CAPS];
    for (int i = 0; i < N_CAPS; i++) {
        was_on[i] = g_ds.p_IsEnabled(k_caps[i]);
        if (was_on[i]) g_ds.p_Disable(k_caps[i]);
    }

    float rx = (float)src_w / (float)dst_w;
    float ry = (float)src_h / (float)dst_h;
    g_ds.p_UseProgram(g_ds_prog);
    g_ds.p_BindVertexArray(g_ds_vao);
    g_ds.p_BindTexture(GL_TEXTURE_2D, src_tex);
    g_ds.p_BindSampler(0, 0);
    g_ds.p_Uniform1i(g_loc_src, 0);
    g_ds.p_Uniform2f(g_loc_inv_src, 1.0f / (float)src_w, 1.0f / (float)src_h);
    g_ds.p_Uniform2f(g_loc_ratio, rx, ry);
    g_ds.p_Uniform2i(g_loc_taps, taps_for(rx), taps_for(ry));
    g_ds.p_Uniform4f(g_loc_dst, (float)dst_x, (float)dst_y, (float)dst_w, (float)dst_h);
    g_ds.p_Viewport(dst_x, dst_y, dst_w, dst_h);
    g_ds.p_DrawArrays(DS_GL_TRIANGLES, 0, 3);

    for (int i = 0; i < N_CAPS; i++)
        if (was_on[i]) g_ds.p_Enable(k_caps[i]);
    g_ds.p_Viewport(prev_vp[0], prev_vp[1], prev_vp[2], prev_vp[3]);
    g_ds.p_BindSampler(0, (unsigned)prev_sampler);
    g_ds.p_BindTexture(GL_TEXTURE_2D, (unsigned)prev_tex);
    g_ds.p_ActiveTexture((unsigned)prev_active);
    g_ds.p_BindVertexArray((unsigned)prev_vao);
    g_ds.p_UseProgram((unsigned)prev_prog);
    return true;
}

void gl_downscale_reset(void) {
    // GL objects die with the context; just forget them so the next draw rebuilds on the new one.
    g_ds_ready = false;
    g_ds_failed = false;
    g_ds_prog = 0;
    g_ds_vao = 0;
}
