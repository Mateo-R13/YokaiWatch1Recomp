// Guest shader rewriting for widescreen (Hor+) rendering (see gl_widescreen.h).
#include "gl_widescreen.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *p;
    size_t n, cap;
} Buf;

static bool buf_put(Buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 1024;
        while (b->n + n + 1 > cap) cap *= 2;
        char *np = (char *)realloc(b->p, cap);
        if (!np) return false;
        b->p = np;
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return true;
}
static bool buf_puts(Buf *b, const char *s) { return buf_put(b, s, strlen(s)); }

static const char *find_n(const char *s, size_t len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || len < nl) return NULL;
    for (size_t i = 0; i + nl <= len; i++)
        if (s[i] == needle[0] && memcmp(s + i, needle, nl) == 0) return s + i;
    return NULL;
}

// Offset just past the `#version ...` line (declarations must follow it), or 0 if there is none.
static size_t after_version_line(const char *src, size_t len) {
    const char *v = find_n(src, len, "#version");
    if (!v) return 0;
    const char *nl = memchr(v, '\n', len - (size_t)(v - src));
    return nl ? (size_t)(nl - src) + 1 : len;
}

// Finds `void main (` as whole tokens; returns the offset of "main" or (size_t)-1.
static size_t find_main_name(const char *src, size_t len) {
    for (size_t i = 0; i + 4 <= len; i++) {
        if (memcmp(src + i, "main", 4) != 0) continue;
        if (i > 0 && (isalnum((unsigned char)src[i - 1]) || src[i - 1] == '_')) continue;
        size_t j = i + 4;
        if (j < len && (isalnum((unsigned char)src[j]) || src[j] == '_')) continue;
        while (j < len && isspace((unsigned char)src[j])) j++;
        if (j >= len || src[j] != '(') continue;
        size_t k = i;
        while (k > 0 && isspace((unsigned char)src[k - 1])) k--;
        if (k >= 4 && memcmp(src + k - 4, "void", 4) == 0) return i;
    }
    return (size_t)-1;
}

static char *patch_vertex(const char *src, size_t len, size_t *out_len) {
    if (!find_n(src, len, "gl_Position")) return NULL;
    size_t main_at = find_main_name(src, len);
    if (main_at == (size_t)-1) return NULL;
    size_t decl_at = after_version_line(src, len);
    if (decl_at > main_at) return NULL;
    // Only shaders that actually build gl_Position.w from the projection's w row can be perspective.
    // Full-screen post-process passes declare unf_vtx_cmr_prj without using it; referencing it here
    // would make it active, the game would then upload the 3D camera projection to it, and the pass
    // would be mistaken for perspective (compressed twice).
    bool has_prj = find_n(src, len, "unf_vtx_cmr_prj[3]") != NULL;

    Buf b = {0};
    bool ok = buf_put(&b, src, decl_at) && buf_puts(&b, "uniform vec4 " YW_WS_UNIFORM ";\n") &&
              buf_put(&b, src + decl_at, main_at - decl_at) && buf_puts(&b, "yw_guest_main") &&
              buf_put(&b, src + main_at + 4, len - main_at - 4) &&
              buf_puts(&b, "\nvoid main()\n{\n    yw_guest_main();\n    if (" YW_WS_UNIFORM ".x != 1.0) {\n");
    if (ok && has_prj) {
        // Perspective projections have a non-zero w row (w = -z_view); orthographic ones are (0,0,0,1).
        ok = buf_puts(&b, "        bool yw_persp = abs(unf_vtx_cmr_prj[3].z) > 1e-6;\n");
    } else if (ok) {
        ok = buf_puts(&b, "        bool yw_persp = false;\n");
    }
    ok = ok && buf_puts(&b,
                        // Only exact full-screen corners stay on the widened edge (backgrounds, fades);
                        // edge-anchored UI (dialogue portraits) is compressed with the rest of its layout.
                        "        vec2 yw_n = gl_Position.xy / gl_Position.w;\n"
                        "        bool yw_corner = abs(abs(yw_n.x) - 1.0) < 0.002 && abs(abs(yw_n.y) - 1.0) < 0.002;\n"
                        "        if (yw_persp || !yw_corner)\n"
                        "            gl_Position.x *= " YW_WS_UNIFORM ".x;\n"
                        "    }\n}\n");
    if (!ok) {
        free(b.p);
        return NULL;
    }
    *out_len = b.n;
    return b.p;
}

// ---- Geometry-shader variant: decide per triangle instead of per vertex.
// The vertex shader's outputs are renamed (yw_v_<name>) and a generated geometry shader re-emits them
// under their original names, so the fragment shader is untouched. The geometry shader sees whole
// triangles: perspective ones are compressed (Hor+); 2D ones spanning the full screen width (fades,
// backgrounds, bars) stay stretched to the widened edges; every other 2D triangle (UI, portraits) is
// compressed into the centred 16:9 layout.
typedef struct {
    char decl[128];  // type with qualifiers, e.g. "mediump vec4"
    char name[64];
    char array[16];  // "[3]" or ""
} Varying;

static bool is_ident(char c) { return isalnum((unsigned char)c) || c == '_'; }

// Parses global `varying ...;` / `out ...;` declarations (one per line, at line start).
static int parse_varyings(const char *src, size_t len, Varying *out, int cap) {
    int n = 0;
    size_t i = 0;
    while (i < len) {
        size_t ls = i;
        while (i < len && src[i] != '\n') i++;
        size_t le = i;
        i++;
        size_t p = ls;
        while (p < le && (src[p] == ' ' || src[p] == '\t')) p++;
        size_t kw = 0;
        if (le - p > 8 && memcmp(src + p, "varying", 7) == 0 && !is_ident(src[p + 7])) kw = 7;
        else if (le - p > 4 && memcmp(src + p, "out", 3) == 0 && !is_ident(src[p + 3])) kw = 3;
        if (!kw) continue;
        const char *semi = memchr(src + p, ';', le - p);
        if (!semi) continue;
        size_t ds = p + kw, de = (size_t)(semi - src);
        if (memchr(src + ds, '(', de - ds) || memchr(src + ds, '=', de - ds) || memchr(src + ds, ',', de - ds)) continue;
        while (de > ds && isspace((unsigned char)src[de - 1])) de--;
        // optional array suffix
        size_t as = de;
        if (de > ds && src[de - 1] == ']') {
            while (as > ds && src[as - 1] != '[') as--;
            if (as == ds) continue;
            as--;
        }
        size_t ne = as;
        while (ne > ds && isspace((unsigned char)src[ne - 1])) ne--;
        size_t nb = ne;
        while (nb > ds && is_ident(src[nb - 1])) nb--;
        if (nb == ne || n >= cap) return -1;
        size_t ts = ds;
        while (ts < nb && isspace((unsigned char)src[ts])) ts++;
        size_t te = nb;
        while (te > ts && isspace((unsigned char)src[te - 1])) te--;
        if (te <= ts || te - ts >= sizeof out[n].decl || ne - nb >= sizeof out[n].name || de - as >= sizeof out[n].array)
            return -1;
        memcpy(out[n].decl, src + ts, te - ts);
        out[n].decl[te - ts] = 0;
        memcpy(out[n].name, src + nb, ne - nb);
        out[n].name[ne - nb] = 0;
        memcpy(out[n].array, src + as, de - as);
        out[n].array[de - as] = 0;
        n++;
    }
    return n;
}

// Copies src with every whole-word occurrence of the varyings' names prefixed by "yw_v_".
static bool rename_varyings(Buf *b, const char *src, size_t len, const Varying *v, int n) {
    size_t i = 0;
    while (i < len) {
        if (is_ident(src[i]) && (i == 0 || !is_ident(src[i - 1]))) {
            size_t e = i;
            while (e < len && is_ident(src[e])) e++;
            bool hit = false;
            for (int k = 0; k < n && !hit; k++)
                hit = strlen(v[k].name) == e - i && memcmp(v[k].name, src + i, e - i) == 0;
            if (hit && !buf_puts(b, "yw_v_")) return false;
            if (!buf_put(b, src + i, e - i)) return false;
            i = e;
        } else {
            if (!buf_put(b, src + i, 1)) return false;
            i++;
        }
    }
    return true;
}

static char *patch_vertex_gs(const char *src, size_t len, size_t *out_len, char **gs_out) {
    if (!find_n(src, len, "gl_Position")) return NULL;
    if (find_n(src, len, "gl_PointSize") || find_n(src, len, "gl_ClipDistance")) return NULL;
    Varying v[32];
    int n = parse_varyings(src, len, v, 32);
    if (n < 0) return NULL;
    bool has_prj = find_n(src, len, "unf_vtx_cmr_prj[3]") != NULL;

    Buf r = {0};
    if (!rename_varyings(&r, src, len, v, n)) { free(r.p); return NULL; }
    size_t main_at = find_main_name(r.p, r.n);
    size_t decl_at = after_version_line(r.p, r.n);
    if (main_at == (size_t)-1 || decl_at > main_at) { free(r.p); return NULL; }

    Buf b = {0};
    bool ok = buf_put(&b, r.p, decl_at) && buf_puts(&b, "out float yw_persp_v;\n") &&
              buf_put(&b, r.p + decl_at, main_at - decl_at) && buf_puts(&b, "yw_guest_main") &&
              buf_put(&b, r.p + main_at + 4, r.n - main_at - 4) &&
              buf_puts(&b, "\nvoid main()\n{\n    yw_guest_main();\n") &&
              buf_puts(&b, has_prj ? "    yw_persp_v = abs(unf_vtx_cmr_prj[3].z) > 1e-6 ? 1.0 : 0.0;\n}\n"
                                   : "    yw_persp_v = 0.0;\n}\n");
    free(r.p);

    Buf g = {0};
    ok = ok && buf_puts(&g, "#version 450\nlayout(triangles) in;\nlayout(triangle_strip, max_vertices = 11) out;\n"
                            "uniform vec4 " YW_WS_UNIFORM ";\nin float yw_persp_v[];\n");
    for (int k = 0; ok && k < n; k++) {
        ok = buf_puts(&g, "in ") && buf_puts(&g, v[k].decl) && buf_puts(&g, " yw_v_") && buf_puts(&g, v[k].name) &&
             buf_puts(&g, "[]") && buf_puts(&g, v[k].array) && buf_puts(&g, ";\nout ") && buf_puts(&g, v[k].decl) &&
             buf_puts(&g, " ") && buf_puts(&g, v[k].name) && buf_puts(&g, v[k].array) && buf_puts(&g, ";\n");
    }
    // yw_emit(i, pos, clip): emits input vertex i at clip-space position pos with its varyings.
    ok = ok && buf_puts(&g, "void yw_emit(int i, vec4 pos, vec2 clip)\n{\n"
                            "    gl_ClipDistance[0] = clip.x;\n    gl_ClipDistance[1] = clip.y;\n"
                            "    gl_Position = pos;\n");
    for (int k = 0; ok && k < n; k++)
        ok = buf_puts(&g, "    ") && buf_puts(&g, v[k].name) && buf_puts(&g, " = yw_v_") && buf_puts(&g, v[k].name) &&
             buf_puts(&g, "[i];\n");
    ok = ok && buf_puts(&g, "    EmitVertex();\n}\n");
    // yw_emit_bary(b, pos): emits pos with the varyings at barycentric weights b of the input triangle
    // (b may lie slightly outside it: the varyings are affine over a 2D quad). Non-float varyings take
    // the most heavily weighted vertex's value.
    ok = ok && buf_puts(&g, "void yw_emit_bary(vec3 b, vec4 pos)\n{\n"
                            "    gl_ClipDistance[0] = 1.0;\n    gl_ClipDistance[1] = 1.0;\n"
                            "    gl_Position = pos;\n"
                            "    int m = b.x >= b.y && b.x >= b.z ? 0 : b.y >= b.z ? 1 : 2;\n");
    for (int k = 0; ok && k < n; k++) {
        bool mixable = !v[k].array[0] && !strstr(v[k].decl, "flat") && !strstr(v[k].decl, "ivec") &&
                       !strstr(v[k].decl, "uvec") && !strstr(v[k].decl, "bvec") &&
                       (strstr(v[k].decl, "float") || strstr(v[k].decl, "vec"));
        const char *nm = v[k].name;
        ok = buf_puts(&g, "    ") && buf_puts(&g, nm) && buf_puts(&g, " = ");
        if (mixable)
            ok = ok && buf_puts(&g, "b.x * yw_v_") && buf_puts(&g, nm) && buf_puts(&g, "[0] + b.y * yw_v_") &&
                 buf_puts(&g, nm) && buf_puts(&g, "[1] + b.z * yw_v_") && buf_puts(&g, nm) && buf_puts(&g, "[2];\n");
        else
            ok = ok && buf_puts(&g, "yw_v_") && buf_puts(&g, nm) && buf_puts(&g, "[m];\n");
    }
    ok = ok && buf_puts(&g, "    EmitVertex();\n}\n");
    ok = ok && buf_puts(&g,
                        "void main()\n{\n"
                        "    float k = " YW_WS_UNIFORM ".x;\n"
                        "    bool squeeze = k != 1.0;\n"
                        "    bool ui = squeeze && yw_persp_v[0] < 0.5;\n"
                        "    float xs[3], ys[3];\n"
                        "    float mn = 1e30, mx = -1e30, mny = 1e30, mxy = -1e30;\n"
                        "    for (int i = 0; i < 3; i++) {\n"
                        "        xs[i] = gl_in[i].gl_Position.x / gl_in[i].gl_Position.w;\n"
                        "        ys[i] = gl_in[i].gl_Position.y / gl_in[i].gl_Position.w;\n"
                        "        mn = min(mn, xs[i]); mx = max(mx, xs[i]);\n"
                        "        mny = min(mny, ys[i]); mxy = max(mxy, ys[i]);\n"
                        "    }\n"
                        // signed area (winding) of the source triangle in normalized device coordinates
                        "    float area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0]);\n"
                        // full-screen layers stay stretched to the widened edges: triangles spanning the
                        // full width, and over a 3D scene also full-height triangles reaching past a side
                        // edge. A full-screen overlay is cut into triangles of which only some span the full
                        // width (the street's sun glare: x = -1.04..1.04, its left triangle -1.04..-0.50);
                        // stretching some and squeezing others tore the layer apart at the 16:9 edge.
                        "    bool overlay = mn <= -0.999 && mx >= 0.999;\n"
                        "    if (" YW_WS_UNIFORM ".y > 1.5 && mny <= -0.95 && mxy >= 0.95 && (mn < -1.001 || mx > 1.001))\n"
                        "        overlay = true;\n"
                        "    if (ui && overlay) { squeeze = false; ui = false; }\n"
                        // 2D layout squeezed into the centred 16:9 area: clip what lies outside the
                        // original screen (off-screen pages, slide-in panels) so it doesn't show in the
                        // side bars. 3D (Hor+), depth-tested draws (yw_ws.y = 0) and full-width
                        // backgrounds are not clipped.
                        "    bool clip2d = ui && " YW_WS_UNIFORM ".y > 0.5;\n"
                        // edge continuation only on menu frames (yw_ws.y = 1), not over a 3D scene (2)
                        "    bool extend = clip2d && " YW_WS_UNIFORM ".y < 1.5;\n"
                        "    for (int i = 0; i < 3; i++) {\n"
                        "        vec4 p = gl_in[i].gl_Position;\n"
                        "        float aw = abs(p.w) * 1.0005;\n"
                        "        vec2 c = clip2d ? vec2(aw - p.x, aw + p.x) : vec2(1.0);\n"
                        "        if (squeeze) p.x *= k;\n"
                        "        yw_emit(i, p, c);\n"
                        "    }\n"
                        "    EndPrimitive();\n"
                        // UI panels that reach the 16:9 left/right edge are continued to the screen edge by
                        // repeating their colour/texture along that edge, so menu backgrounds fill the whole
                        // width without stretching anything inside the 16:9 area.
                        "    if (extend && " YW_WS_UNIFORM ".z > 0.5) {\n"
                        "        for (int side = -1; side <= 1; side += 2) {\n"
                        "            float s = float(side);\n"
                        // the triangle's extent along the edge line: its lowest [0] and highest [1] point
                        // there. Vertices within a small tolerance of the edge count as on it, so slices laid
                        // out to end at the edge are continued even when rounding puts them just inside it.
                        "            float py[2];\n"
                        "            py[0] = 1e30; py[1] = -1e30;\n"
                        "            for (int e = 0; e < 3; e++) {\n"
                        "                int i = e, j = (e + 1) % 3;\n"
                        "                float ei = xs[i] * s, ej = xs[j] * s;\n"
                        "                float t = -1.0;\n"
                        "                if (abs(ei - 1.0) < 0.002) t = 0.0;\n"
                        "                else if ((ei - 1.0) * (ej - 1.0) < 0.0) t = (1.0 - ei) / (ej - ei);\n"
                        "                if (t < 0.0) continue;\n"
                        "                float y = mix(ys[i], ys[j], t);\n"
                        "                py[0] = min(py[0], y);\n"
                        "                py[1] = max(py[1], y);\n"
                        "            }\n"
                        "            if (py[1] - py[0] < 1e-5 || abs(area) < 1e-9) continue;\n"
                        // pieces laid out exactly on the edge (panel slices) are always continued; pieces
                        // crossing it only when large (a full band), so small HUD elements sliding in from
                        // off-screen are not smeared into the side area
                        "            float inner = min(min(xs[0] * s, xs[1] * s), xs[2] * s);\n"
                        "            bool on_edge = abs(xs[0] * s - 1.0) < 0.002 || abs(xs[1] * s - 1.0) < 0.002 ||\n"
                        "                           abs(xs[2] * s - 1.0) < 0.002;\n"
                        "            if (!on_edge && inner > 0.4) continue;\n"
                        // the strip keeps the source triangle's winding (some UI draws have face culling on;
                        // the mirrored side would otherwise come out as a back face)
                        "            bool flip = s * (1.0 - k) * area < 0.0;\n"
                        // the colour/texture repeated outwards is taken a few pixels inside the piece, not on
                        // its outermost texel column: sprite edges are often transparent there (the save
                        // menu's footer: its right end column, filtered against the atlas padding, drew an
                        // invisible strip)
                        "            float d = min(0.004, 0.5 * (mx - mn));\n"
                        "            for (int qq = 0; qq < 2; qq++) {\n"
                        "                int q = flip ? 1 - qq : qq;\n"
                        "                float sx = s * (1.0 - d), sy = py[q];\n"
                        "                vec3 bw;\n"
                        "                bw.y = ((sx - xs[0]) * (ys[2] - ys[0]) - (sy - ys[0]) * (xs[2] - xs[0])) / area;\n"
                        "                bw.z = ((xs[1] - xs[0]) * (sy - ys[0]) - (ys[1] - ys[0]) * (sx - xs[0])) / area;\n"
                        "                bw.x = 1.0 - bw.y - bw.z;\n"
                        "                vec4 p = bw.x * gl_in[0].gl_Position + bw.y * gl_in[1].gl_Position +\n"
                        "                         bw.z * gl_in[2].gl_Position;\n"
                        "                vec4 inner = p, outer = p;\n"
                        "                inner.x = s * abs(p.w) * k;\n"
                        "                outer.x = s * abs(p.w);\n"
                        "                yw_emit_bary(bw, inner);\n"
                        "                yw_emit_bary(bw, outer);\n"
                        "            }\n"
                        "            EndPrimitive();\n"
                        "        }\n"
                        "    }\n"
                        "}\n");
    if (!ok) {
        free(b.p);
        free(g.p);
        return NULL;
    }
    *out_len = b.n;
    *gs_out = g.p;
    return b.p;
}

char *yw_ws_patch_vertex_gs(const char *src, size_t len, size_t *out_len, char **gs_out) {
    if (!src || len == 0 || !out_len || !gs_out) return NULL;
    *gs_out = NULL;
    const char *nul = memchr(src, 0, len);
    if (nul) len = (size_t)(nul - src);
    return patch_vertex_gs(src, len, out_len, gs_out);
}

static char *patch_fragment(const char *src, size_t len, size_t *out_len) {
    static const char k_pat[] = "gl_FragCoord.xy";
    static const char k_rep[] = "((gl_FragCoord.xy - " YW_FC_UNIFORM ".xy) * " YW_FC_UNIFORM ".zw)";
    if (!find_n(src, len, k_pat)) return NULL;
    size_t decl_at = after_version_line(src, len);
    Buf b = {0};
    bool ok = buf_put(&b, src, decl_at) && buf_puts(&b, "uniform vec4 " YW_FC_UNIFORM ";\n");
    size_t i = decl_at, pl = sizeof k_pat - 1;
    while (ok && i < len) {
        const char *hit = find_n(src + i, len - i, k_pat);
        if (!hit) {
            ok = buf_put(&b, src + i, len - i);
            break;
        }
        size_t at = (size_t)(hit - src);
        ok = buf_put(&b, src + i, at - i) && buf_puts(&b, k_rep);
        i = at + pl;
    }
    if (!ok) {
        free(b.p);
        return NULL;
    }
    *out_len = b.n;
    return b.p;
}

char *yw_ws_patch_shader(const char *src, size_t len, bool is_vertex, size_t *out_len) {
    if (!src || len == 0 || !out_len) return NULL;
    // Guest sources carry trailing NULs inside their stated length; text after them would be ignored.
    const char *nul = memchr(src, 0, len);
    if (nul) len = (size_t)(nul - src);
    return is_vertex ? patch_vertex(src, len, out_len) : patch_fragment(src, len, out_len);
}
