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
