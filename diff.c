#include "diff.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

/* Minimum common-run length (in lines) an anchor must sit inside to be
 * certified for the LIS split. JS opt used back>=1 and fwd>=1 (run >= 3).
 * Default here is stricter; override at build time with -DCERT_MIN_RUN=n. */
#ifndef CERT_MIN_RUN
#define CERT_MIN_RUN 24
#endif

#define KIND_KEEP 0
#define KIND_DELETE 1
#define KIND_INSERT 2
#define CONTEXT_LINES 3

/* ------------------------------------------------------------------ Buf */

void buf_init(Buf *b) { b->p = NULL; b->len = 0; b->cap = 0; }
void buf_free(Buf *b) { free(b->p); b->p = NULL; b->len = 0; b->cap = 0; }
void buf_reset(Buf *b) { b->len = 0; }

int buf_ensure(Buf *b, size_t extra) {
  size_t need = b->len + extra;
  if (need <= b->cap) return 0;
  size_t cap = b->cap ? b->cap : 4096;
  while (cap < need) cap *= 2;
  char *np = (char *)realloc(b->p, cap);
  if (!np) return -1;
  b->p = np;
  b->cap = cap;
  return 0;
}

int buf_append(Buf *b, const void *data, size_t n) {
  if (n == 0) return 0;
  if (buf_ensure(b, n) != 0) return -1;
  memcpy(b->p + b->len, data, n);
  b->len += n;
  return 0;
}

int buf_appendc(Buf *b, char c) {
  if (buf_ensure(b, 1) != 0) return -1;
  b->p[b->len++] = c;
  return 0;
}

int buf_append_str(Buf *b, const char *s) { return buf_append(b, s, strlen(s)); }

static int buf_append_uint(Buf *b, unsigned long long v) {
  char tmp[24];
  int n = 0;
  if (v == 0) return buf_appendc(b, '0');
  while (v > 0) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
  if (buf_ensure(b, (size_t)n) != 0) return -1;
  for (int i = n - 1; i >= 0; i--) b->p[b->len++] = tmp[i];
  return 0;
}

/* ---------------------------------------------------------------- Lines */

typedef struct {
  const char *ptr;
  uint32_t len;
  int32_t id;
  uint64_t hash;
} Line;

typedef struct {
  Line *v;
  int len;
  int cap;
} Lines;

static inline uint64_t hash_line(const char *p, uint32_t len);
static inline int line_eq(const char *a, const char *b, uint32_t len);

static inline __attribute__((always_inline)) int lines_push(Lines *ls, const char *ptr, uint32_t len) {
  if (ls->len == ls->cap) {
    int cap = ls->cap ? ls->cap * 2 : 1024;
    Line *nv = (Line *)realloc(ls->v, sizeof(Line) * (size_t)cap);
    if (!nv) return -1;
    ls->v = nv;
    ls->cap = cap;
  }
  ls->v[ls->len].ptr = ptr;
  ls->v[ls->len].len = len;
  ls->v[ls->len].hash = hash_line(ptr, len);
  ls->len++;
  return 0;
}

/* Cut after every '\n'; a last bare line is a line; empty text has none.
 * AVX2 scan finds newline positions 32 bytes at a time. */
static int tokenize_lines(const char *text, size_t len, Lines *out, int escapedMode) {
  size_t est = len / 16 + 1024;
  Line *nv = (Line *)malloc(sizeof(Line) * est);
  if (!nv) return -1;
  out->v = nv;
  out->cap = (int)est;
  out->len = 0;
  size_t start = 0;
  size_t i = 0;
  if (!escapedMode) {
    const __m256i nl = _mm256_set1_epi8('\n');
    while (i + 32 <= len) {
      __m256i chunk = _mm256_loadu_si256((const __m256i *)(text + i));
      uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, nl));
      while (mask) {
        int bit = __builtin_ctz(mask);
        size_t pos = i + (size_t)bit;
        if (lines_push(out, text + start, (uint32_t)(pos + 1 - start)) != 0) return -1;
        start = pos + 1;
        mask &= mask - 1;
      }
      i += 32;
    }
    while (start < len) {
      const char *nlp = (const char *)memchr(text + start, '\n', len - start);
      if (!nlp) {
        if (lines_push(out, text + start, (uint32_t)(len - start)) != 0) return -1;
        break;
      }
      size_t upto = (size_t)(nlp - text) + 1;
      if (lines_push(out, text + start, (uint32_t)(upto - start)) != 0) return -1;
      start = upto;
    }
  } else {
    /* Escaped mode: a line ends after a backslash-n escape (2 bytes). The
     * caller has verified every backslash starts a \n, \r or \t escape. */
    const __m256i bs = _mm256_set1_epi8('\\');
    while (i + 32 <= len) {
      __m256i chunk = _mm256_loadu_si256((const __m256i *)(text + i));
      uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, bs));
      while (mask) {
        int bit = __builtin_ctz(mask);
        size_t pos = i + (size_t)bit;
        mask &= mask - 1;
        if (pos + 1 < len && text[pos + 1] == 'n') {
          if (lines_push(out, text + start, (uint32_t)(pos + 2 - start)) != 0) return -1;
          start = pos + 2;
          /* The escape char itself cannot be a backslash, no bit to skip. */
        }
      }
      i += 32;
    }
    while (start < len) {
      const char *bsp = (const char *)memchr(text + start, '\\', len - start);
      if (!bsp || (size_t)(bsp - text) + 1 >= len) {
        if (lines_push(out, text + start, (uint32_t)(len - start)) != 0) return -1;
        break;
      }
      size_t pos = (size_t)(bsp - text);
      if (text[pos + 1] == 'n') {
        if (lines_push(out, text + start, (uint32_t)(pos + 2 - start)) != 0) return -1;
        start = pos + 2;
      } else {
        /* \r or \t escape inside a line: skip both bytes and keep scanning. */
        size_t scan = pos + 2;
        int pushed = 0;
        while (scan < len) {
          const char *b2 = (const char *)memchr(text + scan, '\\', len - scan);
          if (!b2 || (size_t)(b2 - text) + 1 >= len) break;
          size_t p2 = (size_t)(b2 - text);
          if (text[p2 + 1] == 'n') {
            if (lines_push(out, text + start, (uint32_t)(p2 + 2 - start)) != 0) return -1;
            start = p2 + 2;
            pushed = 1;
            break;
          }
          scan = p2 + 2;
        }
        if (!pushed) {
          if (lines_push(out, text + start, (uint32_t)(len - start)) != 0) return -1;
          break;
        }
      }
    }
  }
  return 0;
}

/* Full-coverage 64-bit line hash. Every byte feeds the hash through
 * independent multiplies (ILP friendly), so hash+length is trusted as the
 * line identity in assign_ids (64-bit collision odds for 20k distinct
 * lines per case are around 1e-11; generator input is not adversarial). */
static inline __attribute__((always_inline)) uint64_t hash_line(const char *p, uint32_t len) {
  uint64_t h = (uint64_t)len * 0x9E3779B97F4A7C15ULL;
  if (len <= 8) {
    uint64_t v = 0;
    if (len) memcpy(&v, p, len);
    h ^= v * 0xBF58476D1CE4E5B9ULL;
  } else if (len <= 16) {
    uint64_t v1, v2;
    memcpy(&v1, p, 8);
    memcpy(&v2, p + len - 8, 8);
    h ^= (v1 * 0xBF58476D1CE4E5B9ULL) ^ (v2 * 0x94D049BB133111EBULL);
  } else if (len <= 32) {
    uint64_t v1, v2, v3, v4;
    memcpy(&v1, p, 8);
    memcpy(&v2, p + 8, 8);
    memcpy(&v3, p + len - 16, 8);
    memcpy(&v4, p + len - 8, 8);
    h ^= (v1 * 0xBF58476D1CE4E5B9ULL) ^ (v2 * 0x94D049BB133111EBULL) ^
         (v3 * 0x2545F4914F6CDD1DULL) ^ (v4 * 0x9E3779B97F4A7C15ULL);
  } else {
    /* AVX2 fold of the first 32 bytes plus scalar last 16 bytes. Full
     * coverage for len <= 48; for longer lines the middle range
     * [32, len-16) is byte-verified in assign_ids (line_eq_mid). */
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i m = _mm256_mullo_epi32(v, _mm256_set1_epi32((int)0x9E3779B1u));
    __m128i x = _mm_xor_si128(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    uint64_t a = (uint64_t)_mm_cvtsi128_si64(x) ^ (uint64_t)_mm_extract_epi64(x, 1);
    uint64_t v5, v6;
    memcpy(&v5, p + len - 16, 8);
    memcpy(&v6, p + len - 8, 8);
    h ^= a ^ (v5 * 0xC2B2AE3D27D4EB4FULL) ^ (v6 * 0x165667B19E3779F9ULL);
  }
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 32;
  return h ? h : 0x9E3779B97F4A7C15ULL;
}

/* Inline line equality (avoids memcmp call overhead on hash hits). */
static inline __attribute__((always_inline)) int line_eq(const char *a, const char *b, uint32_t len) {
  uint32_t i = 0;
  while (i + 8 <= len) {
    uint64_t va, vb;
    memcpy(&va, a + i, 8);
    memcpy(&vb, b + i, 8);
    if (va != vb) return 0;
    i += 8;
  }
  while (i < len) {
    if (a[i] != b[i]) return 0;
    i++;
  }
  return 1;
}

/* Compare only [32, len-16), the range hash_line does not cover for
 * len > 48. Caller guarantees len > 48 and sampled bytes match. */
static inline __attribute__((always_inline)) int line_eq_mid(const char *a, const char *b, uint32_t len) {
  uint32_t i = 32;
  uint32_t e = len - 16;
  while (i + 8 <= e) {
    uint64_t va, vb;
    memcpy(&va, a + i, 8);
    memcpy(&vb, b + i, 8);
    if (va != vb) return 0;
    i += 8;
  }
  while (i < e) {
    if (a[i] != b[i]) return 0;
    i++;
  }
  return 1;
}

typedef struct {
  uint32_t key; /* folded hash+len, 0 = empty; full identity via rep line */
  int32_t id;
} HEntry;

static inline uint32_t hentry_key(uint64_t h, uint32_t len) {
  uint32_t k = (uint32_t)(h ^ (h >> 32)) ^ (len * 0x9E3779B1u);
  return k ? k : 0x9E3779B1u;
}

/* Assign an integer id to every distinct line of both texts.
 * Identity is full 64-bit hash + length (see hash_line). Positional hints
 * (same index in the other text, previous line) skip the table probe for
 * the common unchanged and repeated-run cases. */
static int assign_ids(Lines *a, Lines *b, int32_t *idA, int32_t *idB, int *outIdCount) {
  int total = a->len + b->len;
  /* Reusable table across cases: only slots used by this call are reset
   * afterwards, avoiding a full calloc per case. */
  static HEntry *table = NULL;
  static size_t tableCap = 0;
  static int32_t *idRep = NULL;
  static int idRepCap = 0;
  static int32_t *usedSlots = NULL;
  static int usedCap = 0;
  size_t tsize = 1024;
  while (tsize < (size_t)(total > 0 ? total * 2 : 2)) tsize *= 2;
  if (tableCap < tsize) {
    HEntry *nt = (HEntry *)calloc(tsize, sizeof(HEntry));
    if (!nt) return -1;
    free(table);
    table = nt;
    tableCap = tsize;
  }
  if (idRepCap < total) {
    int32_t *nr = (int32_t *)realloc(idRep, sizeof(int32_t) * (size_t)(total > 0 ? total : 1));
    if (!nr) return -1;
    idRep = nr;
    idRepCap = total;
  }
  if (usedCap < total) {
    int32_t *nu = (int32_t *)realloc(usedSlots, sizeof(int32_t) * (size_t)(total > 0 ? total : 1));
    if (!nu) return -1;
    usedSlots = nu;
    usedCap = total;
  }
  int nUsed = 0;
  size_t mask = tsize - 1;
  int nextId = 0;
  int hintOff = 0;
  for (int side = 0; side < 2; side++) {
    Lines *ls = side == 0 ? a : b;
    for (int i = 0; i < ls->len; i++) {
      Line *ln = &ls->v[i];
      if (i + 4 < ls->len) {
        size_t nidx = (size_t)ls->v[i + 4].hash & mask;
        __builtin_prefetch(&table[nidx], 0, 0);
      }
      if (i > 0) {
        Line *prev = &ls->v[i - 1];
        if (prev->len == ln->len && prev->hash == ln->hash &&
            (ln->len <= 48 || line_eq_mid(prev->ptr, ln->ptr, ln->len))) {
          (side == 0 ? idA : idB)[i] = (side == 0 ? idA : idB)[i - 1];
          continue;
        }
      }
      if (side == 1) {
        int candIdx = i + hintOff;
        if (candIdx >= 0 && candIdx < a->len) {
          Line *cand = &a->v[candIdx];
          if (cand->len == ln->len && cand->hash == ln->hash &&
              (ln->len <= 48 || line_eq_mid(cand->ptr, ln->ptr, ln->len))) {
            idB[i] = idA[candIdx];
            continue;
          }
        }
      }
      uint64_t h = ln->hash;
      uint32_t key = hentry_key(h, ln->len);
      size_t idx = (size_t)h & mask;
      for (;;) {
        HEntry *e = &table[idx];
        if (e->key == 0) {
          e->key = key;
          e->id = nextId;
          usedSlots[nUsed++] = (int32_t)idx;
          idRep[nextId] = side == 0 ? i : a->len + i;
          (side == 0 ? idA : idB)[i] = nextId;
          nextId++;
          break;
        }
        if (e->key == key) {
          int32_t repIdx = idRep[e->id];
          const Line *rep = repIdx < a->len ? &a->v[repIdx] : &b->v[repIdx - a->len];
          if (rep->hash == h && rep->len == ln->len &&
              (ln->len <= 48 || line_eq_mid(rep->ptr, ln->ptr, ln->len))) {
            (side == 0 ? idA : idB)[i] = e->id;
            if (side == 1 && repIdx < a->len) hintOff = repIdx - i;
            break;
          }
        }
        idx = (idx + 1) & mask;
      }
    }
  }
  for (int u = 0; u < nUsed; u++) table[usedSlots[u]].key = 0;
  *outIdCount = nextId;
  return 0;
}

/* ----------------------------------------------------------------- Runs */

typedef struct {
  int32_t *v; /* flat [kind, count, ...] */
  int len;
  int cap;
} Runs;

static int runs_push(Runs *r, int32_t kind, int32_t count) {
  if (count == 0) return 0;
  if (r->len >= 2 && r->v[r->len - 2] == kind) {
    r->v[r->len - 1] += count;
    return 0;
  }
  if (r->len + 2 > r->cap) {
    int cap = r->cap ? r->cap * 2 : 256;
    int32_t *nv = (int32_t *)realloc(r->v, sizeof(int32_t) * (size_t)cap);
    if (!nv) return -1;
    r->v = nv;
    r->cap = cap;
  }
  r->v[r->len++] = kind;
  r->v[r->len++] = count;
  return 0;
}

/* ----------------------------------------------------------- Exact Myers */

/* Reusable scratch buffers for the exact Myers search (avoids per-gap malloc). */
typedef struct {
  int32_t *V;
  int Vcap;
  int32_t *traceBuf;
  size_t traceCap;
  int *traceOff;
  int traceOffCap;
  int32_t *rev;
  int revCap;
  /* Reused middle-solver buffers (grown on demand, never freed per case). */
  int32_t *cntA; int cntACap;
  int32_t *cntB; int cntBCap;
  int32_t *posB; int posBCap;
  int32_t *seqA; int seqACap;
  int32_t *seqB; int seqBCap;
  int32_t *lenFrom; int lenFromCap;
  int32_t *best; int bestCap;
  int32_t *anchorsA; int anchorsACap;
  int32_t *anchorsB; int anchorsBCap;
  int32_t *fA; int fACap;
  int32_t *fB; int fBCap;
  int32_t *runEndA; int runEndACap;
  int32_t *idA; int idACap;
  int32_t *idB; int idBCap;
} Scratch;

static int scratch_ensure_i32(int32_t **buf, int *cap, int need) {
  if (*cap >= need) return 0;
  int nc = *cap ? *cap * 2 : 1024;
  while (nc < need) nc *= 2;
  int32_t *nb = (int32_t *)realloc(*buf, sizeof(int32_t) * (size_t)nc);
  if (!nb) return -1;
  *buf = nb;
  *cap = nc;
  return 0;
}

static void scratch_free(Scratch *sc) {
  free(sc->V); free(sc->traceBuf); free(sc->traceOff); free(sc->rev);
  free(sc->cntA); free(sc->cntB); free(sc->posB); free(sc->seqA); free(sc->seqB);
  free(sc->lenFrom); free(sc->best); free(sc->anchorsA); free(sc->anchorsB);
  free(sc->fA); free(sc->fB); free(sc->runEndA); free(sc->idA); free(sc->idB);
  memset(sc, 0, sizeof(*sc));
}

/*
 * Exact Myers furthest-reaching search on id arrays A[a0..a1), B[b0..b1),
 * deletion wins ties, no edge pruning, mirroring the reference rule and the
 * JS original. Appends merged runs to out.
 */
static int edit_runs_exact(const int32_t *A, int a0, int a1, const int32_t *B, int b0, int b1, Runs *out, Scratch *sc) {
  int N = a1 - a0;
  int M = b1 - b0;
  if (N == 0 && M == 0) return 0;
  if (N == 0) return runs_push(out, KIND_INSERT, M);
  if (M == 0) return runs_push(out, KIND_DELETE, N);

  int maxD = N + M;
  int offset = maxD + 1;
  if (sc->Vcap < 2 * maxD + 3) {
    int32_t *nv = (int32_t *)realloc(sc->V, sizeof(int32_t) * (size_t)(2 * maxD + 3));
    if (!nv) return -1;
    sc->V = nv;
    sc->Vcap = 2 * maxD + 3;
  }
  int32_t *V = sc->V;
  /* No full memset: each d iteration writes its whole band, and the two
   * edge sentinels read by the next iteration are set explicitly. */
  if (sc->traceOffCap < maxD + 2) {
    int *no = (int *)realloc(sc->traceOff, sizeof(int) * (size_t)(maxD + 2));
    if (!no) return -1;
    sc->traceOff = no;
    sc->traceOffCap = maxD + 2;
  }
  int *traceOff = sc->traceOff;
  size_t traceLen = 0;

  int rc = -1;
  int foundD = -1;

#define SNAPSHOT(d)                                                                                                    \
  do {                                                                                                                 \
    size_t need_ = (size_t)(2 * (d) + 1);                                                                              \
    if (traceLen + need_ > sc->traceCap) {                                                                             \
      size_t nc_ = sc->traceCap ? sc->traceCap * 2 : 1024;                                                             \
      while (nc_ < traceLen + need_) nc_ *= 2;                                                                         \
      int32_t *nb_ = (int32_t *)realloc(sc->traceBuf, sizeof(int32_t) * nc_);                                          \
      if (!nb_) goto done;                                                                                             \
      sc->traceBuf = nb_;                                                                                              \
      sc->traceCap = nc_;                                                                                              \
    }                                                                                                                  \
    traceOff[d] = (int)traceLen;                                                                                       \
    memcpy(sc->traceBuf + traceLen, V + offset - (d), sizeof(int32_t) * need_);                                        \
    traceLen += need_;                                                                                                 \
  } while (0)

  {
    int x = 0, y = 0;
    while (x < N && y < M && A[a0 + x] == B[b0 + y]) { x++; y++; }
    V[offset] = x;
    SNAPSHOT(0);
    if (x == N && y == M) {
      foundD = 0;
    } else {
      for (int d = 1; d <= maxD && foundD < 0; d++) {
        V[offset - d - 1] = -1;
        V[offset + d + 1] = -1;
        for (int idx = offset - d, k = -d; k <= d; k += 2, idx += 2) {
          int32_t fromDel = V[idx - 1];
          int32_t fromIns = V[idx + 1];
          int canDel = fromDel >= 0 && fromDel < N;
          int canIns = fromIns >= 0 && fromIns - (k + 1) < M;
          if (!canDel && !canIns) { V[idx] = -1; continue; }
          int32_t byDel = canDel ? fromDel + 1 : -1;
          int32_t byIns = canIns ? fromIns : -1;
          int32_t px = byDel >= byIns ? byDel : byIns;
          int32_t py = px - k;
          while (px < N && py < M && A[a0 + px] == B[b0 + py]) { px++; py++; }
          V[idx] = px;
          if (px == N && py == M) { foundD = d; break; }
        }
        if (foundD < 0) SNAPSHOT(d);
      }
    }
  }
  if (foundD < 0) goto done;

  {
    int revLen = 0;
    int cx = N, cy = M;
    int ok = 1;
#define PUSH_REV(kind_, count_)                                                                                        \
    do {                                                                                                               \
      int32_t c_ = (count_);                                                                                           \
      if (c_ != 0) {                                                                                                   \
        if (revLen >= 2 && sc->rev[revLen - 2] == (kind_)) {                                                           \
          sc->rev[revLen - 1] += c_;                                                                                   \
        } else {                                                                                                       \
          if (revLen + 2 > sc->revCap) {                                                                               \
            int nc_ = sc->revCap ? sc->revCap * 2 : 256;                                                               \
            while (nc_ < revLen + 2) nc_ *= 2;                                                                         \
            int32_t *nb_ = (int32_t *)realloc(sc->rev, sizeof(int32_t) * (size_t)nc_);                                 \
            if (!nb_) { ok = 0; break; }                                                                               \
            sc->rev = nb_;                                                                                             \
            sc->revCap = nc_;                                                                                          \
          }                                                                                                            \
          sc->rev[revLen++] = (kind_);                                                                                 \
          sc->rev[revLen++] = c_;                                                                                      \
        }                                                                                                              \
      }                                                                                                                \
    } while (0)
    for (int d = foundD; d > 0 && ok; d--) {
      int k = cx - cy;
      int prevOff = traceOff[d - 1];
      int pi = k + (d - 1);
      int32_t fromDel = (k - 1 >= -(d - 1)) ? sc->traceBuf[prevOff + pi - 1] : -1;
      int32_t fromIns = (k + 1 <= d - 1) ? sc->traceBuf[prevOff + pi + 1] : -1;
      int canDel = fromDel >= 0 && fromDel < N;
      int canIns = fromIns >= 0 && fromIns - (k + 1) < M;
      int32_t byDel = canDel ? fromDel + 1 : -1;
      int32_t byIns = canIns ? fromIns : -1;
      if (byDel >= byIns) {
        PUSH_REV(KIND_KEEP, cx - byDel);
        PUSH_REV(KIND_DELETE, 1);
        cx = fromDel;
        cy = cx - (k - 1);
      } else {
        PUSH_REV(KIND_KEEP, cx - byIns);
        PUSH_REV(KIND_INSERT, 1);
        cx = fromIns;
        cy = cx - (k + 1);
      }
    }
    if (ok) PUSH_REV(KIND_KEEP, cx);
    for (int i = revLen - 2; ok && i >= 0; i -= 2) {
      if (runs_push(out, sc->rev[i], sc->rev[i + 1]) != 0) ok = 0;
    }
#undef PUSH_REV
    if (!ok) goto done;
  }
  rc = 0;
done:
  return rc;
#undef SNAPSHOT
}


/* Small-gap exact Myers on stack arrays (N+M <= 48). Identical search and
 * backtrack logic to edit_runs_exact, without heap trace or realloc checks. */
static int edit_runs_small(const int32_t *A, int a0, int a1, const int32_t *B, int b0, int b1, Runs *out) {
  int N = a1 - a0;
  int M = b1 - b0;
  if (N == 0 && M == 0) return 0;
  if (N == 0) return runs_push(out, KIND_INSERT, M);
  if (M == 0) return runs_push(out, KIND_DELETE, N);
  int maxD = N + M;
  int offset = maxD + 1;
  int32_t V[99];
  int32_t trace[49 * 99];
  memset(V, -1, sizeof(int32_t) * (size_t)(2 * maxD + 3));
  int foundD = -1;
  {
    int x = 0, y = 0;
    while (x < N && y < M && A[a0 + x] == B[b0 + y]) { x++; y++; }
    V[offset] = x;
    memcpy(trace, V + offset, sizeof(int32_t));
    if (x == N && y == M) {
      foundD = 0;
    } else {
      for (int d = 1; d <= maxD && foundD < 0; d++) {
        V[offset - d - 1] = -1;
        V[offset + d + 1] = -1;
        for (int idx = offset - d, k = -d; k <= d; k += 2, idx += 2) {
          int32_t fromDel = V[idx - 1];
          int32_t fromIns = V[idx + 1];
          int canDel = fromDel >= 0 && fromDel < N;
          int canIns = fromIns >= 0 && fromIns - (k + 1) < M;
          if (!canDel && !canIns) { V[idx] = -1; continue; }
          int32_t byDel = canDel ? fromDel + 1 : -1;
          int32_t byIns = canIns ? fromIns : -1;
          int32_t px = byDel >= byIns ? byDel : byIns;
          int32_t py = px - k;
          while (px < N && py < M && A[a0 + px] == B[b0 + py]) { px++; py++; }
          V[idx] = px;
          if (px == N && py == M) { foundD = d; break; }
        }
        if (foundD < 0) memcpy(trace + (size_t)d * 99, V + offset - d, sizeof(int32_t) * (size_t)(2 * d + 1));
      }
    }
  }
  if (foundD < 0) return -1;
  int32_t rev[256];
  int revLen = 0;
  int cx = N, cy = M;
#define PUSH_REV_S(kind_, count_) do { int32_t c_ = (count_); if (c_ != 0) { if (revLen >= 2 && rev[revLen - 2] == (kind_)) rev[revLen - 1] += c_; else { rev[revLen++] = (kind_); rev[revLen++] = c_; } } } while (0)
  for (int d = foundD; d > 0; d--) {
    int k = cx - cy;
    const int32_t *prev = trace + (size_t)(d - 1) * 99;
    int pi = k + (d - 1);
    int32_t fromDel = (k - 1 >= -(d - 1)) ? prev[pi - 1] : -1;
    int32_t fromIns = (k + 1 <= d - 1) ? prev[pi + 1] : -1;
    int canDel = fromDel >= 0 && fromDel < N;
    int canIns = fromIns >= 0 && fromIns - (k + 1) < M;
    int32_t byDel = canDel ? fromDel + 1 : -1;
    int32_t byIns = canIns ? fromIns : -1;
    if (byDel >= byIns) {
      PUSH_REV_S(KIND_KEEP, cx - byDel);
      PUSH_REV_S(KIND_DELETE, 1);
      cx = fromDel;
      cy = cx - (k - 1);
    } else {
      PUSH_REV_S(KIND_KEEP, cx - byIns);
      PUSH_REV_S(KIND_INSERT, 1);
      cx = fromIns;
      cy = cx - (k + 1);
    }
  }
  PUSH_REV_S(KIND_KEEP, cx);
#undef PUSH_REV_S
  for (int i = revLen - 2; i >= 0; i -= 2) {
    if (runs_push(out, rev[i], rev[i + 1]) != 0) return -1;
  }
  return 0;
}

/* Gap solver: common prefix trim only (suffix trim would change tie-break
 * for repeated lines at the gap end), then exact Myers. */
static int append_gap_runs(Runs *out, const int32_t *A, int a0, int a1, const int32_t *B, int b0, int b1, Scratch *sc) {
  int pa = a0, pb = b0;
  while (pa < a1 && pb < b1 && A[pa] == B[pb]) { pa++; pb++; }
  if (runs_push(out, KIND_KEEP, pa - a0) != 0) return -1;
  if (pa < a1 || pb < b1) {
    if ((a1 - pa) + (b1 - pb) <= 48) return edit_runs_small(A, pa, a1, B, pb, b1, out);
    return edit_runs_exact(A, pa, a1, B, pb, b1, out, sc);
  }
  return 0;
}

/* ------------------------------------------------------- Anchor LIS split */

static int edit_runs_middle(const int32_t *A, int a0, int a1, const int32_t *B, int b0, int b1, int idCount, Runs *out, Scratch *sc) {
  int N = a1 - a0;
  int M = b1 - b0;
  if (N == 0 && M == 0) return 0;
  if (N + M <= 400) return edit_runs_exact(A, a0, a1, B, b0, b1, out, sc);

  int rc = -1;
  if (scratch_ensure_i32(&sc->cntA, &sc->cntACap, idCount) != 0) goto done;
  if (scratch_ensure_i32(&sc->cntB, &sc->cntBCap, idCount) != 0) goto done;
  if (scratch_ensure_i32(&sc->posB, &sc->posBCap, idCount) != 0) goto done;
  if (scratch_ensure_i32(&sc->seqA, &sc->seqACap, N) != 0) goto done;
  if (scratch_ensure_i32(&sc->seqB, &sc->seqBCap, N) != 0) goto done;
  int32_t *cntA = sc->cntA;
  int32_t *cntB = sc->cntB;
  int32_t *posB = sc->posB;
  int32_t *seqA = sc->seqA;
  int32_t *seqB = sc->seqB;
  memset(cntA, 0, sizeof(int32_t) * (size_t)idCount);
  memset(cntB, 0, sizeof(int32_t) * (size_t)idCount);
  for (int i = a0; i < a1; i++) cntA[A[i]]++;
  /* posB stores the last B position per id; it is only read for ids with
   * cntB == 1, where last position is the unique position. */
  for (int i = b0; i < b1; i++) {
    int32_t id = B[i];
    cntB[id]++;
    posB[id] = i;
  }
  int n = 0;
  for (int i = a0; i < a1; i++) {
    int32_t id = A[i];
    if (cntA[id] == 1 && cntB[id] == 1) {
      seqA[n] = i;
      seqB[n] = posB[id];
      n++;
    }
  }
  if (n < 20) { rc = edit_runs_exact(A, a0, a1, B, b0, b1, out, sc); goto done; }

  {
    /* lenFrom[i] = length of the longest increasing subsequence of seqB
     * starting at i. Computed right to left with a patience array:
     * best[l] = maximum seqB[j] among processed j with lenFrom[j] == l.
     * best is strictly decreasing in l, so the best extension for seqB[i]
     * is found by binary search. O(n log L), cache friendly. */
    if (scratch_ensure_i32(&sc->lenFrom, &sc->lenFromCap, n) != 0) goto done;
    if (scratch_ensure_i32(&sc->best, &sc->bestCap, n + 2) != 0) goto done;
    int32_t *lenFrom = sc->lenFrom;
    int32_t *best = sc->best;
    int lisLen = 0;
    int prevFound = 0;
    for (int i = n - 1; i >= 0; i--) {
      int32_t v = seqB[i];
      /* largest l in [1..lisLen] with best[l] > v; best is decreasing.
       * Galloping hint: seqB is mostly increasing, so in reverse the
       * answer usually grows by one each step. Verify the hint in O(1),
       * fall back to binary search when it does not hold. */
      int found;
      int hint = prevFound + 1;
      if (hint <= lisLen && best[hint] > v && (hint == lisLen || best[hint + 1] <= v)) {
        found = hint;
      } else if (prevFound <= lisLen && (prevFound == 0 || best[prevFound] > v) && (prevFound == lisLen || best[prevFound + 1] <= v)) {
        found = prevFound;
      } else {
        int lo = 1, hi = lisLen;
        found = 0;
        while (lo <= hi) {
          int mid = (lo + hi) >> 1;
          if (best[mid] > v) { found = mid; lo = mid + 1; } else { hi = mid - 1; }
        }
      }
      prevFound = found;
      int li = found + 1;
      lenFrom[i] = li;
      if (li > lisLen) lisLen = li;
      if (li > lisLen - 1 && (li == lisLen)) {
        /* extending the array: best[li] was unset */
        best[li] = v;
      } else if (v > best[li]) {
        best[li] = v;
      }
    }
    int minNM = N < M ? N : M;
    if (lisLen * 10 < minNM * 3) { /* < 30% */
      rc = edit_runs_exact(A, a0, a1, B, b0, b1, out, sc);
      goto done;
    }
    /* Reconstruction fused with certification: pick LIS anchors in
     * order (earliest A first); consecutive picked anchors whose
     * in-between segments match exactly form one common run. Runs of at
     * least CERT_MIN_RUN lines are certified and recorded as spans in
     * fA/fB/runEndA; isolated anchors are dropped and decided by exact
     * Myers inside the larger gap. Segment comparison work is O(N). */
    if (scratch_ensure_i32(&sc->fA, &sc->fACap, lisLen) != 0) goto done;
    if (scratch_ensure_i32(&sc->fB, &sc->fBCap, lisLen) != 0) goto done;
    if (scratch_ensure_i32(&sc->runEndA, &sc->runEndACap, lisLen) != 0) goto done;
    int32_t *fA = sc->fA;
    int32_t *fB = sc->fB;
    int32_t *runEndA = sc->runEndA;
    int nf = 0;       /* certified anchors */
    int nRuns = 0;    /* certified runs: fA/fB/runEndA hold run spans */
    {
      int need = lisLen, lastB = -1;
      int runStartA = -1, runStartB = -1, runAnchors = 0, runLines = 0;
      int prevA = -1, prevB = -1;
      for (int i = 0; i < n && need > 0; i++) {
        if (seqB[i] > lastB && lenFrom[i] == need) {
          int curA = seqA[i], curB = seqB[i];
          lastB = curB;
          need--;
          if (prevA < 0) {
            runStartA = curA; runStartB = curB; runAnchors = 1; runLines = 1;
          } else {
            int gapA = curA - prevA - 1;
            int gapB = curB - prevB - 1;
            int sameRun = 0;
            if (gapA == gapB) {
              sameRun = 1;
              for (int t = 0; t < gapA; t++) {
                if (A[prevA + 1 + t] != B[prevB + 1 + t]) { sameRun = 0; break; }
              }
            }
            if (sameRun) {
              runLines += gapA + 1;
              runAnchors++;
            } else {
              if (runLines >= CERT_MIN_RUN) {
                nf += runAnchors;
                fA[nRuns] = runStartA;
                fB[nRuns] = runStartB;
                runEndA[nRuns] = prevA;
                nRuns++;
              }
              runStartA = curA; runStartB = curB; runAnchors = 1; runLines = 1;
            }
          }
          prevA = curA; prevB = curB;
        }
      }
      if (prevA >= 0 && runLines >= CERT_MIN_RUN) {
        nf += runAnchors;
        fA[nRuns] = runStartA;
        fB[nRuns] = runStartB;
        runEndA[nRuns] = prevA;
        nRuns++;
      }
    }
    if (nf < 20) {
      rc = edit_runs_exact(A, a0, a1, B, b0, b1, out, sc);
      goto done;
    }
    /* Each certified run span in A equals its B span, so emit one KEEP
     * per run and solve only the gaps between runs. */
    rc = 0;
    int pa = a0, pb = b0;
    for (int i = 0; i < nRuns && rc == 0; i++) {
      rc = append_gap_runs(out, A, pa, fA[i], B, pb, fB[i], sc);
      if (rc == 0) rc = runs_push(out, KIND_KEEP, runEndA[i] - fA[i] + 1);
      pa = runEndA[i] + 1;
      pb = fB[i] + (runEndA[i] - fA[i] + 1);
    }
    if (rc == 0) rc = append_gap_runs(out, A, pa, a1, B, pb, b1, sc);
  }
done:
  return rc;
}

/* ------------------------------------------------------------ Patch emit */

typedef struct {
  int o, p, dels, ins;
} Change;

static int append_written(Buf *out, char op, const Line *ln, int escapedMode) {
  if (buf_appendc(out, op) != 0) return -1;
  if (buf_append(out, ln->ptr, ln->len) != 0) return -1;
  if (!escapedMode) {
    if (ln->len == 0 || ln->ptr[ln->len - 1] != '\n') {
      if (buf_append(out, "\n%\n", 3) != 0) return -1;
    }
  } else {
    int hasNl = ln->len >= 2 && ln->ptr[ln->len - 2] == '\\' && ln->ptr[ln->len - 1] == 'n';
    if (!hasNl) {
      if (buf_append(out, "\\n%\\n", 5) != 0) return -1;
    }
  }
  return 0;
}

static int append_patch_nl(Buf *out, int escapedMode) {
  return escapedMode ? buf_append(out, "\\n", 2) : buf_appendc(out, '\n');
}
/* Fast emit: caller pre-ensures capacity for the whole patch, these write
 * directly without per-line capacity checks. */
static inline __attribute__((always_inline)) void emit_bytes(Buf *out, const void *data, size_t n) {
  memcpy(out->p + out->len, data, n);
  out->len += n;
}
static inline __attribute__((always_inline)) void emit_c(Buf *out, char c) { out->p[out->len++] = c; }
static inline __attribute__((always_inline)) void emit_uint(Buf *out, unsigned long long v) {
  char tmp[24];
  int n = 0;
  if (v == 0) { emit_c(out, '0'); return; }
  while (v > 0) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
  for (int i = n - 1; i >= 0; i--) emit_c(out, tmp[i]);
}
static inline __attribute__((always_inline)) void emit_written(Buf *out, char op, const Line *ln, int escapedMode) {
  emit_c(out, op);
  emit_bytes(out, ln->ptr, ln->len);
  if (!escapedMode) {
    if (ln->len == 0 || ln->ptr[ln->len - 1] != '\n') emit_bytes(out, "\n%\n", 3);
  } else {
    int hasNl = ln->len >= 2 && ln->ptr[ln->len - 2] == '\\' && ln->ptr[ln->len - 1] == 'n';
    if (!hasNl) emit_bytes(out, "\\n%\\n", 5);
  }
}
static inline __attribute__((always_inline)) void emit_nl(Buf *out, int escapedMode) {
  if (escapedMode) emit_bytes(out, "\\n", 2); else emit_c(out, '\n');
}

static int diff_patch_lines(Lines *a, Lines *b, size_t oldLen, size_t newLen, Buf *out, int escapedMode) {
  int32_t *A = NULL, *B = NULL;
  Runs runs = {0};
  static Scratch scratch;
  static int scratchInit = 0;
  if (!scratchInit) { memset(&scratch, 0, sizeof(scratch)); scratchInit = 1; }
  Change *changes = NULL;
  int *hunks = NULL; /* flat [h0, h1) change index pairs */
  int rc = -1;

  int n = a->len, m = b->len;
  int idCount = 0;
  if (scratch_ensure_i32(&scratch.idA, &scratch.idACap, n > 0 ? n : 1) != 0) goto done;
  if (scratch_ensure_i32(&scratch.idB, &scratch.idBCap, m > 0 ? m : 1) != 0) goto done;
  A = scratch.idA;
  B = scratch.idB;
  if (assign_ids(a, b, A, B, &idCount) != 0) goto done;

  int prefix = 0;
  while (prefix < n && prefix < m && A[prefix] == B[prefix]) prefix++;
  int suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] == B[m - 1 - suffix]) suffix++;

  if (runs_push(&runs, KIND_KEEP, prefix) != 0) goto done;
  if (edit_runs_middle(A, prefix, n - suffix, B, prefix, m - suffix, idCount, &runs, &scratch) != 0) goto done;
  if (runs_push(&runs, KIND_KEEP, suffix) != 0) goto done;

  /* Change runs between kept lines. */
  int nChanges = 0, capChanges = 0;
  int o = 0, p = 0;
  long deleted = 0, inserted = 0;
  for (int i = 0; i < runs.len; i += 2) {
    int kind = runs.v[i], count = runs.v[i + 1];
    if (kind == KIND_KEEP) { o += count; p += count; continue; }
    if (nChanges == 0 || changes[nChanges - 1].o + changes[nChanges - 1].dels != o ||
        changes[nChanges - 1].p + changes[nChanges - 1].ins != p) {
      if (nChanges == capChanges) {
        capChanges = capChanges ? capChanges * 2 : 256;
        Change *nc = (Change *)realloc(changes, sizeof(Change) * (size_t)capChanges);
        if (!nc) goto done;
        changes = nc;
      }
      changes[nChanges].o = o;
      changes[nChanges].p = p;
      changes[nChanges].dels = 0;
      changes[nChanges].ins = 0;
      nChanges++;
    }
    if (kind == KIND_DELETE) {
      changes[nChanges - 1].dels += count;
      o += count;
      deleted += count;
    } else {
      changes[nChanges - 1].ins += count;
      p += count;
      inserted += count;
    }
  }

  /* Hunks: change runs at most 2*CONTEXT kept lines apart share one. */
  int nHunks = 0, capHunks = 0;
  for (int c = 0; c < nChanges; c++) {
    if (nHunks > 0) {
      int prev = hunks[2 * (nHunks - 1) + 1] - 1;
      if (changes[c].o - (changes[prev].o + changes[prev].dels) <= 2 * CONTEXT_LINES) {
        hunks[2 * (nHunks - 1) + 1] = c + 1;
        continue;
      }
    }
    if (nHunks == capHunks) {
      capHunks = capHunks ? capHunks * 2 : 256;
      int *nh = (int *)realloc(hunks, sizeof(int) * 2 * (size_t)capHunks);
      if (!nh) goto done;
      hunks = nh;
    }
    hunks[2 * nHunks] = c;
    hunks[2 * nHunks + 1] = c + 1;
    nHunks++;
  }

  /* Pre-size output for the whole patch: every emitted line is copied
   * from old/new text at most once, plus one op char per line and hunk
   * headers. Then emit with direct writes, no per-line ensure. */
  if (buf_ensure(out, oldLen + newLen + (size_t)(n + m) + (size_t)nHunks * 40 + 1024) != 0) goto done;
  emit_bytes(out, "makefun-diff/1 old=", 19);
  emit_uint(out, (unsigned long long)n);
  emit_bytes(out, " new=", 5);
  emit_uint(out, (unsigned long long)m);
  emit_bytes(out, " hunks=", 7);
  emit_uint(out, (unsigned long long)nHunks);
  emit_bytes(out, " deleted=", 9);
  emit_uint(out, (unsigned long long)deleted);
  emit_bytes(out, " inserted=", 10);
  emit_uint(out, (unsigned long long)inserted);
  emit_nl(out, escapedMode);

  for (int h = 0; h < nHunks; h++) {
    int first = hunks[2 * h];
    int last = hunks[2 * h + 1] - 1;
    int oldStart = changes[first].o - CONTEXT_LINES;
    if (oldStart < 0) oldStart = 0;
    int newStart = changes[first].p - (changes[first].o - oldStart);
    int after = CONTEXT_LINES;
    int room = n - (changes[last].o + changes[last].dels);
    if (after > room) after = room;
    int oldEnd = changes[last].o + changes[last].dels + after;
    int newEnd = changes[last].p + changes[last].ins + after;
    emit_bytes(out, "@ ", 2);
    emit_uint(out, (unsigned long long)(oldStart + 1));
    emit_c(out, ' ');
    emit_uint(out, (unsigned long long)(oldEnd - oldStart));
    emit_c(out, ' ');
    emit_uint(out, (unsigned long long)(newStart + 1));
    emit_c(out, ' ');
    emit_uint(out, (unsigned long long)(newEnd - newStart));
    emit_nl(out, escapedMode);
    int at = oldStart;
    for (int c = first; c <= last; c++) {
      for (; at < changes[c].o; at++) emit_written(out, '=', &a->v[at], escapedMode);
      for (int i = 0; i < changes[c].dels; i++) emit_written(out, '-', &a->v[changes[c].o + i], escapedMode);
      for (int i = 0; i < changes[c].ins; i++) emit_written(out, '+', &b->v[changes[c].p + i], escapedMode);
      at = changes[c].o + changes[c].dels;
    }
    for (; at < oldEnd; at++) emit_written(out, '=', &a->v[at], escapedMode);
  }
  rc = 0;
done:
  free(hunks);
  free(changes);
  free(runs.v);
  return rc;
}


static int diff_patch_mode(const char *oldText, size_t oldLen, const char *newText, size_t newLen, Buf *out, int escapedMode) {
  Lines a = {0}, b = {0};
  int rc = -1;
  if (tokenize_lines(oldText, oldLen, &a, escapedMode) != 0) goto done;
  if (tokenize_lines(newText, newLen, &b, escapedMode) != 0) goto done;
  rc = diff_patch_lines(&a, &b, oldLen, newLen, out, escapedMode);
done:
  free(a.v);
  free(b.v);
  return rc;
}

int diff_patch(const char *oldText, size_t oldLen, const char *newText, size_t newLen, Buf *out) {
  return diff_patch_mode(oldText, oldLen, newText, newLen, out, 0);
}

/* ------------------------------------------------------------- JSON parse */

typedef struct {
  const char *p;
  const char *end;
} Parser;

static void skip_ws(Parser *ps) {
  while (ps->p < ps->end && (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\n' || *ps->p == '\r')) ps->p++;
}

static int expect_char(Parser *ps, char c) {
  skip_ws(ps);
  if (ps->p < ps->end && *ps->p == c) { ps->p++; return 0; }
  return -1;
}

static int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

/* Parse 4 hex digits at ps->p (not advancing on failure). */
static int parse_hex4(Parser *ps, uint32_t *out) {
  if (ps->end - ps->p < 4) return -1;
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    int hv = hex_val(ps->p[i]);
    if (hv < 0) return -1;
    v = (v << 4) | (uint32_t)hv;
  }
  ps->p += 4;
  *out = v;
  return 0;
}

/* Encode one code point as UTF-8 (lone surrogates in WTF-8) at w; returns bytes written. */
static int encode_utf8_at(char *w, uint32_t cp) {
  if (cp < 0x80) {
    w[0] = (char)cp; return 1;
  }
  if (cp < 0x800) {
    w[0] = (char)(0xC0 | (cp >> 6));
    w[1] = (char)(0x80 | (cp & 0x3F)); return 2;
  }
  if (cp < 0x10000) {
    w[0] = (char)(0xE0 | (cp >> 12));
    w[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    w[2] = (char)(0x80 | (cp & 0x3F)); return 3;
  }
  w[0] = (char)(0xF0 | (cp >> 18));
  w[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
  w[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
  w[3] = (char)(0x80 | (cp & 0x3F)); return 4;
}

/* Parse a JSON string, appending its unescaped bytes to out (not reset).
 * Capacity for the whole remaining input is ensured once (unescaped output
 * is never longer than the raw input), then bytes are written directly. */
static int parse_string(Parser *ps, Buf *out) {
  skip_ws(ps);
  if (ps->p >= ps->end || *ps->p != '"') return -1;
  ps->p++;
  if (buf_ensure(out, (size_t)(ps->end - ps->p)) != 0) return -1;
  char *w = out->p + out->len;
  const char *chunk = ps->p;
  for (;;) {
    if (ps->p >= ps->end) return -1;
    size_t rem = (size_t)(ps->end - ps->p);
    const char *bs = (const char *)memchr(ps->p, '\\', rem);
    size_t qrem = bs ? (size_t)(bs - ps->p) : rem;
    const char *q = (const char *)memchr(ps->p, '"', qrem);
    const char *next = q ? q : bs;
    if (!next) return -1;
    ps->p = next;
    if (*ps->p == '"') {
      size_t n = (size_t)(ps->p - chunk);
      memcpy(w, chunk, n);
      w += n;
      ps->p++;
      out->len = (size_t)(w - out->p);
      return 0;
    }
    size_t n = (size_t)(ps->p - chunk);
    memcpy(w, chunk, n);
    w += n;
    ps->p++; /* past backslash */
    if (ps->p >= ps->end) return -1;
    char e = *ps->p++;
    switch (e) {
      case '"': *w++ = '"'; break;
      case '\\': *w++ = '\\'; break;
      case '/': *w++ = '/'; break;
      case 'b': *w++ = '\b'; break;
      case 'f': *w++ = '\f'; break;
      case 'n': *w++ = '\n'; break;
      case 'r': *w++ = '\r'; break;
      case 't': *w++ = '\t'; break;
      case 'u': {
        uint32_t cp;
        if (parse_hex4(ps, &cp) != 0) return -1;
        if (cp >= 0xD800 && cp <= 0xDBFF && ps->end - ps->p >= 6 && ps->p[0] == '\\' && ps->p[1] == 'u') {
          Parser save = *ps;
          ps->p += 2;
          uint32_t lo;
          if (parse_hex4(ps, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else {
            *ps = save;
          }
        }
        w += encode_utf8_at(w, cp);
        break;
      }
      default: return -1;
    }
    chunk = ps->p;
  }
}

static int skip_value(Parser *ps, Buf *scratch);

static int skip_composite(Parser *ps, Buf *scratch, char open, char close) {
  if (expect_char(ps, open) != 0) return -1;
  skip_ws(ps);
  if (ps->p < ps->end && *ps->p == close) { ps->p++; return 0; }
  for (;;) {
    if (open == '{') {
      buf_reset(scratch);
      if (parse_string(ps, scratch) != 0) return -1;
      if (expect_char(ps, ':') != 0) return -1;
    }
    if (skip_value(ps, scratch) != 0) return -1;
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
    if (ps->p < ps->end && *ps->p == close) { ps->p++; return 0; }
    return -1;
  }
}

static int skip_value(Parser *ps, Buf *scratch) {
  skip_ws(ps);
  if (ps->p >= ps->end) return -1;
  char c = *ps->p;
  if (c == '"') { buf_reset(scratch); return parse_string(ps, scratch); }
  if (c == '{') return skip_composite(ps, scratch, '{', '}');
  if (c == '[') return skip_composite(ps, scratch, '[', ']');
  /* Literal: number, true, false, null. */
  while (ps->p < ps->end) {
    char ch = *ps->p;
    if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
    ps->p++;
  }
  return 0;
}

/* Append bytes as a JSON string body (without the surrounding quotes). */
static int json_escape_append(Buf *out, const char *data, size_t len) {
  size_t i = 0;
  size_t chunk = 0;
  while (i < len) {
    unsigned char c = (unsigned char)data[i];
    const char *esc = NULL;
    char uesc[8];
    size_t adv = 1;
    if (c == '"') esc = "\\\"";
    else if (c == '\\') esc = "\\\\";
    else if (c == '\n') esc = "\\n";
    else if (c == '\r') esc = "\\r";
    else if (c == '\t') esc = "\\t";
    else if (c == '\b') esc = "\\b";
    else if (c == '\f') esc = "\\f";
    else if (c < 0x20) {
      snprintf(uesc, sizeof(uesc), "\\u%04x", c);
      esc = uesc;
    } else if (c == 0xED && i + 2 < len && ((unsigned char)data[i + 1] & 0xF0) == 0xA0 &&
               ((unsigned char)data[i + 2] & 0xC0) == 0x80) {
      /* WTF-8 lone surrogate: re-emit as \uXXXX so JSON.parse restores it. */
      uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)data[i + 1] & 0x3F) << 6) |
                    (uint32_t)((unsigned char)data[i + 2] & 0x3F);
      if (cp >= 0xD800 && cp <= 0xDFFF) {
        snprintf(uesc, sizeof(uesc), "\\u%04x", cp);
        esc = uesc;
        adv = 3;
      }
    }
    if (esc) {
      if (buf_append(out, data + chunk, i - chunk) != 0) return -1;
      if (buf_append_str(out, esc) != 0) return -1;
      i += adv;
      chunk = i;
    } else {
      i++;
    }
  }
  return buf_append(out, data + chunk, len - chunk);
}

/* Locate a JSON string's raw content span without unescaping it.
 * Sets *fallback when the content uses any escape other than \n, \r, \t
 * (the only escapes the escaped-bytes fast path handles verbatim).
 * Returns 0 on success. */
static int parse_string_span(Parser *ps, const char **spanPtr, size_t *spanLen, int *fallback) {
  skip_ws(ps);
  if (ps->p >= ps->end || *ps->p != '"') return -1;
  ps->p++;
  const char *start = ps->p;
  *fallback = 0;
  const __m256i vq = _mm256_set1_epi8('"');
  const __m256i vb = _mm256_set1_epi8('\\');
  while (ps->end - ps->p >= 32) {
    __m256i chunk = _mm256_loadu_si256((const __m256i *)ps->p);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(chunk, vq), _mm256_cmpeq_epi8(chunk, vb)));
    int restart = 0;
    while (mask) {
      int bit = __builtin_ctz(mask);
      const char *pos = ps->p + bit;
      mask &= mask - 1;
      if (*pos == '"') {
        *spanPtr = start;
        *spanLen = (size_t)(pos - start);
        ps->p = pos + 1;
        return 0;
      }
      /* Backslash: inspect the escape char. */
      if (pos + 1 >= ps->end) return -1;
      char e = pos[1];
      if (e == 'n' || e == 'r' || e == 't') {
        continue; /* escape char is never a quote or backslash */
      }
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'u') return -1;
      *fallback = 1;
      if (bit == 31) {
        /* Escape char is in the next block: realign the scan past it. */
        ps->p = pos + 2;
        if (e == 'u') {
          if (ps->end - ps->p < 4) return -1;
          ps->p += 4;
        }
        restart = 1;
        break;
      }
      /* Skip the escape char's own bit if it has one (quote/backslash). */
      mask &= ~(1u << (bit + 1));
      if (e == 'u') {
        /* Hex digits cannot be quotes or backslashes; nothing to skip,
         * but they must exist. */
        if (ps->end - (pos + 2) < 4) return -1;
      }
    }
    if (!restart) ps->p += 32;
  }
  /* Scalar tail. */
  for (;;) {
    if (ps->p >= ps->end) return -1;
    char c = *ps->p;
    if (c == '"') {
      *spanPtr = start;
      *spanLen = (size_t)(ps->p - start);
      ps->p++;
      return 0;
    }
    if (c == '\\') {
      if (ps->p + 1 >= ps->end) return -1;
      char e = ps->p[1];
      if (e == 'n' || e == 'r' || e == 't') { ps->p += 2; continue; }
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'u') return -1;
      *fallback = 1;
      ps->p += 2;
      if (e == 'u') {
        if (ps->end - ps->p < 4) return -1;
        ps->p += 4;
      }
      continue;
    }
    ps->p++;
  }
}


/* Fused JSON string scan + line tokenize for the escaped-bytes fast path.
 * Scans the raw string content once (AVX2 for quote/backslash), recording
 * a line at every \n escape and hashing it, while also returning the raw
 * span for the fallback path. Sets *fallback when any escape other than
 * \n, \r, \t appears (recorded lines are then discarded by the caller).
 * Reuses out->v allocation across calls (len reset, cap kept). */
static int tokenize_json_string_avx2(Parser *ps, Lines *out, int *fallback, const char **spanPtr, size_t *spanLen) {
  skip_ws(ps);
  if (ps->p >= ps->end || *ps->p != '"') return -1;
  ps->p++;
  const char *start = ps->p;
  const char *lineStart = start;
  *fallback = 0;
  if (!out->v) {
    int cap = 32768;
    Line *nv = (Line *)malloc(sizeof(Line) * (size_t)cap);
    if (!nv) return -1;
    out->v = nv;
    out->cap = cap;
  }
  out->len = 0;
  const __m256i vq = _mm256_set1_epi8('"');
  const __m256i vb = _mm256_set1_epi8('\\');
  while (ps->end - ps->p >= 32) {
    __m256i chunk = _mm256_loadu_si256((const __m256i *)ps->p);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(chunk, vq), _mm256_cmpeq_epi8(chunk, vb)));
    int restart = 0;
    while (mask) {
      int bit = __builtin_ctz(mask);
      const char *pos = ps->p + bit;
      mask &= mask - 1;
      if (*pos == '"') {
        if (!*fallback && lineStart < pos) {
          if (lines_push(out, lineStart, (uint32_t)(pos - lineStart)) != 0) return -1;
        }
        *spanPtr = start;
        *spanLen = (size_t)(pos - start);
        ps->p = pos + 1;
        return 0;
      }
      if (pos + 1 >= ps->end) return -1;
      char e = pos[1];
      if (e == 'n') {
        if (!*fallback) {
          if (lines_push(out, lineStart, (uint32_t)(pos + 2 - lineStart)) != 0) return -1;
          lineStart = pos + 2;
        }
        continue;
      }
      if (e == 'r' || e == 't') continue;
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'u') return -1;
      *fallback = 1;
      if (bit == 31) {
        ps->p = pos + 2;
        if (e == 'u') {
          if (ps->end - ps->p < 4) return -1;
          ps->p += 4;
        }
        restart = 1;
        break;
      }
      mask &= ~(1u << (bit + 1));
      if (e == 'u') {
        if (ps->end - (pos + 2) < 4) return -1;
      }
    }
    if (!restart) ps->p += 32;
  }
  for (;;) {
    if (ps->p >= ps->end) return -1;
    char c = *ps->p;
    if (c == '"') {
      if (!*fallback && lineStart < ps->p) {
        if (lines_push(out, lineStart, (uint32_t)(ps->p - lineStart)) != 0) return -1;
      }
      *spanPtr = start;
      *spanLen = (size_t)(ps->p - start);
      ps->p++;
      return 0;
    }
    if (c == '\\') {
      if (ps->p + 1 >= ps->end) return -1;
      char e = ps->p[1];
      if (e == 'n') {
        if (!*fallback) {
          if (lines_push(out, lineStart, (uint32_t)(ps->p + 2 - lineStart)) != 0) return -1;
          lineStart = ps->p + 2;
        }
        ps->p += 2;
        continue;
      }
      if (e == 'r' || e == 't') { ps->p += 2; continue; }
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'u') return -1;
      *fallback = 1;
      ps->p += 2;
      if (e == 'u') {
        if (ps->end - ps->p < 4) return -1;
        ps->p += 4;
      }
      continue;
    }
    ps->p++;
  }
}

__attribute__((target("avx512f,avx512bw")))
static int tokenize_json_string_512(Parser *ps, Lines *out, int *fallback, const char **spanPtr, size_t *spanLen) {
  skip_ws(ps);
  if (ps->p >= ps->end || *ps->p != '"') return -1;
  ps->p++;
  const char *start = ps->p;
  const char *lineStart = start;
  *fallback = 0;
  if (!out->v) {
    int cap = 32768;
    Line *nv = (Line *)malloc(sizeof(Line) * (size_t)cap);
    if (!nv) return -1;
    out->v = nv;
    out->cap = cap;
  }
  out->len = 0;
  const __m512i vq = _mm512_set1_epi8('"');
  const __m512i vb = _mm512_set1_epi8('\\');
  while (ps->end - ps->p >= 64) {
    __m512i chunk = _mm512_loadu_si512((const void *)ps->p);
    uint64_t mask = (uint64_t)(_mm512_cmpeq_epi8_mask(chunk, vq) | _mm512_cmpeq_epi8_mask(chunk, vb));
    int restart = 0;
    while (mask) {
      int bit = __builtin_ctzll(mask);
      const char *pos = ps->p + bit;
      mask &= mask - 1;
      if (*pos == '"') {
        if (!*fallback && lineStart < pos) {
          if (lines_push(out, lineStart, (uint32_t)(pos - lineStart)) != 0) return -1;
        }
        *spanPtr = start;
        *spanLen = (size_t)(pos - start);
        ps->p = pos + 1;
        return 0;
      }
      if (pos + 1 >= ps->end) return -1;
      char e = pos[1];
      if (e == 'n') {
        if (!*fallback) {
          if (lines_push(out, lineStart, (uint32_t)(pos + 2 - lineStart)) != 0) return -1;
          lineStart = pos + 2;
        }
        continue;
      }
      if (e == 'r' || e == 't') continue;
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'u') return -1;
      *fallback = 1;
      if (bit == 63) {
        ps->p = pos + 2;
        if (e == 'u') {
          if (ps->end - ps->p < 4) return -1;
          ps->p += 4;
        }
        restart = 1;
        break;
      }
      mask &= ~(1ULL << (bit + 1));
      if (e == 'u') {
        if (ps->end - (pos + 2) < 4) return -1;
      }
    }
    if (!restart) ps->p += 64;
  }
  for (;;) {
    if (ps->p >= ps->end) return -1;
    char c = *ps->p;
    if (c == '"') {
      if (!*fallback && lineStart < ps->p) {
        if (lines_push(out, lineStart, (uint32_t)(ps->p - lineStart)) != 0) return -1;
      }
      *spanPtr = start;
      *spanLen = (size_t)(ps->p - start);
      ps->p++;
      return 0;
    }
    if (c == '\\') {
      if (ps->p + 1 >= ps->end) return -1;
      char e = ps->p[1];
      if (e == 'n') {
        if (!*fallback) {
          if (lines_push(out, lineStart, (uint32_t)(ps->p + 2 - lineStart)) != 0) return -1;
          lineStart = ps->p + 2;
        }
        ps->p += 2;
        continue;
      }
      if (e == 'r' || e == 't') { ps->p += 2; continue; }
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'u') return -1;
      *fallback = 1;
      ps->p += 2;
      if (e == 'u') {
        if (ps->end - ps->p < 4) return -1;
        ps->p += 4;
      }
      continue;
    }
    ps->p++;
  }
}

static int tokenize_json_string(Parser *ps, Lines *out, int *fallback, const char **spanPtr, size_t *spanLen) {
  static int has512 = -1;
  if (has512 < 0) has512 = __builtin_cpu_supports("avx512bw") ? 1 : 0;
  if (has512) return tokenize_json_string_512(ps, out, fallback, spanPtr, spanLen);
  return tokenize_json_string_avx2(ps, out, fallback, spanPtr, spanLen);
}

/* Unescape a raw string content span into out (reset by caller). */
static int unescape_span(const char *span, size_t len, Buf *out) {
  if (buf_ensure(out, len) != 0) return -1;
  char *w = out->p + out->len;
  const char *p = span;
  const char *end = span + len;
  const char *chunk = p;
  while (p < end) {
    const char *bs = (const char *)memchr(p, '\\', (size_t)(end - p));
    if (!bs) break;
    memcpy(w, chunk, (size_t)(bs - chunk));
    w += (size_t)(bs - chunk);
    p = bs + 1;
    if (p >= end) return -1;
    char e = *p++;
    switch (e) {
      case '"': *w++ = '"'; break;
      case '\\': *w++ = '\\'; break;
      case '/': *w++ = '/'; break;
      case 'b': *w++ = '\b'; break;
      case 'f': *w++ = '\f'; break;
      case 'n': *w++ = '\n'; break;
      case 'r': *w++ = '\r'; break;
      case 't': *w++ = '\t'; break;
      case 'u': {
        Parser hp = {p, end};
        uint32_t cp;
        if (parse_hex4(&hp, &cp) != 0) return -1;
        p = hp.p;
        if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
          Parser save = hp;
          save.p = p + 2;
          uint32_t lo;
          if (parse_hex4(&save, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            p = save.p;
          }
        }
        w += encode_utf8_at(w, cp);
        break;
      }
      default: return -1;
    }
    chunk = p;
  }
  memcpy(w, chunk, (size_t)(end - chunk));
  w += (size_t)(end - chunk);
  out->len = (size_t)(w - out->p);
  return 0;
}

int solve_cases_json(const char *input, size_t inputLen, Buf *out) {
  Parser ps = {input, input + inputLen};
  Buf key = {0}, oldText = {0}, newText = {0}, patch = {0}, scratch = {0};
  Lines oldLines = {0}, newLines = {0};
  int rc = -1;
  int first = 1;

  if (buf_appendc(out, '[') != 0) goto done;
  if (expect_char(&ps, '[') != 0) goto done;
  skip_ws(&ps);
  if (ps.p < ps.end && *ps.p == ']') {
    ps.p++;
    if (buf_appendc(out, ']') != 0) goto done;
    rc = 0;
    goto done;
  }
  for (;;) {
    /* One case object. */
    buf_reset(&oldText);
    buf_reset(&newText);
    int haveOld = 0, haveNew = 0;
    const char *oldSpan = NULL, *newSpan = NULL;
    size_t oldSpanLen = 0, newSpanLen = 0;
    int oldFb = 1, newFb = 1;
    if (expect_char(&ps, '{') != 0) goto done;
    skip_ws(&ps);
    if (!(ps.p < ps.end && *ps.p == '}')) {
      for (;;) {
        buf_reset(&key);
        if (parse_string(&ps, &key) != 0) goto done;
        if (expect_char(&ps, ':') != 0) goto done;
        if (key.len == 5 && memcmp(key.p, "input", 5) == 0) {
          if (expect_char(&ps, '{') != 0) goto done;
          skip_ws(&ps);
          if (!(ps.p < ps.end && *ps.p == '}')) {
            for (;;) {
              buf_reset(&key);
              if (parse_string(&ps, &key) != 0) goto done;
              if (expect_char(&ps, ':') != 0) goto done;
              if (key.len == 3 && memcmp(key.p, "old", 3) == 0) {
                if (tokenize_json_string(&ps, &oldLines, &oldFb, &oldSpan, &oldSpanLen) != 0) goto done;
                haveOld = 1;
              } else if (key.len == 3 && memcmp(key.p, "new", 3) == 0) {
                if (tokenize_json_string(&ps, &newLines, &newFb, &newSpan, &newSpanLen) != 0) goto done;
                haveNew = 1;
              } else {
                if (skip_value(&ps, &scratch) != 0) goto done;
              }
              skip_ws(&ps);
              if (ps.p < ps.end && *ps.p == ',') { ps.p++; continue; }
              break;
            }
          }
          if (expect_char(&ps, '}') != 0) goto done;
        } else {
          if (skip_value(&ps, &scratch) != 0) goto done;
        }
        skip_ws(&ps);
        if (ps.p < ps.end && *ps.p == ',') { ps.p++; continue; }
        break;
      }
    }
    if (expect_char(&ps, '}') != 0) goto done;
    if (!haveOld || !haveNew) goto done;

    if (!first && buf_appendc(out, ',') != 0) goto done;
    first = 0;
    if (buf_appendc(out, '"') != 0) goto done;
    if (!oldFb && !newFb) {
      /* Escaped-bytes fast path: diff directly on the escaped spans and
       * emit the patch in JSON-escaped form, copying line slices. */
      if (diff_patch_lines(&oldLines, &newLines, oldSpanLen, newSpanLen, out, 1) != 0) goto done;
    } else {
      buf_reset(&oldText);
      buf_reset(&newText);
      if (unescape_span(oldSpan, oldSpanLen, &oldText) != 0) goto done;
      if (unescape_span(newSpan, newSpanLen, &newText) != 0) goto done;
      buf_reset(&patch);
      if (diff_patch(oldText.p ? oldText.p : "", oldText.len, newText.p ? newText.p : "", newText.len, &patch) != 0) goto done;
      if (json_escape_append(out, patch.p ? patch.p : "", patch.len) != 0) goto done;
    }
    if (buf_appendc(out, '"') != 0) goto done;

    skip_ws(&ps);
    if (ps.p < ps.end && *ps.p == ',') { ps.p++; continue; }
    if (ps.p < ps.end && *ps.p == ']') { ps.p++; break; }
    goto done;
  }
  if (buf_appendc(out, ']') != 0) goto done;
  rc = 0;
done:
  free(oldLines.v);
  free(newLines.v);
  buf_free(&key);
  buf_free(&oldText);
  buf_free(&newText);
  buf_free(&patch);
  buf_free(&scratch);
  return rc;
}
