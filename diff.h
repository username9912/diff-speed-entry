#ifndef DIFF_H
#define DIFF_H

#include <stddef.h>

/* Growable byte buffer. */
typedef struct {
  char *p;
  size_t len;
  size_t cap;
} Buf;

void buf_init(Buf *b);
void buf_free(Buf *b);
void buf_reset(Buf *b);
int buf_ensure(Buf *b, size_t extra);
int buf_append(Buf *b, const void *data, size_t n);
int buf_appendc(Buf *b, char c);
int buf_append_str(Buf *b, const char *s);

/*
 * Compute the makefun-diff 1.0.0 patch of oldText into newText.
 * Texts are byte strings (UTF-8 as produced by the JSON parser below, with
 * lone surrogates kept in WTF-8 form so distinct code units stay distinct).
 * Line equality is byte equality including the trailing newline byte.
 * Appends the patch bytes to out (out is not reset). Returns 0 on success.
 */
int diff_patch(const char *oldText, size_t oldLen, const char *newText, size_t newLen, Buf *out);

/*
 * Parse a whole cases.json document (JSON array of {id, input:{old,new}})
 * and append the answers.json document (JSON array of patch strings, in
 * order) to out. Returns 0 on success, nonzero on malformed input.
 */
int solve_cases_json(const char *input, size_t inputLen, Buf *out);

#endif
