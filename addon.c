#include <node_api.h>
#include <malloc.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#include "diff.h"

static void free_buffer_cb(napi_env env, void *data, void *hint) {
  (void)env;
  (void)hint;
  free(data);
}

/* Zero-copy: hand the malloc'd buffer to Node, freed by the finalizer.
 * Takes ownership of b->p (caller must not buf_free afterwards). */
static napi_value make_buffer_take(napi_env env, Buf *b) {
  napi_value result;
  void *data = b->p;
  if (!data) {
    data = malloc(1);
    if (!data) return NULL;
  }
  if (napi_create_external_buffer(env, b->len, data, free_buffer_cb, NULL, &result) != napi_ok) {
    free(data);
    return NULL;
  }
  b->p = NULL;
  b->len = 0;
  b->cap = 0;
  return result;
}

/* diff(oldBuffer, newBuffer) -> patch Buffer (unescaped patch bytes). */
static napi_value js_diff(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2];
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 2) {
    napi_throw_error(env, NULL, "diff(oldBuffer, newBuffer) needs two Buffers");
    return NULL;
  }
  void *oldData = NULL, *newData = NULL;
  size_t oldLen = 0, newLen = 0;
  if (napi_get_buffer_info(env, args[0], &oldData, &oldLen) != napi_ok ||
      napi_get_buffer_info(env, args[1], &newData, &newLen) != napi_ok) {
    napi_throw_type_error(env, NULL, "diff(oldBuffer, newBuffer) needs two Buffers");
    return NULL;
  }
  Buf out;
  buf_init(&out);
  int rc = diff_patch(oldData ? (const char *)oldData : "", oldLen, newData ? (const char *)newData : "", newLen, &out);
  if (rc != 0) {
    buf_free(&out);
    napi_throw_error(env, NULL, "diff failed");
    return NULL;
  }
  napi_value result = make_buffer_take(env, &out);
  buf_free(&out);
  return result;
}

/* solveCases(casesJsonBuffer) -> answersJsonBuffer. Hot path. */
static napi_value js_solve_cases(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 1) {
    napi_throw_error(env, NULL, "solveCases(casesJsonBuffer) needs one Buffer");
    return NULL;
  }
  void *data = NULL;
  size_t len = 0;
  if (napi_get_buffer_info(env, args[0], &data, &len) != napi_ok) {
    napi_throw_type_error(env, NULL, "solveCases(casesJsonBuffer) needs one Buffer");
    return NULL;
  }
  Buf out;
  buf_init(&out);
  int rc = solve_cases_json(data ? (const char *)data : "", len, &out);
  if (rc != 0) {
    buf_free(&out);
    napi_throw_error(env, NULL, "solveCases failed: malformed cases.json or diff error");
    return NULL;
  }
  napi_value result = make_buffer_take(env, &out);
  buf_free(&out);
  return result;
}


/* solveCasesFile(pathString) -> answersJsonBuffer. Mmaps cases.json
 * instead of copying it through a JS Buffer. */
static napi_value js_solve_cases_file(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 1) {
    napi_throw_error(env, NULL, "solveCasesFile(path) needs one string");
    return NULL;
  }
  char path[4096];
  size_t pathLen = 0;
  if (napi_get_value_string_utf8(env, args[0], path, sizeof(path), &pathLen) != napi_ok) {
    napi_throw_type_error(env, NULL, "solveCasesFile(path) needs one string");
    return NULL;
  }
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    napi_throw_error(env, NULL, "solveCasesFile: cannot open file");
    return NULL;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0) {
    close(fd);
    napi_throw_error(env, NULL, "solveCasesFile: cannot stat file");
    return NULL;
  }
  size_t len = (size_t)st.st_size;
  const char *data = "";
  void *map = NULL;
  if (len > 0) {
    map = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
      close(fd);
      napi_throw_error(env, NULL, "solveCasesFile: mmap failed");
      return NULL;
    }
    data = (const char *)map;
  }
  Buf out;
  buf_init(&out);
  int rc = solve_cases_json(data, len, &out);
  if (map) munmap(map, len);
  close(fd);
  if (rc != 0) {
    buf_free(&out);
    napi_throw_error(env, NULL, "solveCasesFile failed: malformed cases.json or diff error");
    return NULL;
  }
  napi_value result = make_buffer_take(env, &out);
  buf_free(&out);
  return result;
}

static napi_value init(napi_env env, napi_value exports) {
  /* Keep large scratch allocations in the heap arena so freed pages are
   * reused across calls instead of being unmapped and re-faulted. */
  mallopt(M_MMAP_THRESHOLD, 64 * 1024 * 1024);
  mallopt(M_TRIM_THRESHOLD, 64 * 1024 * 1024);
  napi_value hasAvx2;
  napi_get_boolean(env, __builtin_cpu_supports("avx2") != 0, &hasAvx2);
  napi_property_descriptor props[] = {
      {"diff", NULL, js_diff, NULL, NULL, NULL, napi_default, NULL},
      {"solveCases", NULL, js_solve_cases, NULL, NULL, NULL, napi_default, NULL},
      {"solveCasesFile", NULL, js_solve_cases_file, NULL, NULL, NULL, napi_default, NULL},
      {"hasAvx2", NULL, NULL, NULL, NULL, hasAvx2, napi_default, NULL},
  };
  napi_define_properties(env, exports, 4, props);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)
