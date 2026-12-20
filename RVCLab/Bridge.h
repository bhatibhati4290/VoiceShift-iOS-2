#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void *seed_open(const char *path, int core);
void seed_close(void *session);
const char *seed_error(void);
int features(int mode,const float *x,int len,const float *table,float *out);
int32_t seed_run(void *session,int op, const float *input, int64_t size, float *output, int32_t capacity);
#ifdef __cplusplus
}
#endif
