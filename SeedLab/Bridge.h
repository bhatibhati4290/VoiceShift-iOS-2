#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void *seed_open(const char *path, int32_t accelerated);
void seed_close(void *session);
const char *seed_error(void);
int32_t seed_run(void *session, const float *input, int64_t size, float *output, int32_t capacity);
#ifdef __cplusplus
}
#endif
