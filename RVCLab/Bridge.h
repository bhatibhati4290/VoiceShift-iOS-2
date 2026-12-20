#pragma once
#ifdef __cplusplus
extern "C" {
#endif
int mean_embed(const char*,const float*,int,float*,char*);
void* mean_create(const char*,const float*,int,char*);
int mean_step(void*,const float*,float*,char*);
void mean_reset(void*);
void mean_close(void*);
#ifdef __cplusplus
}
#endif
