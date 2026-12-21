#pragma once
#ifdef __cplusplus
extern "C" {
#endif
int hybrid(const char* dir,int small,const float* ref,int nr,const float* src,int ns,float* out,float* selfAudio,float* context,float* adaptive,char* err);
#ifdef __cplusplus
}
#endif
