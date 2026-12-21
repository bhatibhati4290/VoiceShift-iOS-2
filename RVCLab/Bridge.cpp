#include "Bridge.h"
#include <onnxruntime_cxx_api.h>
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <string>
using namespace std;
using V=vector<float>;
static void requireVC(bool ok){if(!ok)throw runtime_error("Unexpected model shape or audio");}
static V runVC(Ort::Session& s,const float* data,vector<int64_t> dims,size_t expected){
    Ort::AllocatorWithDefaultOptions alloc;
    auto x=s.GetInputNameAllocated(0,alloc),y=s.GetOutputNameAllocated(0,alloc);
    const char *in=x.get(),*out=y.get();
    auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    size_t size=1;for(auto n:dims)size*=n;
    auto t=Ort::Value::CreateTensor<float>(mem,const_cast<float*>(data),size,dims.data(),dims.size());
    auto result=s.Run(Ort::RunOptions{nullptr},&in,&t,1,&out,1);
    requireVC(result[0].GetTensorTypeAndShapeInfo().GetElementCount()==expected);
    auto p=result[0].GetTensorData<float>();
    for(size_t i=0;i<expected;i++)requireVC(isfinite(p[i]));
    return V(p,p+expected);
}
static V unitVC(V x){
    for(size_t i=0;i<x.size();i+=1024){
        float norm=cblas_snrm2(1024,x.data()+i,1);
        cblas_sscal(1024,1.f/(norm+1e-7f),x.data()+i,1);
    }
    return x;
}
extern "C" int hybrid(const char* dir,int small,const float* ref,int nr,const float* src,int ns,float* out,float* selfAudio,char* err){
    try{
        requireVC(nr>=160000 && nr<=480000 && ns==80000);
        static Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"hybrid");
        Ort::SessionOptions opt;
        opt.SetIntraOpNumThreads(2);opt.DisableCpuMemArena();
        opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        string base=string(dir)+"/";
        V bank,q;
        int n=ns/320;
        {
            Ort::Session enc(env,(base+(small?"small.onnx":"layer6.onnx")).c_str(),opt);
            // One extra stride supplies the convolutional tail. Keep raw PCM scale.
            auto encode=[&](const float* x,int len){
                V buf(x,x+len);buf.resize(((len+319)/320+1)*320);
                return runVC(enc,buf.data(),{1,(int64_t)buf.size()},(buf.size()/320-1)*1024);
            };
            q=encode(src,ns);
            // Bound attention memory on long references. Avoid tiny trailing windows.
            int chunks=(nr+79999)/80000;
            for(int k=0;k<chunks;k++){
                int start=k*nr/chunks,len=(k+1)*nr/chunks-start;
                auto v=encode(ref+start,len);
                bank.insert(bank.end(),v.begin(),v.end());
            }
        }
        int m=int(bank.size()/1024);
        V scores(n*m),matched(n*1024);
        auto u=unitVC(q),v=unitVC(bank);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,m,1024,1,u.data(),1024,v.data(),1024,0,scores.data(),m);
        for(int i=0;i<n;i++){
            auto row=scores.data()+i*m;
            for(int k=0;k<4;k++){
                auto top=max_element(row,row+m);
                cblas_saxpy(1024,.25f,bank.data()+1024*(top-row),1,matched.data()+1024*i,1);
                *top=-2;
            }
        }
        Ort::Session dec(env,(base+"fixed.onnx").c_str(),opt);
        auto generate=[&](V& input,float* dest){
            auto w=runVC(dec,input.data(),{1,n,1024},ns);
            copy(w.begin(),w.end(),dest);
        };
        generate(matched,out);generate(q,selfAudio);
        return 0;
    }catch(const exception& e){snprintf(err,1024,"%s",e.what());return -1;}
}
