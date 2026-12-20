#include "Bridge.h"
#include "onnxruntime_cxx_api.h"
#include <string>
#include <vector>
#include <fstream>
#include <cstring>
#include <stdexcept>
static thread_local std::string message;
const char *seed_error() { return message.c_str(); }
void *seed_open(const char *path, int core) {
    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "RVCLab");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(core == 5 ? 4 : 2);
        opts.DisableCpuMemArena();
        opts.AddConfigEntry("session.intra_op.allow_spinning","0");
        if(core == 1) opts.AppendExecutionProvider("CoreML", {{"ModelFormat","MLProgram"},{"MLComputeUnits","ALL"}});
        opts.AddConfigEntry("session.disable_prepacking","1");
        opts.SetGraphOptimizationLevel(core == 5 ? GraphOptimizationLevel::ORT_ENABLE_EXTENDED : GraphOptimizationLevel::ORT_ENABLE_BASIC);
        // Byte planes let ZIP compress floating point weights without quantization.
        const std::string packed=std::string(path)+".planes";
        std::ifstream stream(packed,std::ios::binary | std::ios::ate);
        if(stream){
            auto n=stream.tellg();
            if(n<=0 || n>220000000)throw std::runtime_error("Invalid packed model length");
            stream.seekg(0);
            std::vector<unsigned char> bytes(static_cast<size_t>(n)), block(1048576);
            size_t offset=0;
            while(offset<bytes.size()){
                size_t amount=std::min(block.size(),bytes.size()-offset);
                if(!stream.read(reinterpret_cast<char*>(block.data()),amount))throw std::runtime_error("Cannot read bundled model");
                size_t index=0;
                for(size_t lane=0;lane<4;lane++)
                    for(size_t j=lane;j<amount;j+=4) bytes[offset+j]=block[index++];
                offset+=amount;
            }
            return new Ort::Session(env,bytes.data(),bytes.size(),opts);
        }
        return new Ort::Session(env, path, opts);
    } catch (const std::exception& e) { message=e.what(); return nullptr; }
}
void seed_close(void *p) { delete static_cast<Ort::Session*>(p); }

#include <Accelerate/Accelerate.h>
#include <vector>
#include <cmath>
#include <algorithm>
using std::vector;
// The table stores windowed real and imaginary DFT matrices followed by mel filters.
int features(int mode,const float *x,int len,const float *table,float *out) {
    int n=mode==0?512:mode==1?1024:400, w=mode==1?640:400;
    int bins=n/2+1, bands=mode==0?80:128, hop=mode==1?320:160;
    int frames=mode==0?(len-w)/hop+1:len/hop+(mode==1);
    if(mode>0) table+=400*514+80*257;
    if(mode>1) table+=640*1026+128*513;
    vector<float> win(frames*w),z(frames*2*bins),power(frames*bins);
    for(int t=0;t<frames;t++){
        float *a=win.data()+t*w;
        double mean=0;
        for(int j=0;j<w;j++){
            int i=t*hop+j-(mode?w/2:0);
            if(i<0)i=-i;
            if(i>=len)i=2*len-2-i;
            a[j]=x[i]; mean+=a[j];
        }
        if(!mode){
            for(int j=0;j<w;j++) a[j]-=mean/w;
            for(int j=w-1;j>=0;j--) a[j]-=.97f*a[std::max(j-1,0)];
        }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,frames,2*bins,w,1,win.data(),w,table,2*bins,0,z.data(),2*bins);
    for(int i=0;i<frames*bins;i++){
        int j=(i/bins)*2*bins+i%bins;
        float v=z[j]*z[j]+z[j+bins]*z[j+bins];
        power[i]=mode==1?sqrtf(v):v;
    }
    auto bank=table+w*2*bins;
    if(!mode){
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,frames,bands,bins,1,power.data(),bins,bank,bins,0,out,bands);
        for(int b=0;b<bands;b++){
            double sum=0;
            for(int j=b;j<frames*bands;j+=bands) sum+=(out[j]=logf(std::max(out[j],1.1920929e-7f)));
            for(int j=b;j<frames*bands;j+=bands) out[j]-=sum/frames;
        }
    }else{
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,bands,frames,bins,1,bank,bins,power.data(),bins,0,out,frames);
        float peak=-1e9;
        for(int j=0;j<bands*frames;j++){
            out[j]=mode==1?20*log10f(std::max(out[j]+1e-9f,1e-10f)):log10f(std::max(out[j],1e-10f));
            peak=std::max(peak,out[j]);
        }
        for(int j=0;j<bands*frames;j++){
            out[j]=std::max(out[j],peak-(mode==1?80:8));
            if(mode==2) out[j]=(out[j]+4)*.25f;
        }
    }
    return frames*bands;
}
int32_t seed_run(void *p,int op,const float *x,int64_t n,float *y,int32_t capacity){
    try {
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        vector<Ort::Value> args;
        vector<const char*> names;
        int64_t pos=0;
        auto add=[&](const char* name,vector<int64_t> shape){
            int64_t size=1; for(auto d:shape)size*=d;
            if(pos+size>n) throw std::runtime_error("Invalid feature count");
            names.push_back(name);
            args.push_back(Ort::Value::CreateTensor<float>(mem,const_cast<float*>(x+pos),size,shape.data(),shape.size())); pos+=size;
        };
        int32_t mask[240]; std::fill_n(mask,240,1);
        int64_t ids[30], shape[]={1,240},tok[]={1,30};
        const char *out=nullptr;
        if(op==0){add("fbank",{1,n/80,80});out="embedding";}
        if(op==1){
            add("input_features",{1,128,240});
            names.push_back("attention_mask");
            args.push_back(Ort::Value::CreateTensor<int32_t>(mem,mask,240,shape,2));out="speech_tokens";
        }
        if(op==2){add("waveform",{1,1,38400});out="latents";}
        if(op==3 && n>30+122880+192){
            for(int i=0;i<30;i++) ids[i]=int64_t(x[i]);
            pos=30; names.push_back("speech_tokens");
            args.push_back(Ort::Value::CreateTensor<int64_t>(mem,ids,30,tok,2));
            add("source_latents",{1,1024,120});
            add("frame_condition",{1,128,(n-pos-192)/128});add("speaker_condition",{1,192});out="converted_latents";
        }
        if(op==4){add("latents",{1,1024,120});out="waveform";}
        if(op==5){add("audio_values",{1,n});out="reconstruction";}
        if(!out||pos!=n) throw std::runtime_error("Invalid X-VC input");
        auto values=static_cast<Ort::Session*>(p)->Run(Ort::RunOptions{nullptr},names.data(),args.data(),args.size(),&out,1);
        auto len=values[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if(len!=size_t(capacity)) throw std::runtime_error("Unexpected X-VC output length");
        if(op==1)std::copy_n(values[0].GetTensorData<int64_t>(),len,y);
        else std::memcpy(y,values[0].GetTensorData<float>(),len*sizeof(float));
        return int32_t(len);
    }catch(const std::exception& e){message=e.what();return -1;}
}
