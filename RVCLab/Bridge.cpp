// Native adaptation of kiarina/meanvc2_onnx streaming loop, Apache-2.0.
// Modified for VoiceShift: C++ host state, ORT CPU, Swift interop.
#include "Bridge.h"
#include "onnxruntime_cxx_api.h"
#include <vector>
#include <map>
#include <random>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdio>
using namespace std;
namespace {
using F=vector<float>;
using D=vector<int64_t>;
struct Data {
    F x;
    D shape;
    int64_t scalar=0;
    Data()=default;
    Data(F a,D b):x(move(a)),shape(move(b)){}
    explicit Data(int64_t n):scalar(n){}
};
using Dict=map<string,Data>;
void check(bool ok){if(!ok)throw runtime_error("Unexpected MeanVC2 tensor dimensions");}
Ort::Env& env(){static Ort::Env e(ORT_LOGGING_LEVEL_ERROR,"MeanVC2");return e;}
struct Graph {
    Ort::Session sess{nullptr};
    vector<string> outputs;
    Graph(string file){
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(2);
        opts.SetInterOpNumThreads(1);
        opts.AddConfigEntry("session.intra_op.allow_spinning","0");
        opts.DisableMemPattern();
        opts.DisableCpuMemArena();
        sess=Ort::Session(env(),file.c_str(),opts);
        Ort::AllocatorWithDefaultOptions a;
        for(size_t i=0;i<sess.GetOutputCount();i++) outputs.emplace_back(sess.GetOutputNameAllocated(i,a).get());
    }
    Dict run(Dict& feed){
        auto m=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        vector<const char*> names,outs;
        vector<Ort::Value> vals;
        float empty=0;
        for(auto& [k,v]:feed){
            names.push_back(k.c_str());
            if(v.shape.empty()) vals.push_back(Ort::Value::CreateTensor<int64_t>(m,&v.scalar,1,nullptr,0));
            else {
                size_t len=1;
                for(auto i:v.shape) len*=i;
                check(len==v.x.size());
                vals.push_back(Ort::Value::CreateTensor<float>(m,len?v.x.data():&empty,len,v.shape.data(),v.shape.size()));
            }
        }
        for(auto& s:outputs) outs.push_back(s.c_str());
        auto r=sess.Run(Ort::RunOptions{nullptr},names.data(),vals.data(),vals.size(),outs.data(),outs.size());
        Dict result;
        for(size_t i=0;i<r.size();i++){
            auto info=r[i].GetTensorTypeAndShapeInfo();
            check(info.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            auto p=r[i].GetTensorData<float>();
            result[outputs[i]]=Data(F(p,p+info.GetElementCount()),info.GetShape());
        }
        return result;
    }
};
void append(F& a,const F& b){a.insert(a.end(),b.begin(),b.end());}
struct Stream {
    int steps, chunk, stride, cache;
    Graph bank,encoder,flow,vocoder;
    Dict asr,dit;
    F samples,features,last,cond,noise,history,tail;
    int offset=0,position=0;
    mt19937 rng{0};
    normal_distribution<float> normal;
    Stream(string root,const float* spk,string ext,int mode):
        steps(mode==0?3:mode==2?5:2),chunk(mode==3?4:12),stride(mode==3?8:16),cache(stride/2),
        bank(root+"fbank.onnx"),encoder(root+(mode==3?"content_80ms.onnx":"asr"+ext)),flow(root+(mode==3?"dit_40ms.onnx":"dit"+ext)),vocoder(root+"vocos"+ext){
        if(chunk==4){dit["spk"]=Data(F(spk,spk+256),{1,256}); reset(); return;}
        Graph g(root+"gtm.onnx");
        dit["spks"]=Data(F(spk,spk+256),{1,256});
        auto mem=g.run(dit);
        for(auto k:{"k_mem","v_mem"}) dit[k]=move(mem.at(k));
        reset();
    }
    void resetKV(){
        position=0;
        if(chunk==4){for(auto k:{"k_cache","v_cache"})dit[k]=Data({},{4,1,2,0,64});return;}
        for(int j=0;j<4;j++) for(auto k:{"k_cache","v_cache"}) dit[k+to_string(j)]=Data({},{1,2,0,64});
    }
    void reset(){
        rng.seed(0); normal.reset(); offset=cache; resetKV();
        asr["att_cache"]=Data(F(6*4*cache*128),{6,4,cache,128});
        asr["cnn_cache"]=Data(F(6*256*8),{6,1,256,8});
        samples.clear(); features.clear(); last.clear(); cond.clear(); noise.clear(); history.clear(); tail.clear();
    }
    void encode(const float* in){
        samples.insert(samples.end(),in,in+stride*160);
        int n=1+(int(samples.size())-400)/160;
        F x(n*400);
        for(int i=0;i<n;i++) for(int j=0;j<400;j++) x[400*i+j]=samples[160*i+j]*32768.f;
        samples.erase(samples.begin(),samples.begin()+160*n);
        Dict feed{{"frames",Data(move(x),{n,400})}};
        append(features,bank.run(feed).at("fbank").x);
        int rows=stride+3;
        if(features.size()<rows*80)return;
        if(offset>=4000)offset=cache;
        asr[chunk==4?"fbank":"xs"]=Data(F(features.begin(),features.begin()+rows*80),{1,rows,80});
        features.erase(features.begin(),features.begin()+stride*80);
        asr["offset"]=Data(offset);
        if(chunk==12)asr["required_cache_size"]=Data(cache);
        auto o=encoder.run(asr); offset+=stride/4;
        for(auto k:{"att_cache","cnn_cache"})asr[k]=move(o.at(chunk==4?string(k)+"_out":string("new_")+k));
        check(o.at("bn").x.size()==stride*64);
        append(last,o.at("bn").x);
        int end=int(last.size()/256)-1;
        for(int j=1;j<=stride;j++){
            float p=float(j*end)/stride;
            int lo=min(int(p),end-1);
            float w=p-lo;
            for(int c=0;c<256;c++)cond.push_back(last[lo*256+c]*(1-w)+last[(lo+1)*256+c]*w);
        }
        last.erase(last.begin(),last.end()-256);
    }
    void synth(F& result){
        if(position>=4000)resetKV();
        dit["offset"]=Data(position);
        dit["cond"]=Data(F(cond.begin(),cond.begin()+(chunk+4)*256),{1,chunk+4,256});
        cond.erase(cond.begin(),cond.begin()+chunk*256);
        F x((chunk+4)*80);
        for(auto& a:x)a=normal(rng);
#ifdef MEAN_TEST
        if(chunk==12 && steps==2){
            FILE* f=fopen("noise.raw","ab");check(f!=nullptr);fwrite(x.data(),sizeof(float),x.size(),f);fclose(f);
        }
#endif
        copy(noise.begin(),noise.end(),x.begin());
        noise.assign(x.end()-320,x.end());
        for(int i=0;i<steps;i++){
            dit["x"]=Data(x,{1,chunk+4,80});
            dit["t"]=Data({float(steps-i)/steps},{1});
            dit["r"]=Data({float(steps-1-i)/steps},{1});
            auto out=flow.run(dit);
            auto& u=out.at("u").x; check(u.size()==x.size());
            for(size_t j=0;j<x.size();j++)x[j]-=u[j]/steps;
            if(i==steps-1 && chunk==4){for(auto k:{"k_cache","v_cache"})dit[k]=move(out.at(string(k)+"_out"));}
            else if(i==steps-1)for(int j=0;j<4;j++)for(auto key:{"k_cache","v_cache"}){
                auto k=key+to_string(j);dit[k]=move(out.at("new_"+k));
            }
        }
        position+=chunk;
        int width=history.empty()?chunk:chunk+2;
        F mel;
        for(int c=0;c<80;c++){
            if(width==chunk+2){mel.push_back(history[2*c]);mel.push_back(history[2*c+1]);}
            for(int i=0;i<chunk;i++)mel.push_back((x[80*i+c]+1)*0.5f);
        }
        history.clear();
        for(int c=0;c<80;c++){history.push_back(mel[(c+1)*width-2]);history.push_back(mel[(c+1)*width-1]);}
        Dict feed{{"mel",Data(move(mel),{1,80,width})}};
        auto wav=vocoder.run(feed).at("wav").x;
        check(wav.size()==(width-1)*160);
        if(!tail.empty())for(int i=0;i<160;i++)wav[i]=tail[i]+(wav[i]-tail[i])*i/159.f;
        tail.assign(wav.end()-160,wav.end());
        result.insert(result.end(),wav.begin(),wav.end()-160);
    }
};
}
#define FAIL(ret) catch(const exception& ex){snprintf(error,1024,"%s",ex.what());return ret;}
int mean_embed(const char* path,const float* x,int n,float* y,char* error){
    try{
        Graph g(string(path)+"/speaker.int8.onnx");
        Dict feed{{"wav",Data(F(x,x+n),{1,n})}};
        auto e=g.run(feed).at("embedding").x;
        check(e.size()==256);copy(e.begin(),e.end(),y);return 0;
    } FAIL(-1)
}
void* mean_create(const char* path,const float* spk,int quant,char* error){
    try{return new Stream(string(path)+"/",spk,quant==0?".int8.onnx":".onnx",quant);} FAIL(nullptr)
}
int mean_step(void* handle,const float* x,float* y,char* error){
    try{
        auto& s=*static_cast<Stream*>(handle);
        s.encode(x); F out;
        while(s.cond.size()>=size_t(s.chunk+4)*256)s.synth(out);
        check(out.size()<=3840);
        for(auto a:out)check(isfinite(a));
        copy(out.begin(),out.end(),y);return int(out.size());
    } FAIL(-1)
}
void mean_reset(void* h){static_cast<Stream*>(h)->reset();}
void mean_close(void* h){delete static_cast<Stream*>(h);}
