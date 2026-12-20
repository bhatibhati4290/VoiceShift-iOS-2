// TVTSyn native streaming adapter. See bundled TVT attribution and license.
#include "Bridge.h"
#include "onnxruntime_cxx_api.h"
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
using namespace std;
namespace {
Ort::Env& env(){static Ort::Env e(ORT_LOGGING_LEVEL_ERROR,"TVTSyn");return e;}
void require(bool ok){if(!ok)throw runtime_error("Invalid TVTSyn tensor or model");}
Ort::Session openGraph(string path){
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return Ort::Session(env(),path.c_str(),opts);
}
string graph(const string& dir){
    ifstream in(dir+"/graph.txt");string name;
    getline(in,name);require(name.size()>5 && name.find('/')==string::npos);
    return dir+"/"+name;
}
using Tensor=Ort::Value;
using Values=vector<Tensor>;
struct Stream{
    Ort::AllocatorWithDefaultOptions alloc;
    Ort::Session session;
    Values inputs;
    vector<string> names,outs;
    vector<const char*> inNames,outNames;
    vector<size_t> update;
    size_t wav=0,ready=0,audio=0;
    Stream(string dir,const float* speaker):session(openGraph(graph(dir))){
        for(size_t i=0;i<session.GetOutputCount();i++){
            outs.emplace_back(session.GetOutputNameAllocated(i,alloc).get());
            if(outs.back()=="y_chunk") audio=i;
            if(outs.back()=="next_state_001") ready=i;
        }
        require(audio!=ready);
        for(auto& n:outs)outNames.push_back(n.c_str());
        for(size_t i=0;i<session.GetInputCount();i++){
            names.emplace_back(session.GetInputNameAllocated(i,alloc).get());
            auto& n=names.back();
            auto info=session.GetInputTypeInfo(i);
            auto type=info.GetTensorTypeAndShapeInfo();
            auto shape=type.GetShape();
            inputs.emplace_back(Tensor::CreateTensor(alloc,shape.data(),shape.size(),type.GetElementType()));
            update.push_back(outs.size());
            if(n=="wav_chunk"){wav=i;require(type.GetElementCount()==1600);}
            else if(n=="speaker_embed"){
                require(type.GetElementCount()==704);
                copy_n(speaker,704,inputs.back().GetTensorMutableData<float>());
            }else{
                auto it=find(outs.begin(),outs.end(),"next_"+n);
                require(it!=outs.end());update.back()=it-outs.begin();
            }
        }
        for(auto& n:names)inNames.push_back(n.c_str());
        reset();
    }
    void reset(){
        for(size_t i=0;i<inputs.size();i++)if(update[i]<outs.size()){
            auto bytes=inputs[i].GetTensorSizeInBytes();
            if(bytes)memset(inputs[i].GetTensorMutableRawData(),0,bytes);
        }
    }
    int step(const float* x,float* y){
        copy_n(x,1600,inputs[wav].GetTensorMutableData<float>());
        auto output=session.Run(Ort::RunOptions{nullptr},inNames.data(),inputs.data(),inputs.size(),outNames.data(),outNames.size());
        auto& flag=output[ready];
        require(flag.GetTensorTypeAndShapeInfo().GetElementCount()==1);
        auto ptr=(const unsigned char*)flag.GetTensorRawData();
        bool emit=any_of(ptr,ptr+flag.GetTensorSizeInBytes(),[](unsigned char b){return b!=0;});
        if(emit){
            require(output[audio].GetTensorTypeAndShapeInfo().GetElementCount()==1600);
            auto p=output[audio].GetTensorData<float>();
            for(int i=0;i<1600;i++){require(isfinite(p[i]));y[i]=p[i];}
        }
        for(size_t i=0;i<inputs.size();i++)if(update[i]<outs.size())inputs[i]=std::move(output[update[i]]);
        return emit?1600:0;
    }
};
}
#define FAIL(v) catch(const exception& e){snprintf(error,1024,"%s",e.what());return v;}
int mean_embed(const char* dir,const float* x,int count,float* y,char* error){
    try{
        require(count==80000);
        auto s=openGraph(string(dir)+"/voice.onnx");
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        int64_t size[]={1,count};
        auto input=Tensor::CreateTensor<float>(mem,const_cast<float*>(x),count,size,2);
        const char* a="audio";const char* b="voice";
        auto result=s.Run(Ort::RunOptions{nullptr},&a,&input,1,&b,1);
        require(result[0].GetTensorTypeAndShapeInfo().GetElementCount()==704);
        copy_n(result[0].GetTensorData<float>(),704,y);
        return 0;
    } FAIL(-1)
}
void* mean_create(const char* dir,const float* speaker,int,char* error){
    try{return new Stream(dir,speaker);} FAIL(nullptr)
}
int mean_step(void* h,const float* x,float* y,char* error){
    try{return static_cast<Stream*>(h)->step(x,y);} FAIL(-1)
}
void mean_reset(void* h){static_cast<Stream*>(h)->reset();}
void mean_close(void* h){delete static_cast<Stream*>(h);}
