#include "Bridge.h"
#include "onnxruntime_cxx_api.h"
#include <string>
#include <cstring>
#include <stdexcept>
static thread_local std::string message;
const char *seed_error() { return message.c_str(); }
void *seed_open(const char *path, int32_t accelerated) {
    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "SeedLab");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(2);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        if (accelerated) opts.AppendExecutionProvider("CoreML", {{"MLComputeUnits","ALL"},{"ModelFormat","MLProgram"},{"RequireStaticInputShapes","1"}});
        return new Ort::Session(env, path, opts);
    } catch (const std::exception& e) { message=e.what(); return nullptr; }
}
void seed_close(void *p) { delete static_cast<Ort::Session*>(p); }
int32_t seed_run(void *p, const float *x, int64_t n, float *y, int32_t capacity) {
    try {
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto data=Ort::Value::CreateTensor<float>(mem,const_cast<float*>(x),n,&n,1);
        const char *in="input", *out="output";
        auto values=static_cast<Ort::Session*>(p)->Run(Ort::RunOptions{nullptr},&in,&data,1,&out,1);
        auto len=values[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (!len || len>static_cast<size_t>(capacity)) throw std::runtime_error("Invalid output size");
        std::memcpy(y,values[0].GetTensorData<float>(),len*sizeof(float));
        return static_cast<int32_t>(len);
    } catch (const std::exception& e) { message=e.what(); return -1; }
}
