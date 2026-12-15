#import "SpeechBridge.h"
#include "c-api.h"

static NSString *asset(NSString *relative) {
    return [[[NSBundle mainBundle] resourcePath] stringByAppendingPathComponent:
            [@"SpeechAssets" stringByAppendingPathComponent:relative]];
}

// All calls serialized on the Swift worker. Keep paths alive while C creates each model.
NSString *VSDecode(const float *samples, int count, BOOL hindi) {
    if (!samples || count <= 0) return nil;
    SherpaOnnxOfflineRecognizerConfig cfg = {0};
    cfg.feat_config.sample_rate = 16000;
    cfg.feat_config.feature_dim = 80;
    cfg.model_config.tokens = asset(@"small-tokens.txt").UTF8String;
    cfg.model_config.whisper.encoder = asset(@"small-encoder.int8.onnx").UTF8String;
    cfg.model_config.whisper.decoder = asset(@"small-decoder.int8.onnx").UTF8String;
    cfg.model_config.whisper.language = hindi ? "hi" : "en";
    cfg.model_config.whisper.task = "transcribe";
    cfg.model_config.whisper.tail_paddings = -1;
    cfg.model_config.num_threads = 3;
    cfg.model_config.provider = "cpu";
    cfg.model_config.model_type = "whisper";
    cfg.decoding_method = "greedy_search";
    const SherpaOnnxOfflineRecognizer *r = SherpaOnnxCreateOfflineRecognizer(&cfg);
    if (!r) return nil;
    const SherpaOnnxOfflineStream *stream = SherpaOnnxCreateOfflineStream(r);
    NSString *words = nil;
    if (stream) {
        SherpaOnnxAcceptWaveformOffline(stream, 22050, samples, count);
        SherpaOnnxDecodeOfflineStream(r, stream);
        const SherpaOnnxOfflineRecognizerResult *result = SherpaOnnxGetOfflineStreamResult(stream);
        if (result) {
            if (result->text) words = [NSString stringWithUTF8String:result->text];
            SherpaOnnxDestroyOfflineRecognizerResult(result);
        }
        SherpaOnnxDestroyOfflineStream(stream);
    }
    SherpaOnnxDestroyOfflineRecognizer(r);
    return words;
}

NSData *VSSynthesize(NSString *words, BOOL hindi) {
    if (!words.length || words.length > 600) return nil;
    SherpaOnnxOfflineTtsConfig cfg = {0};
    cfg.model.vits.model = asset(hindi ? @"hi/model.onnx" : @"en/model.onnx").UTF8String;
    cfg.model.vits.tokens = asset(hindi ? @"hi/tokens.txt" : @"en/tokens.txt").UTF8String;
    cfg.model.vits.data_dir = asset(@"espeak-ng-data").UTF8String;
    cfg.model.vits.noise_scale = 0.55f;
    cfg.model.vits.noise_scale_w = 0.65f;
    cfg.model.vits.length_scale = 1;
    cfg.model.num_threads = 2;
    cfg.model.provider = "cpu";
    cfg.max_num_sentences = 1;
    cfg.silence_scale = 0.5f;
    const SherpaOnnxOfflineTts *tts = SherpaOnnxCreateOfflineTts(&cfg);
    if (!tts) return nil;
    const SherpaOnnxGeneratedAudio *audio = SherpaOnnxOfflineTtsGenerate(tts,words.UTF8String,0,1.0f);
    NSData *out = nil;
    if (audio) {
        if (audio->sample_rate == 22050 && audio->samples && audio->n > 0 && audio->n < 22050*60)
            out = [NSData dataWithBytes:audio->samples length:audio->n*sizeof(float)];
        SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
    }
    SherpaOnnxDestroyOfflineTts(tts);
    return out;
}
