// loki-vad: tiny streaming voice-activity detector sidecar for Loki.
//
// Uses whisper.cpp's Silero VAD (GGML) model with the streaming API
// (whisper_vad_detect_speech_no_reset) so the app can classify live audio
// frames as speech / non-speech in real time.
//
// Protocol (binary stdin -> line stdout):
//   parent -> helper:
//     0x01 + 512 x float32 LE (mono, 16 kHz)   feed one 32 ms frame
//     0x02                                      reset LSTM state
//     0x03                                      quit
//   helper -> parent:
//     "READY 512\n" at startup
//     "P <probability>\n" after each 0x01
//     "R\n" after reset

#include "whisper.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string model_path;
    int threads = 1;
    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--vad-model") == 0 || strcmp(argv[i], "-vm") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((strcmp(argv[i], "--threads") == 0 || strcmp(argv[i], "-t") == 0) && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr, "usage: loki-vad --vad-model <ggml-silero.bin> [--threads N]\n");
            return 0;
        }
    }
    if (model_path.empty()) {
        fprintf(stderr, "loki-vad: --vad-model is required\n");
        return 2;
    }

    ggml_backend_load_all();

    whisper_vad_context_params ctx_params = whisper_vad_default_context_params();
    // Pin Silero to one thread: 512-sample frames take ~1 ms of work, while
    // extra ggml threads spin idle (0.7 cores at 4 threads) and add 46-133 ms
    // frame latency spikes that starve the capture loop and UI. The --threads
    // flag stays accepted for CLI compatibility but is intentionally ignored.
    (void) threads;
    ctx_params.n_threads = 1;
    ctx_params.use_gpu = false;
    whisper_vad_context * vctx = whisper_vad_init_from_file_with_params(model_path.c_str(), ctx_params);
    if (vctx == nullptr) {
        fprintf(stderr, "loki-vad: failed to load VAD model: %s\n", model_path.c_str());
        return 3;
    }
    // Start from a clean LSTM state (the backend buffer may be uninitialised).
    whisper_vad_reset_state(vctx);

    printf("READY 512\n");
    fflush(stdout);

    const int window = 512;
    std::vector<float> frame(window);
    uint8_t op = 0;
    while (fread(&op, 1, 1, stdin) == 1) {
        if (op == 0x01) {
            size_t got = fread(frame.data(), sizeof(float), window, stdin);
            if (got != (size_t) window) {
                break;
            }
            if (!whisper_vad_detect_speech_no_reset(vctx, frame.data(), window)) {
                printf("P 0.0\n");
                fflush(stdout);
                continue;
            }
            int n = whisper_vad_n_probs(vctx);
            float * probs = whisper_vad_probs(vctx);
            float p = (n > 0 && probs != nullptr) ? probs[n - 1] : 0.0f;
            printf("P %.5f\n", p);
            fflush(stdout);
        } else if (op == 0x02) {
            whisper_vad_reset_state(vctx);
            printf("R\n");
            fflush(stdout);
        } else if (op == 0x03) {
            break;
        } else {
            fprintf(stderr, "loki-vad: unknown opcode %u\n", (unsigned) op);
            break;
        }
    }

    whisper_vad_free(vctx);
    return 0;
}
