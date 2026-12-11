// One process, one ggml: whisper.cpp built against the ggml the variant installs, beside libllama driven through
// ngamia's C layer, both on the devices that build carries. It transcribes, generates, then transcribes again, and
// asserts each result. With `gpu`, a GPU device must be among them. Exit 0 only when every check holds.
// Usage: ngamia-coresident <whisper model> <16 kHz mono PCM16 wav> <llama model> [gpu]
#include "ggml-backend.h"
#include "llama.h"
#include "ngamia.h"
#include "whisper.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int fails = 0, passes = 0;

static void check(const char * name, bool ok, const std::string & detail) {
    std::printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    (ok ? passes : fails)++;
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

// The samples of a RIFF/WAVE file holding 16-bit PCM, mono, 16 kHz, walked chunk by chunk; empty on any other shape.
static std::vector<float> read_wav(const char * path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u32 = [&](size_t at) { uint32_t v; std::memcpy(&v, b.data() + at, 4); return v; };
    auto u16 = [&](size_t at) { uint16_t v; std::memcpy(&v, b.data() + at, 2); return v; };
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
        return {};
    }
    bool shape = false;
    for (size_t at = 12; at + 8 <= b.size();) {
        const uint32_t size = u32(at + 4);
        if (at + 8 + size > b.size()) {
            return {};
        }
        if (std::memcmp(b.data() + at, "fmt ", 4) == 0 && size >= 16) {
            shape = u16(at + 8) == 1 && u16(at + 10) == 1 && u32(at + 12) == 16000 && u16(at + 22) == 16;
        } else if (std::memcmp(b.data() + at, "data", 4) == 0 && shape) {
            std::vector<float> pcm(size / 2);
            for (size_t i = 0; i < pcm.size(); i++) {
                pcm[i] = (float) (int16_t) u16(at + 8 + 2 * i) / 32768.0f;
            }
            return pcm;
        }
        at += 8 + size + (size & 1);
    }
    return {};
}

static std::string transcribe(whisper_context * w, const std::vector<float> & pcm) {
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.print_progress   = false;
    p.print_realtime   = false;
    p.print_timestamps = false;
    p.print_special    = false;
    p.language         = "en";
    p.n_threads        = 4;
    if (whisper_full(w, p, pcm.data(), (int) pcm.size()) != 0) {
        return "";
    }
    std::string out;
    for (int i = 0; i < whisper_full_n_segments(w); i++) {
        out += whisper_full_get_segment_text(w, i);
    }
    return out;
}

// Greedy text after `prompt`, `n` tokens at most, read and generated through ngamia's batch.
static std::string generate(llama_model * m, const char * prompt, int n) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 256;
    cp.n_batch = 256;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (ctx == nullptr) {
        return "";
    }
    const llama_vocab * vocab = llama_model_get_vocab(m);
    std::vector<llama_token> toks(64);
    const int nt = llama_tokenize(vocab, prompt, (int32_t) std::strlen(prompt), toks.data(), (int32_t) toks.size(), true, false);
    std::string out;
    ngamia_batch * batch = ngamia_batch_init(ctx);
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    if (nt > 0 && batch != nullptr) {
        for (int i = 0; i < nt; i++) {
            ngamia_batch_add(batch, toks[i], i, 0, i == nt - 1);
        }
        int pos = nt;
        int last = nt - 1;
        for (int k = 0; k < n && ngamia_batch_process(batch, false) == 0; k++) {
            const llama_token t = llama_sampler_sample(smpl, ctx, last);
            if (llama_vocab_is_eog(vocab, t)) {
                break;
            }
            char piece[64];
            const int len = llama_token_to_piece(vocab, t, piece, sizeof(piece), 0, false);
            if (len > 0) {
                out.append(piece, (size_t) len);
            }
            ngamia_batch_clear(batch);
            ngamia_batch_add(batch, t, pos++, 0, true);
            last = 0;
        }
    }
    llama_sampler_free(smpl);
    ngamia_batch_free(batch);
    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 4 && !(argc == 5 && std::strcmp(argv[4], "gpu") == 0)) {
        std::fprintf(stderr, "usage: ngamia-coresident <whisper model> <wav> <llama model> [gpu]\n");
        return 2;
    }
    const bool want_gpu = argc == 5;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    whisper_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    // the one registry both engines read: the devices the static level build carries, none loaded from disk
    std::string devices;
    bool gpu = false, cpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        devices += std::string(devices.empty() ? "" : ", ") + ggml_backend_dev_name(d);
        gpu = gpu || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_IGPU;
        cpu = cpu || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU;
    }
    check(want_gpu ? "the process's one ggml registry holds the build's devices, a GPU among them"
                   : "the process's one ggml registry holds the build's devices, the CPU among them",
          want_gpu ? gpu : cpu, devices);

    // llama first, alone in the process, so its text before whisper ever ran is the reference
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    llama_model * m = llama_model_load_from_file(argv[3], mp);
    const std::string alone = m ? generate(m, "The capital of France is", 8) : "";
    const std::vector<float> pcm = read_wav(argv[2]);
    whisper_context_params wp = whisper_context_default_params();
    wp.use_gpu = true;
    whisper_context * w = whisper_init_from_file_with_params(argv[1], wp);
    check("whisper and llama load in one process on one ggml", w != nullptr && m != nullptr && !pcm.empty(),
          std::string("whisper ") + (w ? "loaded" : "refused") + ", llama " + (m ? "loaded" : "refused") +
              ", samples " + std::to_string(pcm.size()));
    if (w == nullptr || m == nullptr || pcm.empty()) {
        std::printf("summary: %d pass, %d fail\n", passes, fails + 1);
        return 1;
    }

    const std::string first  = transcribe(w, pcm);
    const std::string text   = generate(m, "The capital of France is", 8);
    const std::string second = transcribe(w, pcm);
    check("whisper transcribes the sample", lower(first).find("ask not what your country can do for you") != std::string::npos, first);
    check("llama, through ngamia's batch between the transcriptions, generates what it did alone", !alone.empty() && text == alone,
          "alone '" + alone + "', between '" + text + "'");
    check("the second transcription, after llama ran, is the first", first == second, second);

    whisper_free(w);
    llama_model_free(m);
    std::printf("summary: %d pass, %d fail\n", passes, fails);
    return fails == 0 ? 0 : 1;
}
