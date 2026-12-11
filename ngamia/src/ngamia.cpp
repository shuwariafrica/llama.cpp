// ngamia's C layer over llama.cpp's common/. Every entry point catches what common/ throws and checks its asserts'
// preconditions first (an entry the batch would refuse, a row with no logits, an end-of-generation token the grammar
// would abort on), so no C++ exception and no GGML_ASSERT crosses into a caller.

#include "ngamia.h"

#include "chat.h"
#include "common.h"
#include "fit.h"
#include "json-schema-to-grammar.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "hash/hash.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {

char * dup_c(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p != nullptr) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

void say(char ** message, const std::string & text) {
    if (message != nullptr) {
        *message = dup_c(text);
    }
}

void quiet(char ** message) {
    if (message != nullptr) {
        *message = nullptr;
    }
}

std::string str_or_empty(const char * s) { return s == nullptr ? std::string() : std::string(s); }

}  // namespace

extern "C" void ngamia_free(void * p) { std::free(p); }

// --------------------------------------------------------------------------------------------------------
// Backends

namespace {
// ggml's file names for a backend library (ggml-backend-reg.cpp: backend_filename_prefix and _extension).
#if defined(_WIN32)
const char * const k_prefix = "ggml-";
const char * const k_suffix = ".dll";
#elif defined(__APPLE__)
const char * const k_prefix = "libggml-";
const char * const k_suffix = ".so";
#else
const char * const k_prefix = "libggml-";
const char * const k_suffix = ".so";
#endif

// The backend a library file names: "vulkan" for libggml-vulkan.so, "cpu" for libggml-cpu-haswell.so; empty when
// the name is not a backend library's.
std::string backend_of(const std::string & file) {
    const std::string p = k_prefix, x = k_suffix;
    if (file.size() <= p.size() + x.size() || file.compare(0, p.size(), p) != 0 ||
        file.compare(file.size() - x.size(), x.size(), x) != 0) {
        return {};
    }
    std::string name = file.substr(p.size(), file.size() - p.size() - x.size());
    const size_t dash = name.find('-');
    if (dash != std::string::npos) {
        name = name.substr(0, dash);
    }
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return name;
}

bool registered(const std::string & backend) {
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        std::string n = ggml_backend_reg_name(ggml_backend_reg_get(i));
        std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (n == backend) {
            return true;
        }
    }
    return false;
}

bool is_cpu(ggml_backend_reg_t reg) {
    std::string n = ggml_backend_reg_name(reg);
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return n == "cpu";
}
}  // namespace

extern "C" ngamia_status ngamia_backends_load_dir(const char * dir, size_t * n_loaded) {
    if (n_loaded != nullptr) {
        *n_loaded = 0;
    }
    if (dir == nullptr || dir[0] == '\0') {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    // ggml_backend_load_all_from_path would also load what GGML_BACKEND_PATH names, and its best CPU variant: the
    // directory is read here instead, and the variable refused rather than ignored.
    if (std::getenv("GGML_BACKEND_PATH") != nullptr) {
        return NGAMIA_E_AMBIENT_BACKEND;
    }
    try {
        namespace fs = std::filesystem;
        std::vector<fs::path> files;
        for (const auto & e : fs::directory_iterator(fs::u8path(dir))) {
            if (e.is_regular_file()) {
                files.push_back(e.path());
            }
        }
        std::sort(files.begin(), files.end());
        size_t n = 0;
        for (const auto & f : files) {
            const std::string backend = backend_of(f.filename().string());
            if (backend.empty() || backend == "cpu" || backend == "base" || registered(backend)) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_load(f.string().c_str());
            if (reg == nullptr) {
                continue; // a library that cannot load, or reports itself unsupported here, is not registered
            }
            if (is_cpu(reg)) {
                ggml_backend_unload(reg);
                continue;
            }
            ++n;
        }
        if (n_loaded != nullptr) {
            *n_loaded = n;
        }
        return NGAMIA_OK;
    } catch (const std::exception &) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
}

extern "C" ngamia_status ngamia_backend_load_file(const char * path, ggml_backend_reg_t * out) {
    if (out != nullptr) {
        *out = nullptr;
    }
    if (path == nullptr || path[0] == '\0' || out == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        if (backend_of(std::filesystem::u8path(path).filename().string()) == "cpu") {
            return NGAMIA_E_UNSUPPORTED;
        }
        ggml_backend_reg_t reg = ggml_backend_load(path);
        if (reg == nullptr) {
            return NGAMIA_E_FAILED;
        }
        if (is_cpu(reg)) {
            ggml_backend_unload(reg);
            return NGAMIA_E_UNSUPPORTED;
        }
        *out = reg;
        return NGAMIA_OK;
    } catch (const std::exception &) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
}

extern "C" const struct ggml_backend_feature * ngamia_backend_features(ggml_backend_reg_t reg) {
    if (reg == nullptr) {
        return nullptr;
    }
    auto fn = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    return fn == nullptr ? nullptr : fn(reg);
}

extern "C" ngamia_status ngamia_init(void) {
    if (ggml_backend_reg_count() == 0) {
        return NGAMIA_E_NO_BACKEND;
    }
    try {
        llama_backend_init();
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

// --------------------------------------------------------------------------------------------------------
// Logs

namespace {
std::atomic<int32_t> log_minimum{ GGML_LOG_LEVEL_NONE };

// Per thread: the level a continuation line continues, the line being assembled, and the error lines since the last
// take: the first k_errors_kept of them, and a count of the rest.
constexpr size_t k_errors_kept = 16;
thread_local int32_t                  t_last_level = GGML_LOG_LEVEL_NONE;
thread_local std::string              t_line;
thread_local std::vector<std::string> t_errors;
thread_local uint64_t                 t_errors_dropped = 0;

struct collected_line {
    int32_t     level;
    std::string text;
};

struct collector {
    std::mutex                 m;
    std::condition_variable    cv;
    std::deque<collected_line> lines;
    size_t                     capacity = 0;
    uint64_t                   dropped  = 0;
};

collector & the_collector() {
    static collector c;
    return c;
}

enum class route { discard, stderr_lines, collect };
std::atomic<route> log_route{ route::discard };

// Every line passes here whatever the route: error lines are kept for ngamia_last_error.
void log_cb(enum ggml_log_level level, const char * text, void *) {
    if (text == nullptr) {
        return;
    }
    const int32_t l = level == GGML_LOG_LEVEL_CONT ? t_last_level : (int32_t) level;
    t_last_level = l;
    t_line += text;
    if (t_line.empty() || t_line.back() != '\n') {
        return; // a line arrives in pieces; it is routed whole
    }
    std::string line;
    line.swap(t_line);
    if (l == GGML_LOG_LEVEL_ERROR) {
        if (t_errors.size() < k_errors_kept) {
            t_errors.push_back(line.substr(0, line.size() - 1));
        } else {
            ++t_errors_dropped;
        }
    }
    if (l < log_minimum.load()) {
        return;
    }
    switch (log_route.load()) {
        case route::discard:
            break;
        case route::stderr_lines:
            std::fputs(line.c_str(), stderr);
            break;
        case route::collect: {
            collector & c = the_collector();
            {
                std::lock_guard<std::mutex> lock(c.m);
                if (c.capacity == 0) {
                    break;
                }
                if (c.lines.size() >= c.capacity) {
                    c.lines.pop_front();
                    ++c.dropped;
                }
                line.pop_back();
                c.lines.push_back({ l, std::move(line) });
            }
            c.cv.notify_one();
            break;
        }
    }
}

void install(route r, int32_t minimum) {
    log_minimum.store(minimum);
    log_route.store(r);
    llama_log_set(log_cb, nullptr);
    mtmd_log_set(log_cb, nullptr);
}
}  // namespace

extern "C" void ngamia_log_discard(void) { install(route::discard, GGML_LOG_LEVEL_NONE); }

extern "C" void ngamia_log_stderr(int32_t minimum) { install(route::stderr_lines, minimum); }

extern "C" void ngamia_log_collect(int32_t minimum, size_t capacity) {
    {
        collector & c = the_collector();
        std::lock_guard<std::mutex> lock(c.m);
        c.capacity = capacity;
        while (c.lines.size() > capacity) {
            c.lines.pop_front();
            ++c.dropped;
        }
    }
    install(route::collect, minimum);
}

extern "C" int32_t ngamia_log_take(int32_t timeout_ms, int32_t * level, char ** text, uint64_t * dropped) {
    if (level == nullptr || text == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    *text = nullptr;
    collector & c = the_collector();
    std::unique_lock<std::mutex> lock(c.m);
    c.cv.wait_for(lock, std::chrono::milliseconds(std::max(timeout_ms, 0)), [&] { return !c.lines.empty(); });
    if (dropped != nullptr) {
        *dropped = c.dropped;
        c.dropped = 0;
    }
    if (c.lines.empty()) {
        return 0;
    }
    *level = c.lines.front().level;
    *text  = dup_c(c.lines.front().text);
    c.lines.pop_front();
    return *text == nullptr ? NGAMIA_E_ALLOCATION : 1;
}

extern "C" char * ngamia_last_error(void) {
    if (t_errors.empty()) {
        return nullptr;
    }
    std::string text;
    for (const auto & e : t_errors) {
        text += e;
        text += '\n';
    }
    if (t_errors_dropped > 0) {
        text += std::to_string(t_errors_dropped) + " more error lines dropped\n";
    }
    text.pop_back();
    t_errors.clear();
    t_errors_dropped = 0;
    return dup_c(text);
}

extern "C" ngamia_status ngamia_random_bytes(uint8_t * out, size_t n) {
    if (out == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        std::random_device rd;
        for (size_t i = 0; i < n; i += 4) {
            const uint32_t r = rd();
            std::memcpy(out + i, &r, std::min<size_t>(4, n - i));
        }
        return NGAMIA_OK;
    } catch (...) {
        // no random device: the caller is told, never handed bytes that look random
        return NGAMIA_E_FAILED;
    }
}

extern "C" int32_t ngamia_ggml_type(const char * name) {
    if (name == nullptr) {
        return -1;
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((enum ggml_type) t);
        if (n != nullptr && std::strcmp(n, name) == 0) {
            return t;
        }
    }
    return -1;
}

#ifndef NGAMIA_CPU_LEVEL
#    define NGAMIA_CPU_LEVEL ""
#endif

extern "C" const char * ngamia_cpu_level(void) { return NGAMIA_CPU_LEVEL; }

extern "C" int32_t ngamia_cpu_math_threads(void) {
    try {
        return common_cpu_get_num_math();
    } catch (...) {
        return 1;
    }
}

// --------------------------------------------------------------------------------------------------------
// Memory kind

extern "C" void ngamia_context_memory_kind(const struct llama_context * ctx, bool swa_full, struct ngamia_memory_kind * out) {
    if (out == nullptr) {
        return;
    }
    *out = { NGAMIA_TRUNCATION_NONE, 0, 0 };
    if (ctx == nullptr || llama_get_memory(ctx) == nullptr) {
        return;
    }
    const llama_model * model = llama_get_model(ctx);
    // Recurrent and hybrid memory refuses a partial removal outside its snapshots
    // (llama-memory-recurrent.cpp seq_rm); with n_rs_seq snapshots it can roll back that far.
    if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
        const uint32_t rs = llama_n_rs_seq(ctx);
        if (rs > 0) {
            *out = { NGAMIA_TRUNCATION_ROLLBACK, 0, (int32_t) rs };
        } else {
            *out = { NGAMIA_TRUNCATION_WHOLE, 0, 0 };
        }
        return;
    }
    // A sliding-window cache kept whole holds every cell (llama-kv-cache-iswa.cpp: size_swa = size_base), as
    // attention does; one kept to the window drops positions before it, so a cut is decided against the first
    // position the memory still holds (llama.h: llama_memory_seq_pos_min).
    const int32_t n_swa = llama_model_n_swa(model);
    if (n_swa > 0 && !swa_full) {
        *out = { NGAMIA_TRUNCATION_WINDOW, n_swa, 0 };
        return;
    }
    *out = { NGAMIA_TRUNCATION_ANYWHERE, 0, 0 };
}

// --------------------------------------------------------------------------------------------------------
// Batch

struct ngamia_batch {
    common_batch       batch;
    llama_context *    ctx;
    int32_t            n_batch;  // llama_n_batch: llama_batch_ext refuses an entry past it
    int32_t            n_vocab;
    int32_t            n_seq;
    int32_t            n_embd;   // llama_model_n_embd_inp: a row of another width is refused
    int                kind = 0; // 0 empty, 1 tokens, 2 embedding rows
    std::vector<char>  outputs;  // which entries output in the last process call
};

namespace {
// Whether an entry of `kind` (1 token, 2 row) can join: room, and the batch's kind.
int32_t admit(const ngamia_batch * b, int kind) {
    if ((int32_t) b->batch.tokens.size() >= b->n_batch) {
        return NGAMIA_BATCH_FULL;
    }
    if (b->kind != 0 && b->kind != kind) {
        return NGAMIA_BATCH_MIXED;
    }
    return 0;
}
}  // namespace

extern "C" ngamia_batch * ngamia_batch_init(struct llama_context * ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    try {
        const llama_model * m = llama_get_model(ctx);
        return new ngamia_batch{ common_batch(ctx), ctx, (int32_t) llama_n_batch(ctx),
                                 llama_vocab_n_tokens(llama_model_get_vocab(m)), (int32_t) llama_n_seq_max(ctx),
                                 llama_model_n_embd_inp(m), 0, {} };
    } catch (...) {
        return nullptr;
    }
}

extern "C" void ngamia_batch_free(ngamia_batch * b) { delete b; }

extern "C" void ngamia_batch_clear(ngamia_batch * b) {
    if (b != nullptr) {
        b->batch.clear();
        b->kind = 0;
    }
}

extern "C" int32_t ngamia_batch_size(const ngamia_batch * b) { return b == nullptr ? 0 : (int32_t) b->batch.tokens.size(); }

extern "C" int32_t ngamia_batch_room(const ngamia_batch * b) {
    return b == nullptr ? 0 : std::max(0, b->n_batch - (int32_t) b->batch.tokens.size());
}

extern "C" int32_t ngamia_batch_add(ngamia_batch * b, llama_token token, llama_pos pos, llama_seq_id seq, bool output) {
    if (b == nullptr) {
        return NGAMIA_BATCH_FULL;
    }
    if (token < 0 || token >= b->n_vocab) {
        return NGAMIA_BATCH_BAD_TOKEN;
    }
    if (seq < 0 || seq >= b->n_seq) {
        return NGAMIA_BATCH_BAD_SEQ;
    }
    if (const int32_t r = admit(b, 1); r < 0) {
        return r;
    }
    try {
        b->kind = 1;
        return b->batch.add(token, pos, seq, output);
    } catch (...) {
        return NGAMIA_BATCH_FULL;
    }
}

extern "C" int32_t ngamia_batch_add_run(ngamia_batch * b, const llama_token * tokens, int32_t n, llama_pos pos0,
                                        llama_seq_id seq, bool output_last) {
    if (b == nullptr || (tokens == nullptr && n > 0) || n < 0) {
        return NGAMIA_BATCH_FULL;
    }
    int32_t i = 0;
    for (; i < n; ++i) {
        const int32_t r = ngamia_batch_add(b, tokens[i], pos0 + i, seq, output_last && i == n - 1);
        if (r < 0) {
            return i == 0 ? r : i;
        }
    }
    return i;
}

extern "C" int32_t ngamia_batch_positions_per_row(const ngamia_batch * b) { return b == nullptr ? 0 : b->batch.n_pos; }

extern "C" int32_t ngamia_batch_add_rows(ngamia_batch * b, const float * rows, int32_t n_rows, int32_t n_embd,
                                         const llama_pos * pos, llama_seq_id seq, bool output_last) {
    if (b == nullptr || rows == nullptr || pos == nullptr || n_rows < 0) {
        return NGAMIA_BATCH_FULL;
    }
    if (n_embd != b->n_embd) {
        return NGAMIA_BATCH_BAD_WIDTH;
    }
    if (seq < 0 || seq >= b->n_seq) {
        return NGAMIA_BATCH_BAD_SEQ;
    }
    for (int32_t r = 0; r < n_rows; ++r) {
        if (const int32_t a = admit(b, 2); a < 0) {
            return r == 0 ? a : r;
        }
        try {
            b->kind = 2;
            const llama_embd e = { rows + (size_t) r * n_embd, 1, (size_t) n_embd };
            b->batch.add_embd(e, pos + (size_t) r * b->batch.n_pos, seq, output_last && r == n_rows - 1);
        } catch (...) {
            return r == 0 ? NGAMIA_BATCH_FULL : r;
        }
    }
    return n_rows;
}

extern "C" int32_t ngamia_batch_process(ngamia_batch * b, bool non_causal) {
    if (b == nullptr) {
        return -1;
    }
    try {
        b->outputs.assign(b->batch.tokens.size(), 0);
        if (b->batch.tokens.empty()) {
            return 0;
        }
        if (non_causal) {
            llama_set_causal_attn(b->ctx, false);
        }
        const int32_t rc = llama_process(b->ctx, LLAMA_PROCESS_TYPE_DECODE, b->batch.get());
        if (non_causal) {
            llama_set_causal_attn(b->ctx, true);
        }
        if (rc == 0) {
            for (size_t i = 0; i < b->batch.tokens.size(); ++i) {
                b->outputs[i] = b->batch.tokens[i].output ? 1 : 0;
            }
        }
        return rc;
    } catch (...) {
        if (non_causal) {
            llama_set_causal_attn(b->ctx, true);
        }
        return -3;
    }
}

extern "C" bool ngamia_batch_is_output(const ngamia_batch * b, int32_t idx) {
    return b != nullptr && idx >= 0 && (size_t) idx < b->outputs.size() && b->outputs[idx] != 0;
}

// --------------------------------------------------------------------------------------------------------
// Sampler

struct ngamia_sampler {
    common_sampler *    s;
    const llama_vocab * vocab;
};

static void set_sampler_defaults(struct ngamia_sampler_params * out);

extern "C" void ngamia_sampler_default_params(struct ngamia_sampler_params * out) {
    if (out == nullptr) {
        return;
    }
    *out = {};
    out->reasoning_budget = -1;
    try {
        set_sampler_defaults(out);
    } catch (...) {
    }
}

static void set_sampler_defaults(struct ngamia_sampler_params * out) {
    common_params_sampling d;
    *out = {};
    out->seed              = d.seed;
    out->top_k             = d.top_k;
    out->top_p             = d.top_p;
    out->min_p             = d.min_p;
    out->typical_p         = d.typ_p;
    out->temperature       = d.temp;
    out->repeat_penalty    = d.penalty_repeat;
    out->frequency_penalty = d.penalty_freq;
    out->presence_penalty  = d.penalty_present;
    out->penalty_last_n    = d.penalty_last_n;
    out->min_keep          = d.min_keep;
    out->xtc_probability   = d.xtc_probability;
    out->xtc_threshold     = d.xtc_threshold;
    out->dynatemp_range    = d.dynatemp_range;
    out->dynatemp_exponent = d.dynatemp_exponent;
    out->dry_multiplier    = d.dry_multiplier;
    out->dry_base          = d.dry_base;
    out->dry_allowed_length = d.dry_allowed_length;
    out->dry_penalty_last_n = d.dry_penalty_last_n;
    out->adaptive_target   = d.adaptive_target;
    out->adaptive_decay    = d.adaptive_decay;
    out->mirostat          = d.mirostat;
    out->mirostat_tau      = d.mirostat_tau;
    out->mirostat_eta      = d.mirostat_eta;
    out->top_n_sigma       = d.top_n_sigma;
    out->ignore_eos        = d.ignore_eos;
    out->reasoning_budget  = -1;
}

static common_sampler_type to_common(enum ngamia_sampler_stage s) {
    switch (s) {
        case NGAMIA_STAGE_PENALTIES:   return COMMON_SAMPLER_TYPE_PENALTIES;
        case NGAMIA_STAGE_DRY:         return COMMON_SAMPLER_TYPE_DRY;
        case NGAMIA_STAGE_TOP_N_SIGMA: return COMMON_SAMPLER_TYPE_TOP_N_SIGMA;
        case NGAMIA_STAGE_TOP_K:       return COMMON_SAMPLER_TYPE_TOP_K;
        case NGAMIA_STAGE_TYPICAL_P:   return COMMON_SAMPLER_TYPE_TYPICAL_P;
        case NGAMIA_STAGE_TOP_P:       return COMMON_SAMPLER_TYPE_TOP_P;
        case NGAMIA_STAGE_MIN_P:       return COMMON_SAMPLER_TYPE_MIN_P;
        case NGAMIA_STAGE_XTC:         return COMMON_SAMPLER_TYPE_XTC;
        case NGAMIA_STAGE_TEMPERATURE: return COMMON_SAMPLER_TYPE_TEMPERATURE;
        case NGAMIA_STAGE_INFILL:      return COMMON_SAMPLER_TYPE_INFILL;
        case NGAMIA_STAGE_ADAPTIVE_P:  return COMMON_SAMPLER_TYPE_ADAPTIVE_P;
        case NGAMIA_STAGE_COUNT:       break;
    }
    return COMMON_SAMPLER_TYPE_NONE;
}

// The reverse maps exist so that a value a release adds to common/'s enums fails this build (-Werror=switch, no
// default): mapping only from ngamia's enums checks ngamia's cases, never common/'s.
[[maybe_unused]] static enum ngamia_sampler_stage from_common(common_sampler_type t) {
    switch (t) {
        case COMMON_SAMPLER_TYPE_NONE:        return NGAMIA_STAGE_COUNT;
        case COMMON_SAMPLER_TYPE_DRY:         return NGAMIA_STAGE_DRY;
        case COMMON_SAMPLER_TYPE_TOP_K:       return NGAMIA_STAGE_TOP_K;
        case COMMON_SAMPLER_TYPE_TOP_P:       return NGAMIA_STAGE_TOP_P;
        case COMMON_SAMPLER_TYPE_MIN_P:       return NGAMIA_STAGE_MIN_P;
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return NGAMIA_STAGE_TYPICAL_P;
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return NGAMIA_STAGE_TEMPERATURE;
        case COMMON_SAMPLER_TYPE_XTC:         return NGAMIA_STAGE_XTC;
        case COMMON_SAMPLER_TYPE_INFILL:      return NGAMIA_STAGE_INFILL;
        case COMMON_SAMPLER_TYPE_PENALTIES:   return NGAMIA_STAGE_PENALTIES;
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return NGAMIA_STAGE_TOP_N_SIGMA;
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return NGAMIA_STAGE_ADAPTIVE_P;
    }
    return NGAMIA_STAGE_COUNT;
}

[[maybe_unused]] static enum ngamia_tool_choice from_common(common_chat_tool_choice_mode m) {
    switch (m) {
        case COMMON_CHAT_TOOL_CHOICE_AUTO:     return NGAMIA_TOOL_CHOICE_AUTO;
        case COMMON_CHAT_TOOL_CHOICE_REQUIRED: return NGAMIA_TOOL_CHOICE_REQUIRED;
        case COMMON_CHAT_TOOL_CHOICE_NONE:     return NGAMIA_TOOL_CHOICE_NONE;
    }
    return NGAMIA_TOOL_CHOICE_AUTO;
}

static common_params_sampling to_common(const struct llama_vocab * vocab, const struct ngamia_sampler_params & p) {
    common_params_sampling c;
    c.seed            = p.seed;
    c.top_k           = p.top_k;
    c.top_p           = p.top_p;
    c.min_p           = p.min_p;
    c.typ_p           = p.typical_p;
    c.temp            = p.temperature;
    c.penalty_repeat  = p.repeat_penalty;
    c.penalty_freq    = p.frequency_penalty;
    c.penalty_present = p.presence_penalty;
    c.penalty_last_n  = p.penalty_last_n;
    c.min_keep           = p.min_keep;
    c.xtc_probability    = p.xtc_probability;
    c.xtc_threshold      = p.xtc_threshold;
    c.dynatemp_range     = p.dynatemp_range;
    c.dynatemp_exponent  = p.dynatemp_exponent;
    c.dry_multiplier     = p.dry_multiplier;
    c.dry_base           = p.dry_base;
    c.dry_allowed_length = p.dry_allowed_length;
    c.dry_penalty_last_n = p.dry_penalty_last_n;
    if (p.dry_breakers != nullptr) {
        c.dry_sequence_breakers.clear();
        for (size_t i = 0; i < p.n_dry_breakers; ++i) {
            c.dry_sequence_breakers.emplace_back(str_or_empty(p.dry_breakers[i]));
        }
    }
    c.adaptive_target    = p.adaptive_target;
    c.adaptive_decay     = p.adaptive_decay;
    c.mirostat           = p.mirostat;
    c.mirostat_tau       = p.mirostat_tau;
    c.mirostat_eta       = p.mirostat_eta;
    c.top_n_sigma        = p.top_n_sigma;
    c.ignore_eos         = p.ignore_eos;
    if (p.stages != nullptr) {
        c.samplers.clear();
        for (size_t i = 0; i < p.n_stages; ++i) {
            c.samplers.push_back(to_common(p.stages[i]));
        }
    } else if (p.adaptive_target >= 0) {
        // adaptive-p acts only as a stage of the order (common/sampling.cpp, use_adaptive_p): set under common's own
        // order, it is that order's last stage
        c.samplers.push_back(COMMON_SAMPLER_TYPE_ADAPTIVE_P);
    }
    c.no_perf         = true;
    if (p.grammar != nullptr && p.grammar[0] != '\0') {
        const common_grammar_type type = p.grammar_origin == NGAMIA_GRAMMAR_TEMPLATE ? COMMON_GRAMMAR_TYPE_TOOL_CALLS
                                       : p.grammar_origin == NGAMIA_GRAMMAR_SCHEMA   ? COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT
                                                                                     : COMMON_GRAMMAR_TYPE_USER;
        c.grammar = { type, std::string(p.grammar) };
    }
    c.grammar_lazy = p.grammar_lazy;
    std::vector<common_grammar_trigger> triggers;
    for (size_t i = 0; i < p.n_triggers; ++i) {
        const auto & t = p.triggers[i];
        common_grammar_trigger ct;
        switch (t.kind) {
            case NGAMIA_TRIGGER_WORD:         ct.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD; break;
            case NGAMIA_TRIGGER_PATTERN:      ct.type = COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN; break;
            case NGAMIA_TRIGGER_PATTERN_FULL: ct.type = COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL; break;
            case NGAMIA_TRIGGER_TOKEN:        ct.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN; break;
        }
        ct.value = str_or_empty(t.value);
        ct.token = t.token;
        triggers.push_back(ct);
    }
    std::vector<std::string> preserved;
    for (size_t i = 0; i < p.n_preserved; ++i) {
        preserved.emplace_back(str_or_empty(p.preserved[i]));
    }
    common_sampling_add_preserved_tokens(c, vocab, preserved);
    common_sampling_add_grammar_triggers(c, vocab, triggers);
    for (size_t i = 0; i < p.n_logit_bias; ++i) {
        c.logit_bias.push_back(p.logit_bias[i]);
    }
    if (p.ignore_eos) {
        // common_init's own handling (common/common.cpp): every end-of-generation token biased away
        for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
            if (llama_vocab_is_eog(vocab, i)) {
                c.logit_bias.push_back({ i, -INFINITY });
            }
        }
    }
    c.generation_prompt = str_or_empty(p.generation_prompt);
    if (p.reasoning_budget >= 0 && p.reasoning_start != nullptr && p.reasoning_end != nullptr) {
        // As the server builds them (tools/server/server-schema.cpp): the tags tokenised with special tokens
        // parsed, the forced sequence being the message followed by the first end tag.
        c.reasoning_budget_tokens = p.reasoning_budget;
        c.reasoning_budget_start  = common_tokenize(vocab, p.reasoning_start, false, true);
        llama_tokens end          = common_tokenize(vocab, p.reasoning_end, false, true);
        c.reasoning_budget_end.push_back(end);
        llama_tokens forced = end;
        if (p.reasoning_message != nullptr && p.reasoning_message[0] != '\0') {
            llama_tokens msg = common_tokenize(vocab, p.reasoning_message, false, true);
            forced.insert(forced.begin(), msg.begin(), msg.end());
        }
        c.reasoning_budget_forced = forced;
    }
    return c;
}

// What common_sampler_init would assert on ("unknown sampler type", "unknown mirostat version") or read past, and a value
// the C enums do not name, which would map to no stage or trigger: the reason it is refused, or nullptr.
static const char * sampler_params_refusal(const struct ngamia_sampler_params & p) {
    if ((p.stages == nullptr && p.n_stages > 0) || (p.triggers == nullptr && p.n_triggers > 0) ||
        (p.preserved == nullptr && p.n_preserved > 0) || (p.logit_bias == nullptr && p.n_logit_bias > 0)) {
        return "an array is NULL where its count is not 0";
    }
    for (size_t i = 0; i < p.n_stages; ++i) {
        if ((int) p.stages[i] < 0 || (int) p.stages[i] >= NGAMIA_STAGE_COUNT) {
            return "a stage of the chain is no ngamia_sampler_stage";
        }
    }
    if (p.mirostat < 0 || p.mirostat > 2) {
        return "the Mirostat version is not 0, 1 or 2";
    }
    for (size_t i = 0; i < p.n_triggers; ++i) {
        if ((int) p.triggers[i].kind < NGAMIA_TRIGGER_WORD || (int) p.triggers[i].kind > NGAMIA_TRIGGER_TOKEN) {
            return "a grammar trigger kind is no ngamia_grammar_trigger_kind";
        }
    }
    if ((int) p.grammar_origin < NGAMIA_GRAMMAR_PROGRAM || (int) p.grammar_origin > NGAMIA_GRAMMAR_TEMPLATE) {
        return "the grammar origin is no ngamia_grammar_origin";
    }
    return nullptr;
}

extern "C" ngamia_sampler * ngamia_sampler_init(const struct llama_model * model, const struct ngamia_sampler_params * params,
                                                char ** message) {
    quiet(message);
    if (model == nullptr || params == nullptr) {
        say(message, "model and params are required");
        return nullptr;
    }
    if (const char * refusal = sampler_params_refusal(*params)) {
        say(message, refusal);
        return nullptr;
    }
    try {
        common_params_sampling c = to_common(llama_model_get_vocab(model), *params);
        common_sampler * s = common_sampler_init(model, c);
        if (s == nullptr) {
            say(message, "the grammar does not parse");
            return nullptr;
        }
        return new ngamia_sampler{ s, llama_model_get_vocab(model) };
    } catch (const std::exception & e) {
        say(message, e.what());
        return nullptr;
    }
}

extern "C" void ngamia_sampler_free(ngamia_sampler * s) {
    if (s != nullptr) {
        try {
            common_sampler_free(s->s);
        } catch (...) {
        }
        delete s;
    }
}

extern "C" ngamia_sampler * ngamia_sampler_clone(const ngamia_sampler * s) {
    if (s == nullptr) {
        return nullptr;
    }
    try {
        common_sampler * c = common_sampler_clone(s->s);
        return c == nullptr ? nullptr : new ngamia_sampler{ c, s->vocab };
    } catch (...) {
        return nullptr;
    }
}

extern "C" void ngamia_sampler_reset(ngamia_sampler * s) {
    if (s != nullptr) {
        try {
            common_sampler_reset(s->s);
        } catch (...) {
        }
    }
}

extern "C" ngamia_status ngamia_sampler_sample(ngamia_sampler * s, const ngamia_batch * last, int32_t idx, llama_token * out) {
    if (out != nullptr) {
        *out = LLAMA_TOKEN_NULL;
    }
    if (s == nullptr || last == nullptr || out == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    // common_sampler_sample asserts the row has logits (common/sampling.cpp, set_logits): only an entry that output
    // in the last process call does
    if (!ngamia_batch_is_output(last, idx)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        const llama_token t = common_sampler_sample(s->s, last->ctx, idx);
        common_sampler_accept(s->s, t, true);
        *out = t;
        return NGAMIA_OK;
    } catch (const std::exception &) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_sampler_accept_input(ngamia_sampler * s, const llama_token * tokens, int32_t n) {
    if (s == nullptr || n < 0 || (n > 0 && tokens == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        // not generated: the chain's penalties take the token; the grammar and the budget are not touched
        // (common/sampling.cpp: common_sampler_accept, accept_grammar = is_generated && ...)
        for (int32_t i = 0; i < n; ++i) {
            common_sampler_accept(s->s, tokens[i], false);
        }
        return NGAMIA_OK;
    } catch (const std::exception &) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_sampler_replay(ngamia_sampler * s, const llama_token * tokens, int32_t n) {
    if (s == nullptr || n < 0 || (n > 0 && tokens == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        for (int32_t i = 0; i < n; ++i) {
            // the grammar aborts on an end-of-generation token it does not accept (llama-grammar.cpp,
            // llama_grammar_accept_impl): such a token never reaches it
            if (llama_vocab_is_eog(s->vocab, tokens[i])) {
                common_sampler_reset(s->s);
                return NGAMIA_E_INVALID_INPUT;
            }
            common_sampler_accept(s->s, tokens[i], true);
        }
        return NGAMIA_OK;
    } catch (const std::exception &) {
        // the grammar refused a token and its stacks are gone: the sampler starts again
        common_sampler_reset(s->s);
        return NGAMIA_E_INVALID_INPUT;
    }
}

extern "C" ngamia_status ngamia_sampler_sample_and_accept_n(ngamia_sampler * s, const ngamia_batch * last, const int32_t * idxs,
                                                            const llama_token * draft, int32_t n_draft, llama_token * out,
                                                            int32_t * n_out) {
    if (n_out != nullptr) {
        *n_out = 0;
    }
    if (s == nullptr || last == nullptr || idxs == nullptr || out == nullptr || n_out == nullptr || n_draft < 0 ||
        (n_draft > 0 && draft == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    for (int32_t i = 0; i <= n_draft; ++i) {
        if (!ngamia_batch_is_output(last, idxs[i])) {
            return NGAMIA_E_INVALID_ARGUMENT;
        }
    }
    try {
        std::vector<int> ix(idxs, idxs + n_draft + 1);
        llama_tokens d(draft, draft + n_draft);
        const auto ids = common_sampler_sample_and_accept_n(s->s, last->ctx, ix, d);
        for (size_t i = 0; i < ids.size() && i <= (size_t) n_draft; ++i) {
            out[i] = ids[i];
        }
        *n_out = (int32_t) std::min<size_t>(ids.size(), (size_t) n_draft + 1);
        return NGAMIA_OK;
    } catch (const std::exception &) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" bool ngamia_sampler_reasoning_end(ngamia_sampler * s) {
    try {
        return s != nullptr && common_sampler_reasoning_budget_force(s->s);
    } catch (...) {
        return false;
    }
}

// --------------------------------------------------------------------------------------------------------
// JSON Schema

extern "C" ngamia_status ngamia_json_schema_to_grammar(const char * schema, size_t schema_len, char ** grammar,
                                                       size_t * grammar_len, char ** message) {
    quiet(message);
    if (schema == nullptr || grammar == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    *grammar = nullptr;
    try {
        const common_json j = common_json::parse(std::string(schema, schema_len));
        const std::string g = json_schema_to_grammar(j);
        *grammar = dup_c(g);
        if (*grammar == nullptr) {
            return NGAMIA_E_ALLOCATION;
        }
        if (grammar_len != nullptr) {
            *grammar_len = g.size();
        }
        return NGAMIA_OK;
    } catch (const std::exception & e) {
        say(message, e.what());
        return NGAMIA_E_INVALID_INPUT;
    }
}

// --------------------------------------------------------------------------------------------------------
// Chat

struct ngamia_chat_templates {
    common_chat_templates_ptr t;
    bool explicit_template;
    std::vector<std::string> effort_levels;
    std::vector<const char *> effort_ptrs;
};

extern "C" ngamia_chat_templates * ngamia_chat_templates_init(const struct llama_model * model, const char * override_src,
                                                              char ** message) {
    quiet(message);
    if (model == nullptr) {
        say(message, "model is required");
        return nullptr;
    }
    try {
        auto t = common_chat_templates_init(model, str_or_empty(override_src));
        if (!t) {
            say(message, "the chat template does not parse");
            return nullptr;
        }
        auto * r = new ngamia_chat_templates{ std::move(t), false, {}, {} };
        r->explicit_template = common_chat_templates_was_explicit(r->t.get());
        const common_json caps = common_chat_templates_get_caps(r->t.get());
        if (caps.contains("reasoning_effort_levels")) {
            const auto & lv = caps.at("reasoning_effort_levels");
            for (size_t i = 0; i < lv.size(); ++i) {
                r->effort_levels.push_back(lv.at(i).get<std::string>());
            }
        }
        for (const auto & s : r->effort_levels) {
            r->effort_ptrs.push_back(s.c_str());
        }
        return r;
    } catch (const std::exception & e) {
        say(message, e.what());
        return nullptr;
    }
}

extern "C" void ngamia_chat_templates_free(ngamia_chat_templates * t) { delete t; }

extern "C" void ngamia_chat_templates_caps(const ngamia_chat_templates * t, struct ngamia_chat_caps * out) {
    if (t == nullptr || out == nullptr) {
        return;
    }
    *out = {};
    try {
        const common_json caps = common_chat_templates_get_caps(t->t.get());
        auto flag = [&](const char * k) { return caps.contains(k) && caps.at(k).is_boolean() && caps.at(k).get<bool>(); };
        out->tools               = flag("supports_tools");
        out->tool_calls          = flag("supports_tool_calls");
        out->system_role         = flag("supports_system_role");
        out->parallel_tool_calls = flag("supports_parallel_tool_calls");
        out->preserve_reasoning  = flag("supports_preserve_reasoning");
        out->reasoning_effort    = flag("supports_reasoning_effort");
        out->string_content      = flag("supports_string_content");
        out->typed_content       = flag("supports_typed_content");
        out->object_arguments    = flag("supports_object_arguments");
        out->thinking            = common_chat_templates_support_enable_thinking(t->t.get());
        out->n_effort_levels     = t->effort_ptrs.size();
        out->effort_levels       = t->effort_ptrs.empty() ? nullptr : t->effort_ptrs.data();
    } catch (...) {
        *out = {};
    }
}

struct ngamia_chat_session {
    common_chat_session session;
    std::string media_marker; // drawn at random for this render: only a media part places media
    size_t n_media = 0;
    common_chat_msg previous;
    std::vector<common_chat_msg_diff> diffs;
    std::string grammar;
    std::string generation_prompt;
    std::string thinking_start;
    std::string thinking_end;
    std::vector<common_grammar_trigger> triggers_src;
    std::vector<ngamia_grammar_trigger> triggers;
    bool lazy = false;
    bool finished = false;
};

// A marker no message text can predict: 128 random bits, so a person's own text (mtmd's default "<__media__>"
// included) never places media.
static std::string draw_marker() {
    std::random_device rd;
    char buf[48];
    std::snprintf(buf, sizeof buf, "<ngamia-media-%08x%08x%08x%08x>", rd(), rd(), rd(), rd());
    return buf;
}

static common_chat_msg to_msg(const ngamia_chat_message & m, const std::string & marker, size_t & n_media) {
    common_chat_msg r;
    r.role              = str_or_empty(m.role);
    bool media = false;
    for (size_t i = 0; i < m.n_parts; ++i) {
        media = media || m.parts[i].kind == NGAMIA_PART_MEDIA;
    }
    if (!media) {
        // text alone: one content string, the parts joined as written
        for (size_t i = 0; i < m.n_parts; ++i) {
            r.content += str_or_empty(m.parts[i].text);
        }
    } else {
        for (size_t i = 0; i < m.n_parts; ++i) {
            common_chat_msg_content_part part;
            if (m.parts[i].kind == NGAMIA_PART_MEDIA) {
                part.type = "media_marker";
                part.text = marker;
                ++n_media;
            } else {
                part.type = "text";
                part.text = str_or_empty(m.parts[i].text);
            }
            r.content_parts.push_back(part);
        }
    }
    r.reasoning_content = str_or_empty(m.reasoning);
    r.tool_name         = str_or_empty(m.tool_name);
    r.tool_call_id      = str_or_empty(m.tool_call_id);
    for (size_t i = 0; i < m.n_tool_calls; ++i) {
        r.tool_calls.push_back({ str_or_empty(m.tool_calls[i].name), str_or_empty(m.tool_calls[i].arguments),
                                 str_or_empty(m.tool_calls[i].id) });
    }
    return r;
}

// A value the C enums do not name is refused rather than read as another choice (an unknown tool choice is not "auto"),
// and an array NULL where its count is not 0 rather than read: the reason, or nullptr.
static const char * chat_inputs_refusal(const struct ngamia_chat_inputs & in) {
    if ((in.tools == nullptr && in.n_tools > 0) || (in.allowed_tools == nullptr && in.n_allowed_tools > 0)) {
        return "an array is NULL where its count is not 0";
    }
    if ((int) in.tool_choice < NGAMIA_TOOL_CHOICE_AUTO || (int) in.tool_choice > NGAMIA_TOOL_CHOICE_NONE) {
        return "the tool choice is no ngamia_tool_choice";
    }
    for (size_t i = 0; i < in.n_messages; ++i) {
        const ngamia_chat_message & m = in.messages[i];
        if ((m.parts == nullptr && m.n_parts > 0) || (m.tool_calls == nullptr && m.n_tool_calls > 0)) {
            return "an array is NULL where its count is not 0";
        }
        for (size_t j = 0; j < m.n_parts; ++j) {
            if ((int) m.parts[j].kind != NGAMIA_PART_TEXT && (int) m.parts[j].kind != NGAMIA_PART_MEDIA) {
                return "a message part kind is no ngamia_chat_part_kind";
            }
        }
    }
    return nullptr;
}

extern "C" ngamia_chat_session * ngamia_chat_session_init(const ngamia_chat_templates * t, const struct llama_vocab * vocab,
                                                          const struct ngamia_chat_inputs * in, char ** message) {
    quiet(message);
    if (t == nullptr || vocab == nullptr || in == nullptr || (in->n_messages > 0 && in->messages == nullptr)) {
        say(message, "templates, vocab and inputs are required");
        return nullptr;
    }
    if (const char * refusal = chat_inputs_refusal(*in)) {
        say(message, refusal);
        return nullptr;
    }
    try {
        const std::string marker = draw_marker();
        size_t n_media = 0;
        common_chat_templates_inputs inputs;
        for (size_t i = 0; i < in->n_messages; ++i) {
            inputs.messages.push_back(to_msg(in->messages[i], marker, n_media));
        }
        for (size_t i = 0; i < in->n_tools; ++i) {
            inputs.tools.push_back({ str_or_empty(in->tools[i].name), str_or_empty(in->tools[i].description),
                                     str_or_empty(in->tools[i].parameters) });
        }
        switch (in->tool_choice) {
            case NGAMIA_TOOL_CHOICE_AUTO:     inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO; break;
            case NGAMIA_TOOL_CHOICE_REQUIRED: inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED; break;
            case NGAMIA_TOOL_CHOICE_NONE:     inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE; break;
        }
        for (size_t i = 0; i < in->n_allowed_tools; ++i) {
            inputs.tool_choice.allowed.push_back(str_or_empty(in->allowed_tools[i]));
        }
        inputs.parallel_tool_calls   = in->parallel_tool_calls;
        inputs.enable_thinking       = in->enable_thinking;
        inputs.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.json_schema           = str_or_empty(in->json_schema);
        inputs.grammar               = str_or_empty(in->grammar);
        inputs.add_generation_prompt = in->add_generation_prompt;
        inputs.use_jinja             = true;
        // The template reads the time the caller gives, never the clock, so a render is a function of its inputs.
        inputs.now = std::chrono::system_clock::time_point(std::chrono::seconds(in->now));
        inputs.utc_offset = std::chrono::seconds(in->utc_offset);
        if (in->reasoning_effort != nullptr) {
            // a template kwarg is JSON text: the level is written as a JSON string, escaped
            inputs.chat_template_kwargs["reasoning_effort"] = common_json(std::string(in->reasoning_effort)).dump();
        }

        auto * s = new ngamia_chat_session{ common_chat_session(t->t.get(), vocab, inputs), marker, n_media, {}, {}, {}, {}, {}, {}, {}, {}, false, false };
        common_params_sampling sp;
        s->session.apply_sampling(sp);
        s->grammar           = sp.grammar.grammar;
        s->lazy              = sp.grammar_lazy;
        s->generation_prompt = sp.generation_prompt;
        s->thinking_start    = s->session.thinking_start_tag();
        s->thinking_end      = s->session.thinking_end_tags().empty() ? std::string() : s->session.thinking_end_tags().front();
        s->triggers_src      = sp.grammar_triggers;
        for (const auto & tr : s->triggers_src) {
            ngamia_grammar_trigger nt{};
            switch (tr.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:         nt.kind = NGAMIA_TRIGGER_WORD; break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:      nt.kind = NGAMIA_TRIGGER_PATTERN; break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: nt.kind = NGAMIA_TRIGGER_PATTERN_FULL; break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:        nt.kind = NGAMIA_TRIGGER_TOKEN; break;
            }
            nt.value = tr.value.c_str();
            nt.token = tr.token;
            s->triggers.push_back(nt);
        }
        s->previous.role = "assistant";
        return s;
    } catch (const std::exception & e) {
        say(message, e.what());
        return nullptr;
    }
}

extern "C" void ngamia_chat_session_free(ngamia_chat_session * s) { delete s; }

extern "C" int32_t ngamia_chat_session_prompt_tokens(const ngamia_chat_session * s, const struct llama_vocab * vocab, bool add_bos,
                                                     llama_token * out, int32_t cap) {
    if (s == nullptr || vocab == nullptr || cap < 0 || (cap > 0 && out == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    if (s->n_media > 0) {
        return NGAMIA_E_UNSUPPORTED;
    }
    try {
        std::vector<llama_token> all;
        if (add_bos && llama_vocab_get_add_bos(vocab)) {
            all.push_back(llama_vocab_bos(vocab));
        }
        for (const auto & part : s->session.prompt().parts) {
            // A part that came from a message is plain text: its special tokens are not parsed
            // (common/chat.h: common_chat_prompt_part::is_input).
            const auto toks = common_tokenize(vocab, part.text, false, !part.is_input);
            all.insert(all.end(), toks.begin(), toks.end());
        }
        for (int32_t i = 0; i < cap && i < (int32_t) all.size(); ++i) {
            out[i] = all[i];
        }
        return (int32_t) all.size();
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_chat_session_prompt_chunks(const ngamia_chat_session * s, mtmd_context * projector,
                                                          const mtmd_bitmap * const * bitmaps, size_t n_bitmaps, bool add_bos,
                                                          mtmd_input_chunks * out) {
    if (s == nullptr || projector == nullptr || out == nullptr || (n_bitmaps > 0 && bitmaps == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    if (n_bitmaps != s->n_media) {
        return NGAMIA_E_INVALID_INPUT;
    }
    try {
        // The parts in order: template text parses its special tokens, message text does not, and the session's
        // own marker, found only in message text, places the next bitmap.
        std::vector<mtmd_input_text> text_parts;
        std::vector<mtmd_input_part> parts;
        size_t next_bitmap = 0;
        std::vector<std::pair<std::string, bool>> pieces; // text, parse_special
        std::vector<long> order;                          // >= 0 piece index, < 0 bitmap (-1 - index)
        for (const auto & part : s->session.prompt().parts) {
            if (!part.is_input || s->n_media == 0) {
                pieces.push_back({ part.text, !part.is_input });
                order.push_back((long) pieces.size() - 1);
                continue;
            }
            size_t at = 0;
            while (true) {
                const size_t m = part.text.find(s->media_marker, at);
                if (m == std::string::npos) {
                    pieces.push_back({ part.text.substr(at), false });
                    order.push_back((long) pieces.size() - 1);
                    break;
                }
                pieces.push_back({ part.text.substr(at, m - at), false });
                order.push_back((long) pieces.size() - 1);
                if (next_bitmap >= n_bitmaps) {
                    return NGAMIA_E_INVALID_INPUT;
                }
                order.push_back(-1 - (long) next_bitmap++);
                at = m + s->media_marker.size();
            }
        }
        if (next_bitmap != n_bitmaps) {
            return NGAMIA_E_INVALID_INPUT;
        }
        text_parts.reserve(pieces.size());
        for (const auto & p : pieces) {
            text_parts.push_back({ p.first.c_str(), p.first.size(), false, p.second });
        }
        for (const long o : order) {
            if (o >= 0) {
                if (pieces[(size_t) o].first.empty()) {
                    continue;
                }
                parts.push_back({ &text_parts[(size_t) o], nullptr });
            } else {
                parts.push_back({ nullptr, bitmaps[(size_t) (-1 - o)] });
            }
        }
        std::vector<const mtmd_input_part *> ptrs;
        for (const auto & p : parts) {
            ptrs.push_back(&p);
        }
        return mtmd_tokenize_from_parts(projector, out, ptrs.data(), ptrs.size(), add_bos) == 0 ? NGAMIA_OK : NGAMIA_E_FAILED;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" char * ngamia_chat_session_prompt_text(const ngamia_chat_session * s) {
    try {
        return s == nullptr ? nullptr : dup_c(s->session.prompt().str());
    } catch (...) {
        return nullptr;
    }
}

extern "C" void ngamia_chat_session_sampler_params(const ngamia_chat_session * s, struct ngamia_sampler_params * p) {
    if (s == nullptr || p == nullptr) {
        return;
    }
    p->grammar           = s->grammar.empty() ? p->grammar : s->grammar.c_str();
    p->grammar_origin    = s->grammar.empty() ? p->grammar_origin : NGAMIA_GRAMMAR_TEMPLATE;
    p->grammar_lazy      = s->grammar.empty() ? p->grammar_lazy : s->lazy;
    p->triggers          = s->triggers.empty() ? nullptr : s->triggers.data();
    p->n_triggers        = s->triggers.size();
    p->generation_prompt = s->generation_prompt.c_str();
    if (!s->thinking_start.empty() && !s->thinking_end.empty()) {
        p->reasoning_start = s->thinking_start.c_str();
        p->reasoning_end   = s->thinking_end.c_str();
    }
}

extern "C" int32_t ngamia_chat_session_n_stops(const ngamia_chat_session * s) {
    return s == nullptr ? 0 : (int32_t) s->session.additional_stops().size();
}

extern "C" const char * ngamia_chat_session_stop(const ngamia_chat_session * s, int32_t i) {
    if (s == nullptr || i < 0 || i >= (int32_t) s->session.additional_stops().size()) {
        return nullptr;
    }
    return s->session.additional_stops()[i].c_str();
}

static int32_t record_diffs(ngamia_chat_session * s, const common_chat_msg & now) {
    s->diffs = common_chat_msg_diff::compute_diffs(s->previous, now);
    s->previous = now;
    return (int32_t) s->diffs.size();
}

extern "C" int32_t ngamia_chat_session_feed(ngamia_chat_session * s, const char * text, size_t len, llama_token token) {
    if (s == nullptr || (text == nullptr && len > 0)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    if (s->finished) {
        return NGAMIA_E_INVALID_ARGUMENT; // common_chat_session::feed asserts after finish
    }
    try {
        common_chat_input chunk;
        chunk.append(std::string(text, len), token);
        const common_chat_msg & now = s->session.feed(chunk);
        return record_diffs(s, now);
    } catch (const std::exception &) {
        return NGAMIA_E_INVALID_INPUT;
    }
}

extern "C" int32_t ngamia_chat_session_finish(ngamia_chat_session * s) {
    if (s == nullptr || s->finished) {
        return NGAMIA_E_INVALID_ARGUMENT; // finish twice asserts
    }
    s->finished = true;
    try {
        const common_chat_msg & now = s->session.finish();
        return record_diffs(s, now);
    } catch (const std::exception &) {
        return NGAMIA_E_INVALID_INPUT;
    }
}

extern "C" void ngamia_chat_session_delta(const ngamia_chat_session * s, int32_t i, struct ngamia_chat_delta * out) {
    if (out == nullptr) {
        return;
    }
    *out = { "", "", -1, nullptr, nullptr, nullptr };
    if (s == nullptr || i < 0 || i >= (int32_t) s->diffs.size()) {
        return;
    }
    const auto & d = s->diffs[i];
    out->reasoning = d.reasoning_content_delta.c_str();
    out->content   = d.content_delta.c_str();
    if (d.tool_call_index != std::string::npos) {
        out->tool_index     = (int32_t) d.tool_call_index;
        out->tool_name      = d.tool_call_delta.name.c_str();
        out->tool_id        = d.tool_call_delta.id.c_str();
        out->tool_arguments = d.tool_call_delta.arguments.c_str();
    }
}

extern "C" const char * ngamia_chat_session_content(const ngamia_chat_session * s) {
    return s == nullptr ? nullptr : s->previous.content.c_str();
}

extern "C" const char * ngamia_chat_session_reasoning(const ngamia_chat_session * s) {
    return s == nullptr ? nullptr : s->previous.reasoning_content.c_str();
}

extern "C" int32_t ngamia_chat_session_n_tool_calls(const ngamia_chat_session * s) {
    return s == nullptr ? 0 : (int32_t) s->previous.tool_calls.size();
}

extern "C" void ngamia_chat_session_tool_call(const ngamia_chat_session * s, int32_t i, struct ngamia_chat_tool_call * out) {
    if (out == nullptr) {
        return;
    }
    *out = { nullptr, nullptr, nullptr };
    if (s == nullptr || i < 0 || i >= (int32_t) s->previous.tool_calls.size()) {
        return;
    }
    const auto & c = s->previous.tool_calls[i];
    *out = { c.name.c_str(), c.arguments.c_str(), c.id.c_str() };
}

// --------------------------------------------------------------------------------------------------------
// Media

extern "C" ngamia_status ngamia_media_tokenize(mtmd_context * projector, const ngamia_media_part * parts, size_t n_parts,
                                              mtmd_input_chunks * out) {
    if (projector == nullptr || out == nullptr || (n_parts > 0 && parts == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < n_parts; i++) {
        if ((parts[i].text == nullptr) == (parts[i].media == nullptr) || (parts[i].text == nullptr && parts[i].len > 0)) {
            return NGAMIA_E_INVALID_ARGUMENT;
        }
    }
    try {
        std::vector<mtmd_input_text> texts(n_parts);
        std::vector<mtmd_input_part> in(n_parts);
        std::vector<const mtmd_input_part *> ptrs(n_parts);
        for (size_t i = 0; i < n_parts; i++) {
            if (parts[i].text != nullptr) {
                texts[i] = { parts[i].text, parts[i].len, false, parts[i].controls };
                in[i]    = { &texts[i], nullptr };
            } else {
                in[i] = { nullptr, parts[i].media };
            }
            ptrs[i] = &in[i];
        }
        const int32_t rc = mtmd_tokenize_from_parts(projector, out, ptrs.data(), n_parts, false);
        return rc == 0 ? NGAMIA_OK : rc == 1 ? NGAMIA_E_INVALID_INPUT : NGAMIA_E_FAILED;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

// One lock per projector, held from the encode through the copy of its rows.
static std::mutex                                                          g_projector_locks_mutex;
static std::unordered_map<const mtmd_context *, std::unique_ptr<std::mutex>> g_projector_locks;

static std::mutex & projector_lock(const mtmd_context * projector) {
    std::lock_guard<std::mutex> guard(g_projector_locks_mutex);
    auto & lock = g_projector_locks[projector];
    if (!lock) {
        lock = std::make_unique<std::mutex>();
    }
    return *lock;
}

extern "C" void ngamia_media_projector_free(mtmd_context * projector) {
    if (projector == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(g_projector_locks_mutex);
        g_projector_locks.erase(projector);
    }
    mtmd_free(projector);
}

extern "C" ngamia_status ngamia_media_encode(mtmd_context * projector, const mtmd_input_chunk * chunk, int32_t n_embd,
                                            float * out, size_t cap) {
    if (projector == nullptr || chunk == nullptr || out == nullptr || n_embd <= 0 ||
        mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        const size_t need = mtmd_input_chunk_get_n_tokens(chunk) * (size_t) n_embd;
        if (cap < need) {
            return NGAMIA_E_INVALID_ARGUMENT;
        }
        std::lock_guard<std::mutex> encoding(projector_lock(projector));
        if (mtmd_encode_chunk(projector, chunk) != 0) {
            return NGAMIA_E_FAILED;
        }
        const float * embd = mtmd_get_output_embd(projector);
        if (embd == nullptr) {
            return NGAMIA_E_FAILED;
        }
        std::memcpy(out, embd, need * sizeof(float));
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_media_identify(mtmd_bitmap * bitmap) {
    if (bitmap == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        const auto content = hash_sha256(mtmd_bitmap_get_data(bitmap), mtmd_bitmap_get_n_bytes(bitmap));
        std::vector<uint8_t> head;
        head.push_back(mtmd_bitmap_is_audio(bitmap) ? 'a' : 'i');
        for (const uint32_t v : { mtmd_bitmap_get_nx(bitmap), mtmd_bitmap_get_ny(bitmap) }) {
            for (int k = 0; k < 4; ++k) {
                head.push_back((uint8_t) (v >> (8 * k)));
            }
        }
        head.insert(head.end(), content.begin(), content.end());
        mtmd_bitmap_set_id(bitmap, hash_sha256_hex(head.data(), head.size()).c_str());
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" int32_t ngamia_media_positions(mtmd_context * projector, const mtmd_input_chunk * chunk, llama_pos pos0, int32_t per_row,
                                         llama_pos * out, size_t cap) {
    if (projector == nullptr || chunk == nullptr || out == nullptr || (per_row != 1 && per_row != 4)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        const auto type = mtmd_input_chunk_get_type(chunk);
        const size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT || cap < rows * (size_t) per_row) {
            return NGAMIA_E_INVALID_ARGUMENT;
        }
        const bool mrope = mtmd_decode_use_mrope(projector);
        if (mrope != (per_row == 4)) {
            return NGAMIA_E_INVALID_ARGUMENT;
        }
        // as mtmd's own helper lays them (mtmd-helper.cpp, mtmd_helper_decode_image_chunk): sections t, y, x, z
        for (size_t i = 0; i < rows; ++i) {
            llama_pos * p = out + i * (size_t) per_row;
            if (!mrope) {
                p[0] = pos0 + (llama_pos) i;
            } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                const mtmd_decoder_pos d = mtmd_image_tokens_get_decoder_pos(mtmd_input_chunk_get_tokens_image(chunk), pos0, i);
                p[0] = (llama_pos) d.t;
                p[1] = (llama_pos) d.y;
                p[2] = (llama_pos) d.x;
                p[3] = (llama_pos) d.z;
            } else {
                p[0] = p[1] = p[2] = p[3] = pos0 + (llama_pos) i;
            }
        }
        return (int32_t) rows;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

// --------------------------------------------------------------------------------------------------------
// Speculative decoding

struct ngamia_speculative {
    common_params_speculative params;
    common_speculative * spec;
    std::vector<llama_tokens> prompts;
    // A draft context's memory is the caller's to keep beside the target's, as llama-server keeps it
    // (tools/server/server-context.cpp: trimmed after each draft, cleared for a new prompt, cut and copied with the
    // target's). Which kind of memory it is decides what else follows:
    //  - plain: a standalone draft model, fed the target's tokens here; `in_step` means its memory is a prefix of the
    //    target's (past which it may hold a draft), so it reads only what it lacks;
    //  - shared: an MTP assistant over the target's own KV cache (llama_get_ctx_other); nothing to keep;
    //  - fed: the target's MTP heads, EAGLE-3, the DFlash family, built from the target's batches through
    //    common_speculative_process alone, which takes every sequence of a batch at once; a memory short of the
    //    target's is emptied (settle), and llama takes the next batch into it at any position.
    bool plain = false;
    bool shared = false;
    // a plain draft over a recurrent or hybrid model: it cannot take a draft back (its drafts are decoded a token per
    // call, and a recurrent memory rolls back within one call's ubatch at most), so each sequence keeps a checkpoint
    // of its partial state at the end of the history it holds before each draft, as llama-server keeps its draft's
    // (tools/server/server-context.cpp:3885-3886, :3926-3935); `ckpt_end` is that end, -1 where none is kept
    bool rs = false;
    std::vector<std::vector<uint8_t>> ckpt;
    std::vector<llama_pos> ckpt_end;
    std::vector<char> in_step;
    std::unique_ptr<common_batch> mirror;
    std::vector<llama_pos> first; // per sequence, where the batch being copied begins it; -1 where it holds none
};

namespace {

llama_memory_t draft_memory(const ngamia_speculative * s) {
    return s->params.draft.ctx_dft == nullptr || s->shared ? nullptr : llama_get_memory(s->params.draft.ctx_dft);
}

// A plain draft over a recurrent or hybrid model keeps its partial state (the recurrent half) at the end of the history
// it holds, unless that end is the one kept already.
void keep(ngamia_speculative * s, llama_seq_id seq) {
    llama_context * dft = s->params.draft.ctx_dft;
    const llama_pos end = llama_memory_seq_pos_max(llama_get_memory(dft), seq) + 1;
    if (!s->rs || end <= 0 || end == s->ckpt_end[seq]) {
        return;
    }
    const size_t size = llama_state_seq_get_size_ext(dft, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    auto & bytes = s->ckpt[seq];
    bytes.resize(size);
    const bool kept = size > 0 &&
        llama_state_seq_get_data_ext(dft, bytes.data(), size, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == size;
    s->ckpt_end[seq] = kept ? end : -1;
}

// Removes `seq`'s draft memory from `p0` on. A memory that cannot take a suffix back (recurrent or hybrid) refuses
// (llama_memory_seq_rm returns false). A plain draft over such a model then goes back to its checkpoint where that lies
// at or before `p0`: the prefix of the history it held, from which it reads only what it lacks. Otherwise the memory is
// emptied, which a plain draft holds as an empty prefix and a fed drafter fills again from the target's next batch, at
// any position (src/llama-batch.cpp:489-505). A removal below the checkpoint's end ends the checkpoint.
void trim(ngamia_speculative * s, llama_memory_t mem, llama_seq_id seq, llama_pos p0) {
    if (s->rs && p0 < s->ckpt_end[seq]) {
        s->ckpt_end[seq] = -1;
    }
    if (llama_memory_seq_rm(mem, seq, p0, -1)) {
        return;
    }
    if (s->rs) {
        const llama_pos at = s->ckpt_end[seq];
        const std::vector<uint8_t> & bytes = s->ckpt[seq];
        if (at >= 0 && at <= p0 &&
            llama_state_seq_set_data_ext(s->params.draft.ctx_dft, bytes.data(), bytes.size(), seq,
                                         LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == bytes.size() &&
            llama_memory_seq_rm(mem, seq, at, -1)) {
            return;
        }
    }
    llama_memory_seq_rm(mem, seq, -1, -1);
    if (s->rs) {
        s->ckpt_end[seq] = -1;
    }
}

// Empties `seq`'s draft memory, and with it any checkpoint.
void empty(ngamia_speculative * s, llama_memory_t mem, llama_seq_id seq) {
    llama_memory_seq_rm(mem, seq, -1, -1);
    if (s->rs) {
        s->ckpt_end[seq] = -1;
    }
}

// The plain draft reads `tokens[from, upto)` of `seq` at their positions, in batches of its size. On an abort (the
// target's stop flag) or a failure, what it read before the failed batch stays: its memory is still a prefix.
bool catch_up(ngamia_speculative * s, llama_seq_id seq, const llama_token * tokens, int32_t from, int32_t upto) {
    llama_context * dft = s->params.draft.ctx_dft;
    const int32_t step = std::max<int32_t>(1, (int32_t) llama_n_batch(dft));
    for (int32_t i = from; i < upto; i += step) {
        const int32_t end = std::min(upto, i + step);
        s->mirror->clear();
        for (int32_t j = i; j < end; ++j) {
            s->mirror->add(tokens[j], j, seq, j == upto - 1);
        }
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, s->mirror->get()) != 0) {
            trim(s, llama_get_memory(dft), seq, i);
            return false;
        }
    }
    return true;
}

} // namespace

// Every kind common/ drafts with, each named here: a release that adds one fails this build until it is mapped.
static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13, "common/ has a speculative kind ngamia does not name");

static common_speculative_type to_common(enum ngamia_draft_kind k) {
    switch (k) {
        case NGAMIA_DRAFT_SIMPLE:          return COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
        case NGAMIA_DRAFT_EAGLE3:          return COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
        case NGAMIA_DRAFT_MTP:             return COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
        case NGAMIA_DRAFT_DFLASH:          return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
        case NGAMIA_DRAFT_DSPARK:          return COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        case NGAMIA_DRAFT_DFLASH2:         return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        case NGAMIA_DRAFT_LILICORR:        return COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        case NGAMIA_DRAFT_NGRAM:           return COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        case NGAMIA_DRAFT_NGRAM_MAP_K:     return COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
        case NGAMIA_DRAFT_NGRAM_MAP_K4V:   return COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V;
        case NGAMIA_DRAFT_NGRAM_MOD:       return COMMON_SPECULATIVE_TYPE_NGRAM_MOD;
        case NGAMIA_DRAFT_NGRAM_CACHE:     return COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
    }
    return COMMON_SPECULATIVE_TYPE_NONE;
}

namespace {

constexpr uint32_t model_kinds = (1u << NGAMIA_DRAFT_SIMPLE) | (1u << NGAMIA_DRAFT_EAGLE3) | (1u << NGAMIA_DRAFT_MTP) |
                                 (1u << NGAMIA_DRAFT_DFLASH) | (1u << NGAMIA_DRAFT_DSPARK) | (1u << NGAMIA_DRAFT_DFLASH2) |
                                 (1u << NGAMIA_DRAFT_LILICORR);
constexpr uint32_t ngram_kinds = (1u << NGAMIA_DRAFT_NGRAM) | (1u << NGAMIA_DRAFT_NGRAM_MAP_K) |
                                 (1u << NGAMIA_DRAFT_NGRAM_MAP_K4V) | (1u << NGAMIA_DRAFT_NGRAM_MOD) |
                                 (1u << NGAMIA_DRAFT_NGRAM_CACHE);

} // namespace

extern "C" void ngamia_speculative_default_params(struct ngamia_speculative_params * out) {
    if (out == nullptr) {
        return;
    }
    *out = { 0u, 16, 0, 0.0f, false };
    try {
        common_params_speculative_draft d;
        *out = { 0u, d.n_max, d.n_min, d.p_min, d.probabilistic };
    } catch (...) {
    }
}

extern "C" bool ngamia_speculative_compatible(const struct llama_model * target, const struct llama_model * draft) {
    try {
        return target != nullptr && draft != nullptr && common_speculative_are_compatible(target, draft);
    } catch (...) {
        return false;
    }
}

extern "C" void ngamia_speculative_output_limits(int32_t n_batch, int32_t n_seq, int32_t n_max, int32_t * total, int32_t * per_seq) {
    try {
        const auto l = common_speculative_get_output_limits(n_batch, n_seq, n_max);
        if (total != nullptr) {
            *total = l.total;
        }
        if (per_seq != nullptr) {
            *per_seq = l.per_seq;
        }
    } catch (...) {
        if (total != nullptr) {
            *total = 0;
        }
        if (per_seq != nullptr) {
            *per_seq = 0;
        }
    }
}

extern "C" ngamia_speculative * ngamia_speculative_init(struct llama_context * target, struct llama_context * draft,
                                                        const struct ngamia_speculative_params * p, uint32_t n_seq, char ** message) {
    quiet(message);
    if (target == nullptr || p == nullptr || n_seq == 0) {
        say(message, "target, params and a sequence count are required");
        return nullptr;
    }
    const uint32_t models = p->kinds & model_kinds;
    if (p->kinds == 0 || (p->kinds & ~(model_kinds | ngram_kinds)) != 0) {
        say(message, "kinds names no drafter, or a bit that is no ngamia_draft_kind");
        return nullptr;
    }
    if ((models & (models - 1)) != 0) {
        say(message, "at most one model kind: model kinds draft from the one draft context");
        return nullptr;
    }
    if ((models != 0) != (draft != nullptr)) {
        say(message, models != 0 ? "a model kind needs a draft context" : "a draft context needs a model kind");
        return nullptr;
    }
    try {
        auto * r = new ngamia_speculative{};
        r->params.types.clear();
        for (int k = NGAMIA_DRAFT_SIMPLE; k <= NGAMIA_DRAFT_NGRAM_CACHE; ++k) {
            if ((p->kinds & (1u << k)) != 0) {
                r->params.types.push_back(to_common(static_cast<enum ngamia_draft_kind>(k)));
            }
        }
        r->params.draft.n_max     = p->n_max;
        r->params.draft.n_min     = p->n_min;
        r->params.draft.p_min     = p->p_min;
        r->params.draft.probabilistic = p->probabilistic;
        r->params.draft.ctx_tgt   = target;
        r->params.draft.ctx_dft   = draft;
        r->spec = common_speculative_init(r->params, n_seq);
        if (r->spec == nullptr) {
            delete r;
            say(message, "the speculative drivers could not be initialised");
            return nullptr;
        }
        r->prompts.resize(n_seq);
        r->in_step.assign(n_seq, 0);
        r->plain = (p->kinds & (1u << NGAMIA_DRAFT_SIMPLE)) != 0;
        if (r->plain) {
            const llama_model * dm = llama_get_model(draft);
            r->rs = llama_model_is_recurrent(dm) || llama_model_is_hybrid(dm);
        }
        r->ckpt.resize(r->rs ? n_seq : 0);
        r->ckpt_end.assign(r->rs ? n_seq : 0, -1);
        // an MTP drafter llama paired with the target's own memory (common/speculative.cpp: is_mem_shared)
        r->shared = (p->kinds & (1u << NGAMIA_DRAFT_MTP)) != 0 && draft != nullptr && llama_get_ctx_other(draft) == target;
        if (r->plain) {
            r->mirror = std::make_unique<common_batch>(draft);
        }
        return r;
    } catch (const std::exception & e) {
        say(message, e.what());
        return nullptr;
    }
}

extern "C" void ngamia_speculative_free(ngamia_speculative * s) {
    if (s != nullptr) {
        try {
            common_speculative_free(s->spec);
        } catch (...) {
        }
        delete s;
    }
}

extern "C" ngamia_status ngamia_speculative_begin(ngamia_speculative * s, llama_seq_id seq, const llama_token * prompt, int32_t n,
                                                 llama_pos end) {
    if (s == nullptr || seq < 0 || (size_t) seq >= s->prompts.size() || n < 0 || (n > 0 && prompt == nullptr) || end < n) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        s->prompts[seq].assign(prompt, prompt + n);
        if (s->plain) {
            llama_memory_t mem = llama_get_memory(s->params.draft.ctx_dft);
            if (end != n) {
                // media among the text: a plain draft model reads none of its rows, so it drafts for no such sequence
                empty(s, mem, seq);
                s->in_step[seq] = 0;
            } else {
                if (s->in_step[seq]) {
                    trim(s, mem, seq, n); // a draft past the history goes
                } else {
                    empty(s, mem, seq);
                    s->in_step[seq] = 1; // empty: a prefix of anything
                }
                const int32_t held = (int32_t) llama_memory_seq_pos_max(mem, seq) + 1;
                if (!catch_up(s, seq, prompt, held, n)) {
                    return NGAMIA_E_FAILED; // aborted or failed; still a prefix, read on at the next draft
                }
            }
        }
        common_speculative_begin(s->spec, seq, s->prompts[seq]);
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_speculative_process(ngamia_speculative * s, const ngamia_batch * b) {
    if (s == nullptr || b == nullptr) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        if (!s->plain) {
            return common_speculative_process(s->spec, b->batch) ? NGAMIA_OK : NGAMIA_E_FAILED;
        }
        // the plain draft takes the token entries of the sequences in step, its memory trimmed to where each one's
        // run begins (a draft past the target's memory, or what a cut took); a sequence reading media leaves step,
        // its draft memory emptied, since the draft model reads no rows; the n-gram drivers beside it read no batch
        const auto n_seq = (llama_seq_id) s->in_step.size();
        llama_memory_t mem = llama_get_memory(s->params.draft.ctx_dft);
        std::vector<llama_pos> & first = s->first;
        first.assign(s->in_step.size(), -1);
        for (const auto & t : b->batch.tokens) {
            if (t.seq_id >= 0 && t.seq_id < n_seq && s->in_step[t.seq_id] && t.id == LLAMA_TOKEN_NULL) {
                s->in_step[t.seq_id] = 0;
                empty(s, mem, t.seq_id);
            }
        }
        s->mirror->clear();
        for (const auto & t : b->batch.tokens) {
            if (t.seq_id < 0 || t.seq_id >= n_seq || !s->in_step[t.seq_id]) {
                continue;
            }
            if (first[t.seq_id] < 0 || t.pos[0] < first[t.seq_id]) {
                first[t.seq_id] = t.pos[0];
            }
            const int32_t idx = s->mirror->add(t.id, t.pos[0], t.seq_id, t.output);
            if (t.embd.data) {
                s->mirror->set_embd(idx, t.embd);
            }
        }
        for (llama_seq_id q = 0; q < n_seq; ++q) {
            if (first[q] >= 0) {
                trim(s, mem, q, first[q]);
            }
        }
        if (s->mirror->size() == 0 || common_speculative_process(s->spec, *s->mirror)) {
            return NGAMIA_OK;
        }
        // aborted by the target's stop flag, or failed: each copied run leaves, and its sequence's draft memory is
        // the prefix before it, read on at its next draft
        for (llama_seq_id q = 0; q < n_seq; ++q) {
            if (first[q] >= 0) {
                trim(s, mem, q, first[q]);
            }
        }
        return NGAMIA_E_FAILED;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" int32_t ngamia_speculative_draft(ngamia_speculative * s, llama_seq_id seq, llama_pos pos0, llama_token last,
                                            const llama_token * tail, int32_t n_tail, int32_t n_prompt, int32_t n_max,
                                            llama_token * out, int32_t cap) {
    if (s == nullptr || seq < 0 || (size_t) seq >= s->prompts.size() || out == nullptr || cap < 0 || n_tail < 0 ||
        n_max < 0 || (n_tail > 0 && tail == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    if ((int64_t) s->prompts[seq].size() + n_tail != (int64_t) n_prompt) {
        return NGAMIA_E_NOT_HELD; // a history the drivers do not hold the head of: the caller begins it again
    }
    try {
        s->prompts[seq].insert(s->prompts[seq].end(), tail, tail + n_tail);
        if (s->plain) {
            if (!s->in_step[seq]) {
                return NGAMIA_E_NOT_HELD;
            }
            // what it holds at and past the target's end (a rejected draft) leaves; what it lacks of the history (a
            // copy an abort cut short) it reads first
            llama_memory_t mem = llama_get_memory(s->params.draft.ctx_dft);
            trim(s, mem, seq, pos0);
            const int32_t held = (int32_t) llama_memory_seq_pos_max(mem, seq) + 1;
            if (held < pos0 && (pos0 > (llama_pos) s->prompts[seq].size() ||
                                !catch_up(s, seq, s->prompts[seq].data(), held, pos0))) {
                return 0;
            }
            keep(s, seq); // the prefix it holds, before the draft writes past it
        }
        llama_tokens result;
        auto & dp    = common_speculative_get_draft_params(s->spec, seq);
        dp.drafting  = true;
        dp.n_max     = n_max;
        dp.pos0      = pos0;
        dp.id_last   = last;
        dp.prompt    = &s->prompts[seq];
        dp.result    = &result;
        common_speculative_draft(s->spec);
        dp.drafting  = false;
        // what a drafter wrote into its own memory past the target's end leaves, as llama-server trims it after every
        // draft whatever the kind (tools/server/server-context.cpp:3928-3935): the target's batch is copied there next
        if (llama_memory_t mem = draft_memory(s); mem != nullptr) {
            trim(s, mem, seq, pos0);
        }
        dp.prompt    = nullptr;
        dp.result    = nullptr;
        const int32_t n = (int32_t) std::min<size_t>(result.size(), (size_t) cap);
        for (int32_t i = 0; i < n; ++i) {
            out[i] = result[i];
        }
        return n;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_speculative_follow(ngamia_speculative * s, llama_seq_id seq, bool drafts) {
    if (s == nullptr || seq < 0 || (size_t) seq >= s->prompts.size()) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        // emptied for every kind that keeps a memory of its own, as llama-server clears it for a new prompt
        if (llama_memory_t mem = draft_memory(s); mem != nullptr) {
            empty(s, mem, seq);
        }
        if (s->plain) {
            s->in_step[seq] = drafts && llama_memory_seq_pos_max(llama_get_memory(s->params.draft.ctx_tgt), seq) < 0;
        }
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_speculative_cut(ngamia_speculative * s, llama_seq_id seq, llama_pos at) {
    if (s == nullptr || seq < 0 || (size_t) seq >= s->prompts.size() || at < 0) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        if (llama_memory_t mem = draft_memory(s); mem != nullptr && (!s->plain || s->in_step[seq])) {
            trim(s, mem, seq, at);
        }
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_speculative_settle(ngamia_speculative * s, llama_seq_id seq) {
    if (s == nullptr || seq < 0 || (size_t) seq >= s->prompts.size()) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        if (llama_memory_t mem = draft_memory(s); mem != nullptr) {
            const llama_pos end  = llama_memory_seq_pos_max(llama_get_memory(s->params.draft.ctx_tgt), seq) + 1;
            const llama_pos held = llama_memory_seq_pos_max(mem, seq) + 1;
            if (held > end) {
                trim(s, mem, seq, end); // what it holds past the target's leaves
            } else if (held < end && !s->plain) {
                // a drafter fed by the target's batches cannot learn what the target kept without it: it starts again
                // from the target's next batch, into an empty memory
                empty(s, mem, seq);
            }
            // a plain draft short of the target holds a prefix: it reads what it lacks at its next draft
        }
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" ngamia_status ngamia_speculative_copy(ngamia_speculative * s, llama_seq_id from, llama_seq_id to) {
    if (s == nullptr || from < 0 || to < 0 || (size_t) from >= s->prompts.size() || (size_t) to >= s->prompts.size()) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        if (llama_memory_t mem = draft_memory(s); mem != nullptr) {
            empty(s, mem, to);
            if (!s->plain || s->in_step[from]) {
                llama_memory_seq_cp(mem, from, to, -1, -1); // what it holds past the target's leaves at its next draft
                if (s->rs) {
                    s->ckpt[to] = s->ckpt[from];
                    s->ckpt_end[to] = s->ckpt_end[from];
                }
            }
        }
        if (s->plain) {
            s->in_step[to] = s->in_step[from];
        }
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

extern "C" size_t ngamia_speculative_kept(const ngamia_speculative * s) {
    size_t n = 0;
    if (s != nullptr && s->rs) {
        for (const auto & bytes : s->ckpt) {
            n += bytes.capacity();
        }
    }
    return n;
}

extern "C" ngamia_status ngamia_speculative_accept(ngamia_speculative * s, llama_seq_id seq, int32_t n_accepted) {
    if (s == nullptr || seq < 0 || (size_t) seq >= s->prompts.size() || n_accepted < 0 || n_accepted > 0xFFFF) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        common_speculative_accept(s->spec, seq, (uint16_t) n_accepted);
        return NGAMIA_OK;
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}

// --------------------------------------------------------------------------------------------------------
// Memory breakdown

extern "C" int32_t ngamia_memory_breakdown(const struct llama_context * ctx, struct ngamia_memory_row * out, int32_t cap) {
    if (ctx == nullptr || cap < 0 || (cap > 0 && out == nullptr)) {
        return NGAMIA_E_INVALID_ARGUMENT;
    }
    try {
        const auto rows = common_memory_breakdown_rows(ctx);
        for (int32_t i = 0; i < cap && i < (int32_t) rows.size(); ++i) {
            const auto & r = rows[i];
            ngamia_memory_row & o = out[i];
            o = {};
            switch (r.kind) {
                case common_memory_breakdown_row::DEVICE:      o.kind = NGAMIA_MEMORY_DEVICE; break;
                case common_memory_breakdown_row::HOST:        o.kind = NGAMIA_MEMORY_HOST; break;
                case common_memory_breakdown_row::BUFFER_TYPE: o.kind = NGAMIA_MEMORY_BUFFER_TYPE; break;
            }
            std::strncpy(o.name, r.name.c_str(), sizeof(o.name) - 1);
            std::strncpy(o.description, r.description.c_str(), sizeof(o.description) - 1);
            o.total   = r.total;
            o.free    = r.free;
            o.model   = r.model;
            o.context = r.context;
            o.compute = r.compute;
        }
        return (int32_t) rows.size();
    } catch (...) {
        return NGAMIA_E_FAILED;
    }
}
