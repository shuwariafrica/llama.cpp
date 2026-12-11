// ngamia's C layer over llama.cpp: the parts of common/ a program needs that upstream keeps in C++, the
// backend loading a program names, and (in ngamia-forward.h, generated) a pointer form of every function
// that passes a struct by value. Additive to llama.cpp's tree; offered upstream as separate pull requests.
#pragma once

#include "llama.h"
#include "ngamia-forward.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef NGAMIA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef NGAMIA_BUILD
#            define NGAMIA_API __declspec(dllexport)
#        else
#            define NGAMIA_API __declspec(dllimport)
#        endif
#    else
#        define NGAMIA_API __attribute__((visibility("default")))
#    endif
#else
#    define NGAMIA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------------------------------------
// Status. Every fallible call returns one; a call that can say why also takes `char ** message`, which,
// when not NULL, receives a NUL-terminated text the caller releases with ngamia_free (NULL on success).

typedef int32_t ngamia_status;

#define NGAMIA_OK                     0
#define NGAMIA_E_INVALID_ARGUMENT    -1 // a NULL, a size out of range, an index past the end
#define NGAMIA_E_INVALID_INPUT       -2 // a schema, grammar, template or message the call refused; message says why
#define NGAMIA_E_NO_BACKEND          -3 // no backend is registered, so nothing was initialised
#define NGAMIA_E_AMBIENT_BACKEND     -4 // GGML_BACKEND_PATH is set: loading would also load the library it names
#define NGAMIA_E_ALLOCATION          -5
#define NGAMIA_E_UNSUPPORTED         -6 // the model, context or build cannot do what was asked
#define NGAMIA_E_FAILED              -7 // llama.cpp reported a hard error; message says what
#define NGAMIA_E_NOT_HELD            -8 // the speculative drivers do not hold the sequence's history: begin it again

// Releases what the C layer allocated for the caller: messages, rendered texts, arrays.
NGAMIA_API void ngamia_free(void * p);

// ---------------------------------------------------------------------------------------------------------
// The build's CPU level. Each build is compiled, every source of it, for one OS, architecture and instruction-set level,
// as sbt-snx names it. A CPU below the level is refused by the program's start-up guard, which sbt-snx links into a
// program and runs before any initializer of this build; a host that loads the build itself checks the CPU first.

// The level the build was compiled for: "v3", "v4+avx512_bf16+avx512_vbmi+avx512_vnni", "v8.2+dotprod+fp16"; empty
// for ggml's own defaults.
NGAMIA_API const char * ngamia_cpu_level(void);

// ---------------------------------------------------------------------------------------------------------
// Backends, loaded only from what the program names. ggml's own default search loads every file named like a
// backend from the executable's directory and the working directory, and whatever GGML_BACKEND_PATH names
// (ggml-backend-reg.cpp: ggml_backend_load_best, ggml_backend_load_all_from_path).

// Loads, from `dir` only, each backend library present there (`libggml-<name>[-<variant>].so`, as ggml names
// them) whose backend the build does not already carry, and never a CPU one: the CPU level is the build's, fixed at
// compile time, and ggml's run-time choice of a CPU variant does not check what the OS enables
// (cpu-feats.cpp, "FIXME: this does not check for OS support"). Refuses with NGAMIA_E_AMBIENT_BACKEND while
// GGML_BACKEND_PATH is set. `n_loaded` receives the libraries loaded.
NGAMIA_API ngamia_status ngamia_backends_load_dir(const char * dir, size_t * n_loaded);

// Loads one backend library the program names into `out`. NGAMIA_E_UNSUPPORTED for a CPU backend library (refused
// by its file name before it is opened, and by its registry name after, when it is unloaded again);
// NGAMIA_E_FAILED when it cannot be loaded or reports itself unsupported here.
NGAMIA_API ngamia_status ngamia_backend_load_file(const char * path, ggml_backend_reg_t * out);

// The backend's feature list (for the CPU backend, the instruction-set features its running variant was built
// for), terminated by an entry whose name is NULL; NULL when the backend exports none. Owned by the backend.
NGAMIA_API const struct ggml_backend_feature * ngamia_backend_features(ggml_backend_reg_t reg);

// Initialises llama once at least one backend is registered; NGAMIA_E_NO_BACKEND otherwise, and then nothing
// is searched (llama_backend_init would run ggml's default search with none registered, src/llama.cpp:131).
NGAMIA_API ngamia_status ngamia_init(void);

// ---------------------------------------------------------------------------------------------------------
// Logs. llama's, ggml's and mtmd's lines go to one process-wide route (llama_log_set, mtmd_log_set), filtered in C
// so a line below the minimum never leaves it.

NGAMIA_API void ngamia_log_discard(void);
// Lines at `minimum` (a ggml_log_level: 1 debug .. 4 error) or above, to standard error.
NGAMIA_API void ngamia_log_stderr(int32_t minimum);
// Lines at `minimum` or above, kept in a ring of `capacity` lines the program drains with ngamia_log_take; when the
// ring is full the oldest line goes and the drop is counted. No callback enters the program.
NGAMIA_API void ngamia_log_collect(int32_t minimum, size_t capacity);
// Waits up to `timeout_ms` for a collected line: 1 and the line (`*text`, released with ngamia_free; `*level` its
// ggml_log_level) when one is there, 0 on timeout. `*dropped` (may be NULL) receives the lines dropped since the
// last take.
NGAMIA_API int32_t ngamia_log_take(int32_t timeout_ms, int32_t * level, char ** text, uint64_t * dropped);
// Every error line llama, ggml or mtmd logged on the calling thread since the last call, whatever the route, in the
// order logged and joined by newlines, so a failure's cause comes before its generic wrappers: at most the first 16,
// then, where more were logged, a line "<n> more error lines dropped". The call clears them. NULL when none was logged.
// Released with ngamia_free. Called before a call that returns only NULL or a code, and again after it fails, it gives
// that call's error lines.
NGAMIA_API char * ngamia_last_error(void);

// ---------------------------------------------------------------------------------------------------------
// The machine: threads for the math, the physical performance cores (common_cpu_get_num_math).

NGAMIA_API int32_t ngamia_cpu_math_threads(void);

// `n` bytes from the platform's random source (std::random_device: getrandom on Linux): the nonces ngamia draws (a
// path load's process identity, a render's media marker), unique, not secret.
NGAMIA_API ngamia_status ngamia_random_bytes(uint8_t * out, size_t n); // NGAMIA_E_FAILED: no random source

// The ggml type a name denotes, as ggml names its types ("f16", "q8_0", "iq4_nl", ...), or -1: what a KV cache's
// element type is given as (llama_context_params.type_k, type_v).
NGAMIA_API int32_t ngamia_ggml_type(const char * name);

// ---------------------------------------------------------------------------------------------------------
// Memory kind of a context: how far back a sequence may be cut (common_context_can_seq_rm's answer, derived
// from the model and the context without running a decode).

enum ngamia_truncation {
    NGAMIA_TRUNCATION_NONE      = 0, // the context has no memory
    NGAMIA_TRUNCATION_ANYWHERE  = 1, // every position is kept (attention, or a sliding window kept whole): any suffix
    NGAMIA_TRUNCATION_WINDOW    = 2, // a sliding window kept to the window: a cut must leave the next token's window,
                                     // decided against llama_memory_seq_pos_min
    NGAMIA_TRUNCATION_ROLLBACK  = 3, // recurrent or hybrid with n_rs_seq snapshots: within its last ubatch, up to that many
    NGAMIA_TRUNCATION_WHOLE     = 4, // recurrent or hybrid: only a whole sequence can be removed
};

struct ngamia_memory_kind {
    enum ngamia_truncation truncation;
    int32_t window;   // n_swa for NGAMIA_TRUNCATION_WINDOW, else 0
    int32_t rollback; // n_rs_seq for NGAMIA_TRUNCATION_ROLLBACK, else 0
};

// `swa_full` is the context's llama_context_params.swa_full, which llama does not report back.
NGAMIA_API void ngamia_context_memory_kind(const struct llama_context * ctx, bool swa_full, struct ngamia_memory_kind * out);

// ---------------------------------------------------------------------------------------------------------
// Batch: llama_batch_ext with the per-entry record the speculative drivers read (common_batch). Every entry is
// checked as it is added, so processing never meets an entry llama refuses (common_batch's renderer aborts on one,
// common/common.cpp: common_batch::get_sub_batch).

typedef struct ngamia_batch ngamia_batch;

#define NGAMIA_BATCH_FULL       -1 // the batch holds llama_n_batch entries
#define NGAMIA_BATCH_BAD_TOKEN  -2 // the token is outside the model's vocabulary
#define NGAMIA_BATCH_BAD_SEQ    -3 // the sequence id is outside the context's
#define NGAMIA_BATCH_MIXED      -4 // a token entry in a batch of embedding rows, or the reverse
#define NGAMIA_BATCH_BAD_WIDTH  -5 // a row whose width is not the model's input width (llama_model_n_embd_inp)

NGAMIA_API ngamia_batch * ngamia_batch_init (struct llama_context * ctx);
NGAMIA_API void           ngamia_batch_free (ngamia_batch * batch);
NGAMIA_API void           ngamia_batch_clear(ngamia_batch * batch);
NGAMIA_API int32_t        ngamia_batch_size (const ngamia_batch * batch);
// Entries the batch can still take.
NGAMIA_API int32_t        ngamia_batch_room (const ngamia_batch * batch);
// Returns the entry's batch index, or one of the NGAMIA_BATCH_ codes.
NGAMIA_API int32_t        ngamia_batch_add  (ngamia_batch * batch, llama_token token, llama_pos pos, llama_seq_id seq, bool output);
// Adds `n` tokens of one sequence at positions pos0.. ; only the last may output. Returns the count added, which
// stops short at the first entry refused, or that entry's NGAMIA_BATCH_ code when none was added.
NGAMIA_API int32_t        ngamia_batch_add_run(ngamia_batch * batch, const llama_token * tokens, int32_t n, llama_pos pos0,
                                               llama_seq_id seq, bool output_last);
// Positions each embedding row takes: 1, or GGML_MROPE_SECTIONS for a model whose rows carry [t, y, x, z].
NGAMIA_API int32_t        ngamia_batch_positions_per_row(const ngamia_batch * batch);
// Adds `n_rows` embedding rows of one sequence, each `n_embd` floats (an image's or audio's encoded input). `pos`
// holds positions_per_row values per row ([t, y, x, z] for M-RoPE). The rows are copied when the batch is processed
// and must stay valid until then. Only the last row may output. Returns the rows added, as ngamia_batch_add_run does.
NGAMIA_API int32_t        ngamia_batch_add_rows(ngamia_batch * batch, const float * rows, int32_t n_rows, int32_t n_embd,
                                                const llama_pos * pos, llama_seq_id seq, bool output_last);
// Processes the batch on its context (llama_process, decode), with causal attention off when `non_causal` (an
// image chunk whose projector asks for it, mtmd_decode_use_non_causal), and records which entries output, so a
// sampler reads only an output of the last process call. Returns llama_process's code.
NGAMIA_API int32_t        ngamia_batch_process(ngamia_batch * batch, bool non_causal);
// Whether entry `idx` output in the batch's last process call.
NGAMIA_API bool           ngamia_batch_is_output(const ngamia_batch * batch, int32_t idx);

// ---------------------------------------------------------------------------------------------------------
// A per-sequence sampler: common_sampler, with its grammar (plain or lazy), its reasoning budget and its
// chain. Grammar-constrained sampling checks the sampled token and resamples under the grammar only when it
// does not fit (common/sampling.cpp, common_sampler_sample).

enum ngamia_grammar_trigger_kind {
    NGAMIA_TRIGGER_WORD         = 0,
    NGAMIA_TRIGGER_PATTERN      = 1,
    NGAMIA_TRIGGER_PATTERN_FULL = 2,
    NGAMIA_TRIGGER_TOKEN        = 3,
};

struct ngamia_grammar_trigger {
    enum ngamia_grammar_trigger_kind kind;
    const char * value;  // word or pattern; ignored for a token trigger
    llama_token  token;  // for a token trigger
};

// Where a grammar came from: a template's or a schema's grammar starts with the generation prompt the template
// already put in the prompt, which the sampler advances past; the program's own grammar is not prefilled
// (common/sampling.cpp, common_sampler_init).
enum ngamia_grammar_origin {
    NGAMIA_GRAMMAR_PROGRAM  = 0,
    NGAMIA_GRAMMAR_SCHEMA   = 1,
    NGAMIA_GRAMMAR_TEMPLATE = 2,
};

// A stage of the sampler chain, in the order the program gives (common_sampler_type, mapped one to one).
enum ngamia_sampler_stage {
    NGAMIA_STAGE_PENALTIES   = 0,
    NGAMIA_STAGE_DRY         = 1,
    NGAMIA_STAGE_TOP_N_SIGMA = 2,
    NGAMIA_STAGE_TOP_K       = 3,
    NGAMIA_STAGE_TYPICAL_P   = 4,
    NGAMIA_STAGE_TOP_P       = 5,
    NGAMIA_STAGE_MIN_P       = 6,
    NGAMIA_STAGE_XTC         = 7,
    NGAMIA_STAGE_TEMPERATURE = 8,
    NGAMIA_STAGE_INFILL      = 9,
    NGAMIA_STAGE_ADAPTIVE_P  = 10,
    NGAMIA_STAGE_COUNT
};

struct ngamia_sampler_params {
    uint32_t seed;               // LLAMA_DEFAULT_SEED draws one
    int32_t  top_k;              // <= 0 disables
    float    top_p;              // 1 disables
    float    min_p;              // 0 disables
    float    typical_p;          // 1 disables
    float    temperature;        // <= 0 samples greedily
    float    repeat_penalty;     // 1 disables
    float    frequency_penalty;  // 0 disables
    float    presence_penalty;   // 0 disables
    int32_t  penalty_last_n;     // 0 disables penalties
    // the rest of common_sampler's controls (common/common.h, common_params_sampling), each off at its default
    int32_t  min_keep;           // 0: no floor on the candidates a stage keeps
    float    xtc_probability;    // 0 disables XTC
    float    xtc_threshold;      // > 0.5 disables XTC
    float    dynatemp_range;     // 0 disables dynamic temperature
    float    dynatemp_exponent;
    float    dry_multiplier;     // 0 disables DRY
    float    dry_base;
    int32_t  dry_allowed_length;
    int32_t  dry_penalty_last_n; // the window, > 0 (llama clamps a negative one to 0, which disables DRY)
    const char * const * dry_breakers; size_t n_dry_breakers; // NULL: common's breakers ("\n", ":", "\"", "*")
    float    adaptive_target;    // < 0 disables adaptive-p; set with no stages given, it ends common's order
    float    adaptive_decay;
    int32_t  mirostat;           // 0 off, 1 Mirostat, 2 Mirostat 2.0 (replaces the chain's stages)
    float    mirostat_tau;
    float    mirostat_eta;
    float    top_n_sigma;        // < 0 disables
    bool     ignore_eos;         // every end-of-generation token biased to -inf, as common_init does
    const enum ngamia_sampler_stage * stages; size_t n_stages; // NULL: common's order

    const char * grammar;        // GBNF, or NULL
    enum ngamia_grammar_origin grammar_origin;
    bool         grammar_lazy;   // apply the grammar only after a trigger
    const struct ngamia_grammar_trigger * triggers; size_t n_triggers;
    const char * const * preserved; size_t n_preserved; // texts that are single tokens and must stay whole

    const struct llama_logit_bias * logit_bias; size_t n_logit_bias;

    // Reasoning budget (common/reasoning-budget.h): tokens allowed between a start and an end tag, then the
    // forced text and end tag. budget < 0 disables.
    int32_t      reasoning_budget;
    const char * reasoning_start;   // e.g. "<think>"
    const char * reasoning_end;     // e.g. "</think>"
    const char * reasoning_message; // injected before the end tag when the budget runs out; may be NULL
    const char * generation_prompt; // the assistant prefill already in the prompt, fed to grammar and budget
};

typedef struct ngamia_sampler ngamia_sampler;

NGAMIA_API void             ngamia_sampler_default_params(struct ngamia_sampler_params * out);
// NULL when the grammar does not parse, or the parameters hold a stage, trigger kind, grammar origin or Mirostat version
// outside its set, or a NULL array with a count (common_sampler_init would abort on some); `message` says why.
NGAMIA_API ngamia_sampler * ngamia_sampler_init  (const struct llama_model * model, const struct ngamia_sampler_params * params,
                                                  char ** message);
NGAMIA_API void             ngamia_sampler_free  (ngamia_sampler * s);
NGAMIA_API ngamia_sampler * ngamia_sampler_clone (const ngamia_sampler * s);
NGAMIA_API void             ngamia_sampler_reset (ngamia_sampler * s);
// Samples from entry `idx` of `last`'s last process call and accepts the token as generated: NGAMIA_OK and the
// token in `out`; NGAMIA_E_INVALID_ARGUMENT when that entry did not output (common_sampler_sample asserts on a row
// with no logits); NGAMIA_E_FAILED when common/ threw.
NGAMIA_API ngamia_status    ngamia_sampler_sample(ngamia_sampler * s, const ngamia_batch * last, int32_t idx, llama_token * out);
// Accepts tokens the sequence read as input: the penalties see them, the grammar and the reasoning budget do not
// (as llama-server primes a sampler with its prompt, tools/server/server-context.cpp: init_sampler).
NGAMIA_API ngamia_status    ngamia_sampler_accept_input(ngamia_sampler * s, const llama_token * tokens, int32_t n);
// Accepts again, as generated, tokens this sampler's own generation produced, after a reset (a cut or a copy keeps
// them): the grammar and the budget advance as they did. NGAMIA_E_INVALID_INPUT, the sampler reset, when the
// grammar refuses one (a copy into a sequence of another constraint); a token that ends generation is refused
// before the grammar sees it.
NGAMIA_API ngamia_status    ngamia_sampler_replay(ngamia_sampler * s, const llama_token * tokens, int32_t n);
// Verifies a draft: samples at `last`'s entries idxs[0..n_draft] and accepts while the samples match the draft.
// Writes the accepted tokens (at least one, the last being the target's own) to `out` (room for n_draft + 1) and
// their count to `n_out`. NGAMIA_E_INVALID_ARGUMENT when an entry did not output.
NGAMIA_API ngamia_status    ngamia_sampler_sample_and_accept_n(ngamia_sampler * s, const ngamia_batch * last,
                                                               const int32_t * idxs, const llama_token * draft,
                                                               int32_t n_draft, llama_token * out, int32_t * n_out);
// Ends the reasoning block now: the budget sampler forces its message and end tag. False with no budget.
NGAMIA_API bool             ngamia_sampler_reasoning_end(ngamia_sampler * s);

// ---------------------------------------------------------------------------------------------------------
// JSON Schema to GBNF (common/json-schema-to-grammar.h).

NGAMIA_API ngamia_status ngamia_json_schema_to_grammar(const char * schema, size_t schema_len,
                                                       char ** grammar, size_t * grammar_len, char ** message);

// ---------------------------------------------------------------------------------------------------------
// Chat: the model's Jinja template rendered with tools and reasoning, and the reply parsed back into content,
// reasoning and tool calls as it streams (common/chat.h, common_chat_session).

typedef struct ngamia_chat_templates ngamia_chat_templates;

// The model's own template, or `override_src` when not NULL. NULL when it does not parse; `message` says why.
NGAMIA_API ngamia_chat_templates * ngamia_chat_templates_init(const struct llama_model * model, const char * override_src,
                                                              char ** message);
NGAMIA_API void                    ngamia_chat_templates_free(ngamia_chat_templates * t);

struct ngamia_chat_caps {
    bool tools;
    bool tool_calls;
    bool system_role;
    bool parallel_tool_calls;
    bool preserve_reasoning;
    bool reasoning_effort;
    bool thinking;            // the template can switch reasoning on and off
    bool string_content;
    bool typed_content;
    bool object_arguments;
    size_t n_effort_levels;
    const char * const * effort_levels; // lowest first; owned by the templates
};

NGAMIA_API void ngamia_chat_templates_caps(const ngamia_chat_templates * t, struct ngamia_chat_caps * out);

struct ngamia_chat_tool_call {
    const char * name;
    const char * arguments; // JSON text
    const char * id;
};

enum ngamia_chat_part_kind {
    NGAMIA_PART_TEXT  = 0,
    NGAMIA_PART_MEDIA = 1, // an image or audio, placed by the session's own marker (see prompt_chunks)
};

struct ngamia_chat_part {
    enum ngamia_chat_part_kind kind;
    const char * text; // for a text part
};

struct ngamia_chat_message {
    const char * role;      // "system", "user", "assistant", "tool"
    const struct ngamia_chat_part * parts; size_t n_parts;
    const char * reasoning; // may be NULL
    const struct ngamia_chat_tool_call * tool_calls; size_t n_tool_calls;
    const char * tool_name;     // for a tool result; may be NULL
    const char * tool_call_id;  // for a tool result; may be NULL
};

struct ngamia_chat_tool {
    const char * name;
    const char * description;
    const char * parameters; // JSON Schema text
};

enum ngamia_tool_choice {
    NGAMIA_TOOL_CHOICE_AUTO     = 0,
    NGAMIA_TOOL_CHOICE_REQUIRED = 1,
    NGAMIA_TOOL_CHOICE_NONE     = 2,
};

struct ngamia_chat_inputs {
    const struct ngamia_chat_message * messages; size_t n_messages;
    const struct ngamia_chat_tool *    tools;    size_t n_tools;
    enum ngamia_tool_choice tool_choice;
    const char * const * allowed_tools; size_t n_allowed_tools; // empty: every tool
    bool parallel_tool_calls;
    bool enable_thinking;
    const char * reasoning_effort;  // one of the caps' levels, or NULL
    const char * json_schema;       // constrain the reply to this schema, or NULL
    const char * grammar;           // or constrain it to this GBNF, or NULL
    bool add_generation_prompt;
    int64_t now;                    // epoch seconds the template's date functions read; never the clock (patch 0002)
    int32_t utc_offset;             // seconds east of UTC that `now` is rendered at; never the process's zone
};

typedef struct ngamia_chat_session ngamia_chat_session;

// Renders the conversation and prepares the reply's parser. NULL on a template or input error, a tool choice or part
// kind outside its set among them (never read as another choice); `message` says why.
NGAMIA_API ngamia_chat_session * ngamia_chat_session_init(const ngamia_chat_templates * t, const struct llama_vocab * vocab,
                                                          const struct ngamia_chat_inputs * inputs, char ** message);
NGAMIA_API void                  ngamia_chat_session_free(ngamia_chat_session * s);

// The rendered prompt as tokens: the template's own text tokenised with its special tokens parsed, every part
// that came from a message tokenised as plain text, so a message can never introduce a control token (with patch
// 0003, a filter's output is input wherever input reached it). Writes up to `cap` tokens; returns the count needed
// (call with cap 0 to size), or a negative status (NGAMIA_E_UNSUPPORTED when the conversation holds media, which
// needs ngamia_chat_session_prompt_chunks).
NGAMIA_API int32_t ngamia_chat_session_prompt_tokens(const ngamia_chat_session * s, const struct llama_vocab * vocab,
                                                     bool add_bos, llama_token * out, int32_t cap);
// The rendered prompt as mtmd chunks: text as prompt_tokens tokenises it, each media part the bitmap at its place,
// in order. A media part is placed by a marker the session draws at random for this render, so a message's own text
// (the default "<__media__>" included) never places media. NGAMIA_E_INVALID_INPUT when the bitmaps do not match the
// media parts, NGAMIA_E_FAILED when mtmd refuses one.
NGAMIA_API ngamia_status ngamia_chat_session_prompt_chunks(const ngamia_chat_session * s, mtmd_context * projector,
                                                          const mtmd_bitmap * const * bitmaps, size_t n_bitmaps,
                                                          bool add_bos, mtmd_input_chunks * out);
// The rendered prompt as text, for display and the trail; caller frees.
NGAMIA_API char *  ngamia_chat_session_prompt_text(const ngamia_chat_session * s);
// Fills the grammar, triggers, preserved tokens, generation prompt and reasoning tags the reply needs into
// `params`; the strings stay owned by the session.
NGAMIA_API void    ngamia_chat_session_sampler_params(const ngamia_chat_session * s, struct ngamia_sampler_params * params);
NGAMIA_API int32_t ngamia_chat_session_n_stops(const ngamia_chat_session * s);
NGAMIA_API const char * ngamia_chat_session_stop(const ngamia_chat_session * s, int32_t i);

// One delta of the parsed reply since the previous feed.
struct ngamia_chat_delta {
    const char * reasoning;     // new reasoning text, may be ""
    const char * content;       // new content text, may be ""
    int32_t      tool_index;    // -1 when this delta carries no tool call
    const char * tool_name;     // set on the first delta of a call
    const char * tool_id;
    const char * tool_arguments; // the arguments' new text
};

// Feeds generated text (whole UTF-8) with the token that produced it, or LLAMA_TOKEN_NULL. Returns the number
// of deltas, readable with ngamia_chat_session_delta until the next feed; a negative status on a parse error.
NGAMIA_API int32_t ngamia_chat_session_feed  (ngamia_chat_session * s, const char * text, size_t len, llama_token token);
// Ends the reply and parses it whole; returns deltas as feed does.
NGAMIA_API int32_t ngamia_chat_session_finish(ngamia_chat_session * s);
NGAMIA_API void    ngamia_chat_session_delta (const ngamia_chat_session * s, int32_t i, struct ngamia_chat_delta * out);

// The reply so far: content, reasoning, and its tool calls.
NGAMIA_API const char * ngamia_chat_session_content  (const ngamia_chat_session * s);
NGAMIA_API const char * ngamia_chat_session_reasoning(const ngamia_chat_session * s);
NGAMIA_API int32_t      ngamia_chat_session_n_tool_calls(const ngamia_chat_session * s);
NGAMIA_API void         ngamia_chat_session_tool_call(const ngamia_chat_session * s, int32_t i, struct ngamia_chat_tool_call * out);

// ---------------------------------------------------------------------------------------------------------
// Media (tools/mtmd): a prompt's text and media in order, encoded rows and their positions.

// One part of a prompt the program assembles itself: text, or one media item, never both.
struct ngamia_media_part {
    const char *        text;     // UTF-8, `len` bytes; NULL for a media part
    size_t              len;
    bool                controls; // the program's own template text: its control tokens read as control tokens
    const mtmd_bitmap * media;    // NULL for a text part
};

// The parts in order as mtmd chunks, each media item with the projector's own tokens around it and numbered in
// order within the call (mtmd numbers images per call). No marker: text, however it reads, places no media. BOS is
// not added: the program's own tokens carry it.
NGAMIA_API ngamia_status ngamia_media_tokenize(mtmd_context * projector, const struct ngamia_media_part * parts, size_t n_parts,
                                              mtmd_input_chunks * out);
// Frees a projector and its lock (mtmd_free): the free of a projector whose media ngamia encodes.
NGAMIA_API void ngamia_media_projector_free(mtmd_context * projector);
// Encodes a media chunk and copies its rows (mtmd_input_chunk_get_n_tokens rows of `n_embd` floats,
// llama_model_n_embd_inp) to `out`, which holds `cap` floats. Safe on one projector from several threads: mtmd keeps
// the output in its context and releases its lock when the encode returns (tools/mtmd/mtmd.cpp, mtmd_encode_chunk),
// so the encode and the copy hold one lock of the projector's.
NGAMIA_API ngamia_status ngamia_media_encode(mtmd_context * projector, const mtmd_input_chunk * chunk, int32_t n_embd,
                                            float * out, size_t cap);
// Gives `bitmap` the identity of its content, as mtmd's own helper names a file's ("use sha256 to prevent cache
// poisoning", tools/mtmd/mtmd-helper.cpp): the SHA-256 of its kind, its size and the SHA-256 of its bytes, in hex. A
// state's media segment carries it, so a program comparing a state's media with a prompt's compares what they hold.
NGAMIA_API ngamia_status ngamia_media_identify(struct mtmd_bitmap * bitmap);
// The positions of a media chunk's rows starting at `pos0`, `per_row` values each ([t, y, x, z] for M-RoPE, as
// mtmd's own helper lays them), into `out` (room for rows * per_row). The position after the chunk is
// pos0 + mtmd_input_chunk_get_n_pos. Returns the rows, or a negative status.
NGAMIA_API int32_t ngamia_media_positions(mtmd_context * projector, const mtmd_input_chunk * chunk, llama_pos pos0,
                                         int32_t per_row, llama_pos * out, size_t cap);

// ---------------------------------------------------------------------------------------------------------
// Speculative decoding: the drivers whole (common/speculative.h), on a target context and, where a model drafts,
// a draft context paired with it: an MTP context of the target's own model, or a context of a draft model.

enum ngamia_draft_kind {
    NGAMIA_DRAFT_SIMPLE   = 1, // a standalone draft model
    NGAMIA_DRAFT_EAGLE3   = 2,
    NGAMIA_DRAFT_MTP      = 3, // the target's own multi-token-prediction heads
    NGAMIA_DRAFT_DFLASH   = 4,
    NGAMIA_DRAFT_DSPARK   = 5,
    NGAMIA_DRAFT_DFLASH2  = 6,
    NGAMIA_DRAFT_LILICORR = 7,
    NGAMIA_DRAFT_NGRAM    = 8, // self-speculation from n-grams of the sequence; no draft context
    NGAMIA_DRAFT_NGRAM_MAP_K   = 9,  // n-gram keys only
    NGAMIA_DRAFT_NGRAM_MAP_K4V = 10, // n-gram keys and four m-gram values
    NGAMIA_DRAFT_NGRAM_MOD     = 11,
    NGAMIA_DRAFT_NGRAM_CACHE   = 12, // a three-level n-gram cache
};

struct ngamia_speculative_params {
    // The drafters, bit (1u << k) for each ngamia_draft_kind k, tried in common's order for each draft: n-gram
    // kinds any number, model kinds (SIMPLE to LILICORR) at most one, which drafts from the draft context.
    uint32_t kinds;
    int32_t n_max;          // most tokens drafted per step
    int32_t n_min;          // fewest worth verifying
    float   p_min;          // a drafted token below this probability ends the draft
    bool    probabilistic;  // sample the draft and verify by rejection, instead of argmax and match
};

typedef struct ngamia_speculative ngamia_speculative;

NGAMIA_API void ngamia_speculative_default_params(struct ngamia_speculative_params * out);
// Whether a draft model's vocabulary is compatible with the target's (common_speculative_are_compatible).
NGAMIA_API bool ngamia_speculative_compatible(const struct llama_model * target, const struct llama_model * draft);
// The context outputs a step needs: per sequence 1 + n_max, in total for n_seq sequences.
NGAMIA_API void ngamia_speculative_output_limits(int32_t n_batch, int32_t n_seq, int32_t n_max,
                                                 int32_t * total, int32_t * per_seq);
NGAMIA_API ngamia_speculative * ngamia_speculative_init(struct llama_context * target, struct llama_context * draft,
                                                        const struct ngamia_speculative_params * params, uint32_t n_seq,
                                                        char ** message);
NGAMIA_API void          ngamia_speculative_free   (ngamia_speculative * spec);
// Gives the drivers `seq`'s text history, `n` tokens of a memory ending at position `end`: a plain draft model reads
// it where its memory does not hold it in step, and drafts for no sequence holding media (`end` past `n`).
NGAMIA_API ngamia_status ngamia_speculative_begin  (ngamia_speculative * spec, llama_seq_id seq, const llama_token * prompt, int32_t n,
                                                    llama_pos end);
// Tells the drivers what the target just processed, every batch (they read hidden states for MTP and EAGLE-3; a plain
// draft model reads the tokens of the sequences in step, so its memory keeps the target's). An aborted or failed copy
// leaves those sequences out of step until they are begun again.
NGAMIA_API ngamia_status ngamia_speculative_process(ngamia_speculative * spec, const ngamia_batch * batch);
// Drafts up to n_max tokens after `last` at position pos0 of `seq`, whose history is now `n_prompt` text tokens: the
// drivers' copy of it, given at begin, grows by `tail`, the `n_tail` tokens added since. Returns the count, or a
// negative status: NGAMIA_E_NOT_HELD where the drivers do not hold the history's head, or a plain draft's memory is
// out of step (begin it again).
NGAMIA_API int32_t       ngamia_speculative_draft  (ngamia_speculative * spec, llama_seq_id seq, llama_pos pos0, llama_token last,
                                                    const llama_token * tail, int32_t n_tail, int32_t n_prompt,
                                                    int32_t n_max, llama_token * out, int32_t cap);
NGAMIA_API ngamia_status ngamia_speculative_accept (ngamia_speculative * spec, llama_seq_id seq, int32_t n_accepted);
// `seq` was leased, released, restored or emptied: a draft context's memory of it is emptied (as llama-server
// clears it for a new prompt); a plain draft follows the target's at once where the sequence drafts and the target
// holds none of it, else once begun, so a sequence that does not draft costs the draft model nothing.
NGAMIA_API ngamia_status ngamia_speculative_follow (ngamia_speculative * spec, llama_seq_id seq, bool drafts);
// The target's memory of `seq` was cut at `at`: a draft context's memory is cut there too.
NGAMIA_API ngamia_status ngamia_speculative_cut    (ngamia_speculative * spec, llama_seq_id seq, llama_pos at);
// The target's memory of `from` was copied to `to` (llama_memory_seq_cp): a draft context's memory is copied with it.
NGAMIA_API ngamia_status ngamia_speculative_copy   (ngamia_speculative * spec, llama_seq_id from, llama_seq_id to);
// The target's memory of `seq` changed where the drivers did not see it (a step aborted or failed after its ubatches
// were kept): a draft memory past the target's is trimmed to it; a fed drafter's short of it is emptied, to fill again
// from the target's next batch; a plain draft's short of it reads what it lacks at its next draft.
NGAMIA_API ngamia_status ngamia_speculative_settle (ngamia_speculative * spec, llama_seq_id seq);
// The bytes the checkpoints of a plain draft over a recurrent or hybrid model hold (one per sequence that drafted).
NGAMIA_API size_t       ngamia_speculative_kept   (const ngamia_speculative * spec);

// ---------------------------------------------------------------------------------------------------------
// Fit and memory (common/fit.h): what a model and context will take on each device before committing memory,
// and what a live context holds.

enum ngamia_memory_row_kind {
    NGAMIA_MEMORY_DEVICE      = 0,
    NGAMIA_MEMORY_HOST        = 1,
    NGAMIA_MEMORY_BUFFER_TYPE = 2,
};

struct ngamia_memory_row {
    enum ngamia_memory_row_kind kind;
    char    name[64];        // device or buffer type name, "Host" for the host row
    char    description[128];// device description, empty otherwise
    int64_t total;           // device memory, 0 unless a device row
    int64_t free;
    uint64_t model;          // bytes held, by kind of buffer
    uint64_t context;
    uint64_t compute;
};

// The memory a context's model, KV and compute buffers hold, one row per device, then host, then buffer types
// (e.g. the CPU repack type the weights landed in). Returns the count needed; writes up to cap. On a context of a
// model loaded with llama_model_params.no_alloc (and load mode none) it is what they would hold, nothing committed
// (common/fit.cpp: common_fit_measure).
NGAMIA_API int32_t ngamia_memory_breakdown(const struct llama_context * ctx, struct ngamia_memory_row * out, int32_t cap);

#ifdef __cplusplus
}
#endif
