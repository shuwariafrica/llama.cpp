// The C layer's boundary returns a code where llama.cpp or common/ would abort the process: a batch past llama_n_batch,
// a token outside the vocabulary, a sequence outside the context, a sample at an entry that did not output, a replayed
// token the grammar refuses, a replayed end of generation the grammar does not accept, sampler parameters naming a
// stage, a Mirostat version or a trigger kind common/ does not know, chat inputs naming a tool choice or a part kind
// outside their enums, and a set of draft kinds the speculative drivers
// cannot run. Each case asserts the code and that the process lives on to the next. Exit 0 only when every check holds.
// Usage: ngamia-test-cboundary <model>
#include "llama.h"
#include "ngamia.h"

#include <stdio.h>
#include <string.h>

static int passes = 0, fails = 0;

static void check(const char * name, int ok, const char * detail) {
    printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, detail);
    fflush(stdout);
    if (ok) {
        passes++;
    } else {
        fails++;
    }
}

static void quiet(enum ggml_log_level level, const char * text, void * data) {
    (void) level;
    (void) text;
    (void) data;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: cboundary <model>\n");
        return 2;
    }
    llama_log_set(quiet, NULL);
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 256;
    cp.n_batch   = 8;
    cp.n_ubatch  = 8;
    cp.n_seq_max = 2;
    struct llama_context * ctx = model ? llama_init_from_model(model, cp) : NULL;
    ngamia_batch * b = ctx ? ngamia_batch_init(ctx) : NULL;
    if (b == NULL) {
        printf("FAIL the model, context and batch are made\nsummary: 0 pass, 1 fail\n");
        return 1;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    char detail[256];

    // capacity, vocabulary and sequence are checked as each entry is added
    int32_t last = 0;
    for (int32_t i = 0; i < 8; i++) {
        last = ngamia_batch_add(b, 1 + i, i, 0, i == 7);
    }
    const int32_t ninth = ngamia_batch_add(b, 9, 8, 0, false);
    snprintf(detail, sizeof detail, "eighth -> %d, ninth -> %d, size %d, room %d", last, ninth, ngamia_batch_size(b), ngamia_batch_room(b));
    check("an entry past llama_n_batch is refused with NGAMIA_BATCH_FULL", last == 7 && ninth == NGAMIA_BATCH_FULL && ngamia_batch_size(b) == 8,
          detail);
    ngamia_batch_clear(b);
    const int32_t past = ngamia_batch_add(b, n_vocab, 0, 0, true);
    const int32_t negative = ngamia_batch_add(b, -1, 0, 0, true);
    snprintf(detail, sizeof detail, "id %d -> %d, id -1 -> %d, size %d", n_vocab, past, negative, ngamia_batch_size(b));
    check("a token outside the vocabulary is refused with NGAMIA_BATCH_BAD_TOKEN",
          past == NGAMIA_BATCH_BAD_TOKEN && negative == NGAMIA_BATCH_BAD_TOKEN && ngamia_batch_size(b) == 0, detail);
    const int32_t seq = ngamia_batch_add(b, 1, 0, 2, true);
    snprintf(detail, sizeof detail, "sequence 2 of 2 -> %d", seq);
    check("a sequence outside the context is refused with NGAMIA_BATCH_BAD_SEQ", seq == NGAMIA_BATCH_BAD_SEQ, detail);

    // a sample at an entry that did not output, then replays the grammar refuses
    llama_token prompt[8];
    const int32_t n = llama_tokenize(vocab, "Answer yes or no:", 17, prompt, 8, false, false);
    ngamia_batch_clear(b);
    for (int32_t i = 0; i < n; i++) {
        ngamia_batch_add(b, prompt[i], i, 0, i == n - 1);
    }
    const int32_t processed = ngamia_batch_process(b, false);
    struct ngamia_sampler_params sp;
    ngamia_sampler_default_params(&sp);
    sp.grammar        = "root ::= \"yes\"";
    sp.grammar_origin = NGAMIA_GRAMMAR_PROGRAM;
    char * why = NULL;
    ngamia_sampler * s = ngamia_sampler_init(model, &sp, &why);
    llama_token t = 0;
    const ngamia_status notOutput = s ? ngamia_sampler_sample(s, b, 0, &t) : NGAMIA_E_FAILED;
    const ngamia_status output = s ? ngamia_sampler_sample(s, b, n - 1, &t) : NGAMIA_E_FAILED;
    snprintf(detail, sizeof detail, "processed %d; entry 0 -> %d; entry %d -> %d (token %d)", processed, notOutput, n - 1, output, t);
    check("a sample at an entry that did not output is refused with NGAMIA_E_INVALID_ARGUMENT",
          processed == 0 && n > 1 && notOutput == NGAMIA_E_INVALID_ARGUMENT && output == NGAMIA_OK, detail);

    llama_token no[4];
    const int32_t nn = llama_tokenize(vocab, "no", 2, no, 4, false, false);
    ngamia_sampler_reset(s);
    const ngamia_status refused = ngamia_sampler_replay(s, no, nn);
    snprintf(detail, sizeof detail, "replay of \"no\" (%d tokens) under root ::= \"yes\" -> %d", nn, refused);
    check("a replayed token the grammar refuses returns NGAMIA_E_INVALID_INPUT", nn > 0 && refused == NGAMIA_E_INVALID_INPUT, detail);

    const llama_token eos = llama_vocab_eos(vocab);
    ngamia_sampler_reset(s);
    const ngamia_status eog = ngamia_sampler_replay(s, &eos, 1);
    snprintf(detail, sizeof detail, "replay of the end of generation (%d) under root ::= \"yes\" -> %d", eos, eog);
    check("a replayed end of generation the grammar does not accept returns NGAMIA_E_INVALID_INPUT", eog == NGAMIA_E_INVALID_INPUT, detail);

    // sampler parameters common_sampler_init would assert on: refused with a message, before common sees them
    {
        struct ngamia_sampler_params bad;
        const enum ngamia_sampler_stage stages[] = { NGAMIA_STAGE_TOP_K, (enum ngamia_sampler_stage) 42 };
        ngamia_sampler_default_params(&bad);
        bad.stages   = stages;
        bad.n_stages = 2;
        char * m1 = NULL;
        ngamia_sampler * s1 = ngamia_sampler_init(model, &bad, &m1);
        snprintf(detail, sizeof detail, "stage 42 -> %s: %s", s1 ? "ACCEPTED" : "refused", m1 ? m1 : "no message");
        check("a sampler stage outside ngamia_sampler_stage is refused, naming the stage", s1 == NULL && m1 != NULL && strstr(m1, "stage") != NULL, detail);
        ngamia_sampler_free(s1);
        ngamia_free(m1);

        ngamia_sampler_default_params(&bad);
        bad.mirostat = 3;
        char * m2 = NULL;
        ngamia_sampler * s2 = ngamia_sampler_init(model, &bad, &m2);
        snprintf(detail, sizeof detail, "mirostat 3 -> %s: %s", s2 ? "ACCEPTED" : "refused", m2 ? m2 : "no message");
        check("a Mirostat version other than 0, 1 or 2 is refused, naming Mirostat", s2 == NULL && m2 != NULL && strstr(m2, "Mirostat") != NULL, detail);
        ngamia_sampler_free(s2);
        ngamia_free(m2);

        const struct ngamia_grammar_trigger trigger = { (enum ngamia_grammar_trigger_kind) 9, "yes", LLAMA_TOKEN_NULL };
        ngamia_sampler_default_params(&bad);
        bad.grammar      = "root ::= \"yes\"";
        bad.grammar_lazy = true;
        bad.triggers     = &trigger;
        bad.n_triggers   = 1;
        char * m3 = NULL;
        ngamia_sampler * s3 = ngamia_sampler_init(model, &bad, &m3);
        snprintf(detail, sizeof detail, "trigger kind 9 -> %s: %s", s3 ? "ACCEPTED" : "refused", m3 ? m3 : "no message");
        check("a grammar trigger kind outside ngamia_grammar_trigger_kind is refused, naming the trigger kind", s3 == NULL && m3 != NULL && strstr(m3, "trigger kind") != NULL, detail);
        ngamia_sampler_free(s3);
        ngamia_free(m3);
    }

    // chat inputs outside their enums: refused, never read as some other choice
    {
        char * tm = NULL;
        ngamia_chat_templates * templates = ngamia_chat_templates_init(model, NULL, &tm);
        const struct ngamia_chat_part text = { NGAMIA_PART_TEXT, "Hello" };
        struct ngamia_chat_message msg = { "user", &text, 1, NULL, NULL, 0, NULL, NULL };
        struct ngamia_chat_inputs in;
        memset(&in, 0, sizeof in);
        in.messages              = &msg;
        in.n_messages            = 1;
        in.add_generation_prompt = true;
        in.tool_choice           = (enum ngamia_tool_choice) 7;
        char * m1 = NULL;
        ngamia_chat_session * c1 = templates ? ngamia_chat_session_init(templates, vocab, &in, &m1) : NULL;
        snprintf(detail, sizeof detail, "templates %s; tool choice 7 -> %s: %s", templates ? "loaded" : "REFUSED",
                 c1 ? "ACCEPTED" : "refused", m1 ? m1 : "no message");
        check("a tool choice outside ngamia_tool_choice is refused, naming the tool choice", templates != NULL && c1 == NULL && m1 != NULL && strstr(m1, "tool choice") != NULL, detail);
        ngamia_chat_session_free(c1);
        ngamia_free(m1);

        const struct ngamia_chat_part odd = { (enum ngamia_chat_part_kind) 5, "Hello" };
        msg.parts      = &odd;
        in.tool_choice = NGAMIA_TOOL_CHOICE_AUTO;
        char * m2 = NULL;
        ngamia_chat_session * c2 = templates ? ngamia_chat_session_init(templates, vocab, &in, &m2) : NULL;
        snprintf(detail, sizeof detail, "part kind 5 -> %s: %s", c2 ? "ACCEPTED" : "refused", m2 ? m2 : "no message");
        check("a message part kind outside ngamia_chat_part_kind is refused, naming the part kind", templates != NULL && c2 == NULL && m2 != NULL && strstr(m2, "part kind") != NULL, detail);
        ngamia_chat_session_free(c2);
        ngamia_free(m2);
        ngamia_chat_templates_free(templates);
        ngamia_free(tm);
    }

    // the drivers' kinds: a set common cannot run is refused with a message, before common sees it
    struct llama_context * dctx = llama_init_from_model(model, cp);
    struct ngamia_speculative_params kp;
    ngamia_speculative_default_params(&kp);
    const uint32_t ngram = 1u << NGAMIA_DRAFT_NGRAM, simple = 1u << NGAMIA_DRAFT_SIMPLE, mtp = 1u << NGAMIA_DRAFT_MTP;
    const struct { uint32_t kinds; int with_draft; } bad[] = {
        { 0u, 0 }, { ngram | (1u << 20), 0 }, { simple | mtp, 1 }, { simple, 0 }, { ngram, 1 },
    };
    int refusedAll = dctx != NULL;
    char seen[160] = "";
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        char * msg = NULL;
        kp.kinds = bad[i].kinds;
        ngamia_speculative * sx = ngamia_speculative_init(ctx, bad[i].with_draft ? dctx : NULL, &kp, 2, &msg);
        refusedAll = refusedAll && sx == NULL && msg != NULL;
        if (sx != NULL) {
            ngamia_speculative_free(sx);
        }
        size_t used = strlen(seen);
        snprintf(seen + used, sizeof seen - used, "%s%s", i ? " | " : "", sx == NULL ? (msg ? "refused" : "refused, no message") : "ACCEPTED");
        ngamia_free(msg);
    }
    char * okmsg = NULL;
    kp.kinds = ngram | (1u << NGAMIA_DRAFT_NGRAM_CACHE);
    ngamia_speculative * accepted = ngamia_speculative_init(ctx, NULL, &kp, 2, &okmsg);
    snprintf(detail, sizeof detail, "none, an unknown bit beside an n-gram kind, two model kinds, a model kind without a draft, a draft without one: %s; n-gram set alone: %s",
             seen, accepted ? "accepted" : "refused");
    check("a set of draft kinds the drivers cannot run is refused with a message; an n-gram set alone is accepted",
          refusedAll && accepted != NULL, detail);
    if (accepted != NULL) {
        ngamia_speculative_free(accepted);
    }
    ngamia_free(okmsg);
    if (dctx != NULL) {
        llama_free(dctx);
    }

    ngamia_sampler_free(s);
    ngamia_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    printf("summary: %d pass, %d fail\n", passes, fails);
    return fails == 0 ? 0 : 1;
}
