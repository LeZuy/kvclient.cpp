#include "kvclient.h"
#include "llama.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// fill the batch with tokens at consecutive positions starting from pos_0, output logits only for the last one
static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf [-n n_predict] [-ngl n_gpu_layers] [-t n_threads] [-c cache_dir] [--cluster file --self index] [prompt]\n", argv[0]);
    printf("\n");
}

static int32_t file_restore(llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud) {
    const char * path = ((const std::string *) ud)->c_str();
    if (FILE * f = fopen(path, "rb")) {
        fclose(f);
    } else {
        return 0;
    }
    std::vector<llama_token> saved(llama_n_ctx(ctx));
    size_t n_saved = 0;
    if (llama_state_seq_load_file(ctx, path, seq, saved.data(), saved.size(), &n_saved) == 0) {
        return -1;
    }
    int32_t m = 0;
    while (m < n_tokens && m < (int32_t) n_saved && saved[m] == tokens[m]) {
        ++m;
    }
    return m; 
}

static int32_t file_publish(llama_context * ctx, llama_seq_id seq, const llama_token * tokens, int32_t n_tokens, void * ud) {
    const char * path = ((const std::string *) ud)->c_str();
    return llama_state_seq_save_file(ctx, path, seq, tokens, n_tokens) > 0 ? 0 : -1;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // path to the model gguf file
    std::string model_path = "./models/qwen2.5-3b-f16.gguf";
    // path to the cache gguf file
    std::string cache_path = "./cache/";
    // prompt to generate text from
    std::string prompt = "What is blockchain?";
    // number of layers to offload to the GPU
    int ngl = 99;
    // number of tokens to predict
    int n_predict = 32;
    // number of CPU threads
    int n_threads = 4;
    // cluster file (empty: local cache only) and the index of this node in it
    std::string cluster;
    int self = 0;

    // parse command line arguments
    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0) {
                if (i + 1 < argc) {
                    model_path = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-n") == 0) {
                if (i + 1 < argc) {
                    try {
                        n_predict = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-ngl") == 0) {
                if (i + 1 < argc) {
                    try {
                        ngl = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
                cache_path = argv[++i];
            } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
                n_threads = atoi(argv[++i]);
            } else if (strcmp(argv[i], "--cluster") == 0 && i + 1 < argc) {
                cluster = argv[++i];
            } else if (strcmp(argv[i], "--self") == 0 && i + 1 < argc) {
                self = atoi(argv[++i]);
            } else {
                // prompt starts here
                break;
            }
        }
        if (model_path.empty()) {
            print_usage(argc, argv);
            return 1;
        }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) {
                prompt += " ";
                prompt += argv[i];
            }
        }
    }

    llama_backend_init();

    // initialize the model

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    
    char profile[512];
    kvc_model_profile(model, profile, sizeof(profile));

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    // tokenize the prompt

    // find the number of tokens in the prompt
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);

    // allocate space for the tokens and tokenize the prompt
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
        return 1;
    }

    // initialize the context

    llama_context_params ctx_params = llama_context_default_params();
    // n_ctx is the context size
    ctx_params.n_ctx = n_prompt + n_predict - 1;
    // n_batch is the maximum number of tokens that can be processed in a single call to llama_decode
    ctx_params.n_batch = n_prompt;
    // enable performance counters
    ctx_params.no_perf = false;
    ctx_params.n_threads       = n_threads;
    ctx_params.n_threads_batch = n_threads;

    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        return 1;
    }

    // initialize the sampler

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);

    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // print the prompt token-by-token

    for (auto id : prompt_tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            return 1;
        }
        std::string s(buf, n);
        printf("%s", s.c_str());
    }

    // kvc_params kvcparams = kvc_default_params();
    // if (!cache_path.empty()) {
    //     kvcparams.restore   = chunk_restore;
    //     kvcparams.publish   = chunk_publish;
    //     kvcparams.user_data = & cache_path;
    // }

    // three modes to compare: -c "" (no cache), -c dir (LOCAL), -c dir --cluster file --self i (KVClient)
    kvc_chunk_store * store = nullptr;
    kvc_params kvcparams = kvc_default_params();
    if (!cache_path.empty()) {
        store = cluster.empty() ? kvc_chunk_store_init(model, cache_path.c_str())
                                : kvc_chunk_store_init_net(model, cache_path.c_str(), cluster.c_str(), (uint32_t) self);
        if (!store) {
            fprintf(stderr, "%s: error: %s\n", __func__, kvc_last_error());
            return 1;
        }
        kvcparams = kvc_chunk_store_params(store);
    }

    kvc_context * kvc = kvc_init(ctx, kvcparams);
    if (kvc == NULL) {
        fprintf(stderr, "%s: error: this model is not supported by kvc\n", __func__);
        return 1;
    }
    

    // prepare a batch for the prompt

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int n_tokens = n_prompt; // number of tokens in the current batch

    batch_set_tokens(batch, prompt_tokens.data(), n_prompt, 0);

    if (llama_model_has_encoder(model)) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch)) {
            fprintf(stderr, "%s : failed to eval\n", __func__);
            return 1;
        }

        llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
        if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
            decoder_start_token_id = llama_vocab_bos(vocab);
        }

        batch_set_tokens(batch, &decoder_start_token_id, 1, 0);
        n_tokens = 1;
    }

    // main loop

    const auto t_main_start = ggml_time_us();
    int n_decode = 0;
    llama_token new_token_id;

    for (int n_pos = 0; n_pos + n_tokens < n_prompt + n_predict; ) {

        kvc_prefill_result pr = {};

        // evaluate the current batch with the transformer model
        const bool is_prefill = n_pos == 0;

        const int32_t rc = is_prefill 
            ? kvc_prefill(kvc, 0, prompt_tokens.data(), n_prompt, &pr) 
            : llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        
        if (rc != 0) {
            fprintf(stderr, "%s : failed to eval, return code %d\n", __func__, 1);
            return 1;
        }

        if (is_prefill) {
            fprintf(stderr, "\n[kvc] restored %d, computed %d tokens (%.1f ms + %.1f ms)\n",
                    pr.n_restored, pr.n_computed, pr.t_restore_us / 1000.0, pr.t_compute_us / 1000.0);
        }

        n_pos += n_tokens;

        // sample the next token
        {
            new_token_id = llama_sampler_sample(smpl, ctx, -1);

            // is it an end of generation?
            if (llama_vocab_is_eog(vocab, new_token_id)) {
                break;
            }

            char buf[128];
            int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
                return 1;
            }
            std::string s(buf, n);
            printf("%s", s.c_str());
            fflush(stdout);

            if (is_prefill && kvc_publish(kvc, 0, prompt_tokens.data(), n_prompt) != 0) {
                fprintf(stderr, "\n[kvc] publish failed\n");
            }

            // prepare the next batch with the sampled token
            batch_set_tokens(batch, &new_token_id, 1, n_pos);
            n_tokens = 1;

            n_decode += 1;
        }
    }

    // kvc_kv_state * st = kvc_state_export(ctx, 0);
    // sort by pos -> dyadic chunk -> save by hash -> llama clear -> append chunk -> import state

    // printf("\nn_prompt + n_decode: %d", n_prompt + n_decode);
    // printf("\nn_prompt + n_predict: %d", n_prompt + n_predict);
    // printf("\nctx_params.n_ctx: %d", ctx_params.n_ctx);
    // if (kvc_kv_state_save_chunks(st, cache_path.c_str(), profile, prompt_tokens.data(), n_prompt + n_predict - 1) < 0){
    //     fprintf(stderr, "%s\n", kvc_last_error());
    // }

    // const int32_t rc = kvc_kv_state_save(st, cache_path.c_str(), profile, nullptr, 0);

    printf("\n");

    const auto t_main_end = ggml_time_us();

    fprintf(stderr, "%s: decoded %d tokens in %.2f s, speed: %.2f t/s\n",
            __func__, n_decode, (t_main_end - t_main_start) / 1000000.0f, n_decode / ((t_main_end - t_main_start) / 1000000.0f));

    fprintf(stderr, "\n");
    llama_perf_sampler_print(smpl);
    llama_perf_context_print(ctx);
    fprintf(stderr, "\n");

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    kvc_chunk_store_print_stats(store);
    kvc_free(kvc);
    kvc_chunk_store_free(store);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
