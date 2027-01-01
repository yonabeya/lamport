// One fresh process per (block, batch size). See PROTOCOL.md for the estimand.
#include <llama.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int capacity = 4096;
constexpr int chunk = 512;
constexpr int warmup = 8;
constexpr int steps = 64;

void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

// Same teacher-forced history for sequence s at position p in every arm of a block.
llama_token token(int pair, int s, int p) {
    return 1000 + (31847 * p + 283 * s + 4073 * pair) % 100003;
}

struct Bench {
    llama_context *ctx;
    llama_batch_ext *batch;
    int width, vocab, pair;
    std::map<std::pair<int, int>, std::vector<float>> saved;

    void add(int s, int p, int idx, bool output) {
        const int j = llama_batch_ext_add_token(batch, s, token(pair, s, p));
        check(j == idx, "bad batch index");
        const llama_pos pos = p;
        check(llama_batch_ext_set_pos(batch, j, &pos), "bad position");
        check(llama_batch_ext_set_output_logits(batch, j, output), "logits");
    }

    void submit() {
        check(!llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch), "decode failed");
        llama_synchronize(ctx);
    }

    void step(const std::vector<int> &live, int offset) {
        llama_batch_ext_clear(batch);
        for (int s = 0; s < width; ++s) add(s, live[s] + offset, s, true);
        submit();
    }

    void positions(const std::vector<int> &live, int offset) {
        const auto mem = llama_get_memory(ctx);
        for (int s = 0; s < width; ++s) {
            check(llama_memory_seq_pos_min(mem, s) == 0, "eviction");
            check(llama_memory_seq_pos_max(mem, s) == live[s] + offset - 1, "wrong length");
        }
    }

    void prefill(const std::vector<int> &live) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int s = 0; s < width; ++s) {
            const int n = live[s] - warmup;
            check(n > 0 && live[s] + steps <= capacity, "length out of range");
            for (int begin = 0; begin < n; begin += chunk) {
                llama_batch_ext_clear(batch);
                const int count = std::min(chunk, n - begin);
                for (int j = 0; j < count; ++j) add(s, begin + j, j, j == count - 1);
                submit();
            }
        }
        for (int t = -warmup; t < 0; ++t) step(live, t);
        positions(live, 0);
    }

    // First visit stores a full final logit vector. Every subsequent visit checks
    // all vocabulary entries against that vector, irrespective of arm order.
    void compare(const std::vector<int> &live) {
        int n = 0, changed = 0, disagreements = 0;
        double max_abs = 0;
        std::cout << ",\"top\":[";
        for (int s = 0; s < width; ++s) {
            const float *x = llama_get_logits_ith(ctx, s);
            check(x, "missing logits");
            const auto win = std::max_element(x, x + vocab) - x;
            std::cout << (s ? "," : "") << win;
            const auto key = std::make_pair(s, live[s]);
            const auto found = saved.find(key);
            for (int i = 0; i < vocab; ++i) check(std::isfinite(x[i]), "nonfinite logits");
            if (found == saved.end()) {
                saved[key].assign(x, x + vocab);
                continue;
            }
            const auto &y = found->second;
            ++n;
            disagreements += win != std::max_element(y.begin(), y.end()) - y.begin();
            for (int i = 0; i < vocab; ++i) {
                changed += x[i] != y[i];
                max_abs = std::max(max_abs, std::abs(double(x[i]) - y[i]));
            }
        }
        std::cout << "],\"repeat\":" << n << ",\"different\":" << changed
                  << ",\"max_abs\":" << max_abs << ",\"top_changes\":" << disagreements;
    }

    void run(int mean, int swing) {
        std::vector<int> live(width);
        for (int s = 0; s < width; ++s) live[s] = mean + ((s & 1) ? swing : -swing);
        prefill(live);
        std::array<int64_t, steps> ns;
        auto prev = Clock::now();
        for (int i = 0; i < steps; ++i) {
            step(live, i);
            const auto end = Clock::now();
            ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - prev).count();
            prev = end;
        }
        positions(live, steps);
        std::cout << "{\"batch\":" << width << ",\"live\":" << mean
                  << ",\"swing\":" << swing << ",\"ns\":[";
        for (int i = 0; i < steps; ++i) std::cout << (i ? "," : "") << ns[i];
        std::cout << "]";
        compare(live);
        std::cout << "}\n" << std::flush;
    }
};

int execute(int argc, char **argv) {
    check(argc == 4, "usage: capture MODEL.gguf BATCH PAIR < sequence-of-cases");
    const int width = std::stoi(argv[2]), pair = std::stoi(argv[3]);
    check(width > 0 && width <= 16 && width % 2 == 0 && pair >= 0 && pair < 32, "shape");
    check(llama_supports_gpu_offload(), "GPU required");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    Model model(llama_model_load_from_file(argv[1], mp), llama_model_free);
    check(model.get(), "model");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    check(vocab == 151936 && llama_model_n_layer(model.get()) == 28 &&
          llama_model_n_embd(model.get()) == 1024 &&
          llama_model_n_head_kv(model.get()) == 8, "expected Qwen3-0.6B-Base");
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity * width;
    cp.n_seq_max = width;
    cp.n_batch = cp.n_ubatch = chunk;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.kv_unified = false;
    cp.offload_kqv = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.no_perf = true;
    using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
    Context ctx(llama_init_from_model(model.get(), cp), llama_free);
    check(ctx && llama_n_ctx_seq(ctx.get()) == capacity &&
          llama_n_seq_max(ctx.get()) == unsigned(width), "capacity");
    using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
    Batch batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    check(batch.get(), "batch");
    Bench b{ctx.get(), batch.get(), width, vocab, pair, {}};
    int mean, swing;
    while (std::cin >> mean >> swing) {
        check(mean >= 256 && mean <= 3584 && std::abs(swing) <= 1024, "invalid case");
        b.run(mean, swing);
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    llama_backend_init();
    int rc = 1;
    try {
        rc = execute(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
    }
    llama_backend_free();
    return rc;
}
