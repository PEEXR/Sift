// "System 1" zero-shot screenshot decider for llama.cpp vision models (VisionPsy2 / Qwen3.5-VL family).
//
// One pass per screenshot, no generation: the system prompt + image are evaluated once on sequence 0,
// then each statement branches off that cached prefix (llama_memory_seq_cp) on its own sequence, all
// statements in one llama_decode batch, and P(yes) is read from the logits at the last prompt token
// (softmax mass of Yes-like tokens / (Yes + No)). Same prompt as vlm_run.py --per-question.
//
// usage: sift-sys1 -m MODEL -mm MMPROJ -q QUESTIONS.json -l LIST.txt -o OUT.jsonl
//                  [-t threads] [--t-vision N] [-ngl N] [--image-max-tokens N] [--image-min-tokens N]
//                  [-c ctx] [--ubatch N] [--prompt-fmt full|short|bare|ultra] [--only-coll]
//                  [--fa on|off|auto] [--kv-q8] [--no-sys-cache] [--empty-sys] [--limit N]
//   QUESTIONS.json: {"system": "...", "coll": [keys], "questions": [[key, statement], ...]}
//   LIST.txt: one line per screenshot: "<name>\t<path to image>"
// Output lines: {"file","coll":{k:p},"junk":{k:p},"seconds","n_image_tokens","truncated":false,
//                "n_img_tok","n_branch_tok","t_image","t_branch"}
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
using json = nlohmann::ordered_json;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Same normalisation as vlm_run.py::_answer_kind: strip whitespace and . : , ; " ' ` then lowercase.
static int answer_kind(const std::string & tok) {
    size_t a = 0, b = tok.size();
    // python: token.strip().strip(".:,;\"'`")
    while (a < b && std::isspace((unsigned char) tok[a])) a++;
    while (b > a && std::isspace((unsigned char) tok[b - 1])) b--;
    while (a < b && std::strchr(".:,;\"'`", tok[a])) a++;
    while (b > a && std::strchr(".:,;\"'`", tok[b - 1])) b--;
    std::string t = tok.substr(a, b - a);
    for (auto & c : t) c = (char) std::tolower((unsigned char) c);
    if (t == "yes") return 1;
    if (t == "no") return 0;
    return -1;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & s, bool parse_special = true) {
    int n = -llama_tokenize(vocab, s.c_str(), (int) s.size(), nullptr, 0, false, parse_special);
    std::vector<llama_token> out(n);
    llama_tokenize(vocab, s.c_str(), (int) s.size(), out.data(), n, false, parse_special);
    return out;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

static enum llama_flash_attn_type parse_fa(const std::string & s) {
    if (s == "on" || s == "1" || s == "enabled") return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (s == "off" || s == "0" || s == "disabled") return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}

static std::string make_suffix(const std::string & fmt, const std::string & stmt) {
    if (fmt == "full") {
        return "Statement: " + stmt +
               "\nIs the statement true? Answer Yes or No.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    if (fmt == "short") {
        return stmt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    if (fmt == "bare") {
        return stmt + "<|im_end|>\n<|im_start|>assistant\n";
    }
    if (fmt == "ultra") {
        return "\n" + stmt + "\nAnswer Yes or No: ";
    }
    fprintf(stderr, "unknown --prompt-fmt: %s\n", fmt.c_str());
    std::exit(2);
}

int main(int argc, char ** argv) {
    std::string model_path, mmproj_path, q_path, list_path, out_path;
    std::string prompt_fmt = "full";
    std::string fa_str = "auto";
    int threads = 8, t_vision = -1, ngl = 99, img_max = -1, img_min = -1, n_ctx = 4096, n_ubatch = 512;
    int limit = -1;
    bool only_coll = false, kv_q8 = false, sys_cache = true, empty_sys = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-m") model_path = next();
        else if (a == "-mm") mmproj_path = next();
        else if (a == "-q") q_path = next();
        else if (a == "-l") list_path = next();
        else if (a == "-o") out_path = next();
        else if (a == "-t") threads = std::stoi(next());
        else if (a == "--t-vision") t_vision = std::stoi(next());
        else if (a == "-ngl") ngl = std::stoi(next());
        else if (a == "-c") n_ctx = std::stoi(next());
        else if (a == "--ubatch") n_ubatch = std::stoi(next());
        else if (a == "--image-max-tokens") img_max = std::stoi(next());
        else if (a == "--image-min-tokens") img_min = std::stoi(next());
        else if (a == "--prompt-fmt") prompt_fmt = next();
        else if (a == "--fa") fa_str = next();
        else if (a == "--only-coll") only_coll = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--no-sys-cache") sys_cache = false;
        else if (a == "--empty-sys") empty_sys = true;
        else if (a == "--limit") limit = std::stoi(next());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || mmproj_path.empty() || q_path.empty() || list_path.empty() || out_path.empty()) {
        fprintf(stderr, "usage: %s -m MODEL -mm MMPROJ -q QUESTIONS.json -l LIST.txt -o OUT.jsonl\n", argv[0]);
        return 2;
    }
    if (t_vision <= 0) t_vision = threads;
    const auto fa_type = parse_fa(fa_str);

    json qj = json::parse(std::ifstream(q_path));
    const std::string system = empty_sys ? "" : qj["system"].get<std::string>();
    std::set<std::string> coll(qj["coll"].begin(), qj["coll"].end());
    std::vector<std::pair<std::string, std::string>> qs;
    for (auto & q : qj["questions"]) {
        std::string key = q[0];
        if (only_coll && !coll.count(key)) continue;
        qs.emplace_back(key, q[1]);
    }
    const int NQ = (int) qs.size();
    if (NQ == 0) { fprintf(stderr, "no questions selected\n"); return 2; }

    // already done (resume)
    std::set<std::string> done;
    {
        std::ifstream f(out_path);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            try { done.insert(json::parse(line)["file"].get<std::string>()); } catch (...) {}
        }
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 2048;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = NQ + 1;
    cp.kv_unified = true;  // branches share the prefix cells
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = fa_type;
    if (kv_q8) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    llama_memory_t mem = llama_get_memory(ctx);

    auto mcp = mtmd_context_params_default();
    mcp.use_gpu = ngl > 0;
    mcp.n_threads = t_vision;
    mcp.print_timings = false;
    mcp.flash_attn_type = fa_type;
    if (img_max > 0) mcp.image_max_tokens = img_max;
    if (img_min > 0) mcp.image_min_tokens = img_min;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mcp);
    if (!mctx) { fprintf(stderr, "failed to load mmproj\n"); return 1; }

    // Yes / No token sets over the whole vocab
    std::vector<llama_token> yes_ids, no_ids;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (llama_token t = 0; t < n_vocab; t++) {
        char buf[256];
        int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, false);
        if (n <= 0 || n >= (int) sizeof buf) continue;
        int k = answer_kind(std::string(buf, n));
        if (k == 1) yes_ids.push_back(t);
        else if (k == 0) no_ids.push_back(t);
    }

    // Static text prefix before image marker
    const std::string sys_prefix = empty_sys
        ? "<|im_start|>user\n"
        : "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n";
    const std::string full_prefix = sys_prefix + mtmd_default_marker();
    const std::string img_only_prefix = mtmd_default_marker();
    const auto sys_tokens = tokenize(vocab, sys_prefix, true);
    const llama_pos n_sys_tok = (llama_pos) sys_tokens.size();

    // Suffix tokens per statement (identical for every screenshot)
    std::vector<std::vector<llama_token>> suffix(NQ);
    int total_suffix = 0;
    for (int i = 0; i < NQ; i++) {
        suffix[i] = tokenize(vocab, make_suffix(prompt_fmt, qs[i].second), true);
        total_suffix += (int) suffix[i].size();
    }
    llama_batch batch = llama_batch_init(std::max(total_suffix, (int) sys_tokens.size()), 0, 1);

    fprintf(stderr,
            "[sys1] %zu yes, %zu no | %d q | fmt=%s fa=%s kv_q8=%d sys_cache=%d n_sys=%d n_br_tok=%d t=%d tv=%d ctx=%d ub=%d\n",
            yes_ids.size(), no_ids.size(), NQ, prompt_fmt.c_str(), fa_str.c_str(), (int) kv_q8,
            (int) sys_cache, (int) n_sys_tok, total_suffix, threads, t_vision, n_ctx, n_ubatch);

    // Pre-populate system prompt KV prefix once if enabled
    bool sys_cached_ready = false;
    bool sys_cache_disabled_by_model = false;
    auto eval_sys_prefix = [&]() -> bool {
        llama_memory_clear(mem, true);
        batch.n_tokens = 0;
        for (llama_pos j = 0; j < n_sys_tok; j++) {
            int b = batch.n_tokens++;
            batch.token[b] = sys_tokens[j];
            batch.pos[b] = j;
            batch.n_seq_id[b] = 1;
            batch.seq_id[b][0] = 0;
            batch.logits[b] = false;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "[sys1] sys prefix decode failed\n");
            return false;
        }
        sys_cached_ready = true;
        return true;
    };

    std::ifstream lf(list_path);
    std::ofstream of(out_path, std::ios::app);
    std::string line;
    int n_done = 0;
    std::vector<double> t_imgs, t_brs, t_tots;

    while (std::getline(lf, line)) {
        if (limit > 0 && n_done >= limit) break;
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string name = line.substr(0, tab), path = line.substr(tab + 1);
        if (done.count(name)) continue;
        double t0 = now_s();

        bool using_cached_sys = false;
        if (sys_cache && !sys_cache_disabled_by_model) {
            if (!sys_cached_ready) {
                if (!eval_sys_prefix()) return 1;
            } else {
                llama_memory_seq_keep(mem, 0);
                if (!llama_memory_seq_rm(mem, 0, n_sys_tok, -1)) {
                    fprintf(stderr, "[sys1] partial seq_rm unsupported by model; disabling sys_cache\n");
                    sys_cache_disabled_by_model = true;
                    sys_cached_ready = false;
                }
            }
            using_cached_sys = sys_cached_ready && !sys_cache_disabled_by_model;
        }
        if (!using_cached_sys) {
            llama_memory_clear(mem, true);
        }

        auto bw = mtmd_helper_bitmap_init_from_file(mctx, path.c_str(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) { fprintf(stderr, "[sys1] cannot load %s\n", path.c_str()); continue; }
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const std::string & pfx = using_cached_sys ? img_only_prefix : full_prefix;
        mtmd_input_text txt{pfx.c_str(), pfx.size(), !using_cached_sys, true};
        const mtmd_bitmap * bms[1] = {bw.bitmap};
        if (mtmd_tokenize(mctx, chunks, &txt, bms, 1) != 0) { fprintf(stderr, "[sys1] tokenize failed\n"); return 1; }
        int n_img_tok = 0;
        size_t n_prefix_tok = using_cached_sys ? (size_t) n_sys_tok : 0;
        for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
            auto ch = mtmd_input_chunks_get(chunks, c);
            n_prefix_tok += mtmd_input_chunk_get_n_tokens(ch);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) n_img_tok += (int) mtmd_input_chunk_get_n_tokens(ch);
        }
        llama_pos n_past = using_cached_sys ? n_sys_tok : 0;
        if (mtmd_helper_eval_chunks(mctx, ctx, chunks, n_past, 0, 2048, false, &n_past) != 0) {
            fprintf(stderr, "[sys1] eval failed for %s\n", name.c_str());
            return 1;
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        double t1 = now_s();

        // branch every statement off the cached prefix, one batch
        for (int i = 0; i < NQ; i++) llama_memory_seq_cp(mem, 0, i + 1, -1, -1);
        batch.n_tokens = 0;
        std::vector<int> last_idx(NQ);
        for (int i = 0; i < NQ; i++) {
            for (size_t j = 0; j < suffix[i].size(); j++) {
                int b = batch.n_tokens++;
                batch.token[b] = suffix[i][j];
                batch.pos[b] = n_past + (llama_pos) j;
                batch.n_seq_id[b] = 1;
                batch.seq_id[b][0] = i + 1;
                batch.logits[b] = j + 1 == suffix[i].size();
                if (batch.logits[b]) last_idx[i] = b;
            }
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "[sys1] branch decode failed\n"); return 1; }
        json jc = json::object(), jj = json::object();
        for (int i = 0; i < NQ; i++) {
            const float * lg = llama_get_logits_ith(ctx, last_idx[i]);
            float mx = -INFINITY;
            for (auto t : yes_ids) mx = std::max(mx, lg[t]);
            for (auto t : no_ids) mx = std::max(mx, lg[t]);
            double py = 0, pn = 0;
            for (auto t : yes_ids) py += std::exp((double) lg[t] - mx);
            for (auto t : no_ids) pn += std::exp((double) lg[t] - mx);
            double p = py / (py + pn);
            (coll.count(qs[i].first) ? jc : jj)[qs[i].first] = p;
        }
        double t2 = now_s();
        t_imgs.push_back(t1 - t0);
        t_brs.push_back(t2 - t1);
        t_tots.push_back(t2 - t0);
        json rec = {{"file", name}, {"coll", jc}, {"junk", jj}, {"seconds", std::round((t2 - t0) * 1e4) / 1e4},
                    {"n_image_tokens", (int) n_prefix_tok + (int) suffix[0].size()}, {"truncated", false},
                    {"n_img_tok", n_img_tok}, {"n_branch_tok", total_suffix},
                    {"t_image", std::round((t1 - t0) * 1e4) / 1e4},
                    {"t_branch", std::round((t2 - t1) * 1e4) / 1e4}};
        of << rec.dump() << "\n";
        of.flush();
        if (n_done++ % 20 == 0) fprintf(stderr, "[sys1] %d %s %.2fs (image %.2fs, branches %.2fs, %d img tok)\n",
                                       n_done, name.c_str(), t2 - t0, t1 - t0, t2 - t1, n_img_tok);
    }
    fprintf(stderr, "[sys1] DONE n=%d | median total=%.3fs image=%.3fs branch=%.3fs\n",
            n_done, median_of(t_tots), median_of(t_imgs), median_of(t_brs));
    llama_batch_free(batch);
    mtmd_free(mctx);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
