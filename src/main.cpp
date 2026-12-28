#include "pocketroute.hpp"
#include <cstdio>
#include <cstring>

int batch(int argc, char** argv);
int benchmark(int argc, char** argv);

int main(int argc, char** argv) try {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0)
        return benchmark(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--batch") == 0)
        return batch(argc, argv);
    char digits[32]{};
    char default_model[] = "models/reverse.pr", trace_flag[] = "--trace";
    char* interactive[] = {argv[0], default_model, digits, trace_flag};
    const bool demo = argc == 1;
    if (demo) {
        std::puts("PocketRoute | CPU MoE decoder | 4 experts, top 2");
        std::printf("Enter four digits and press Enter [3702]: ");
        std::fflush(stdout);
        if (!std::fgets(digits, sizeof digits, stdin)) return 2;
        digits[std::strcspn(digits, "\r\n")] = '\0';
        if (!digits[0]) std::strcpy(digits, "3702");
        if (std::strlen(digits) == 4) std::strcat(digits, "=");
        argc = 4;
        argv = interactive;
    }
    bool trace = false, expand = false, bypass = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--trace") == 0) trace = true;
        else if (std::strcmp(argv[i], "--expand") == 0) expand = true;
        else if (std::strcmp(argv[i], "--no-experts") == 0) bypass = true;
        else throw std::invalid_argument("expected --trace, --expand or --no-experts");
    }
    if (argc < 3 || std::strlen(argv[2]) != 5 ||
        argv[2][4] != '=' || std::strspn(argv[2], "0123456789") != 4) {
        std::fprintf(stderr, "Usage: pocketroute MODEL 3702= [--trace] [--expand] [--no-experts]\n"
                             "       pocketroute --batch MODEL 3702= 0007= [--slots N] [--chunk N] [--trace] [--gpu-mask M]\n"
                             "       pocketroute --bench MODEL [--rounds N] [--requests N] [--csv]\n");
        return 2;
    }
    auto model = pr::Model::load(argv[1]);
    if (expand) model.expand_experts();
    pr::Session session(model);
    std::string answer;
    for (int i = 0; i < pr::T; ++i) {
        const int id = i < 4 ? argv[2][i]-'0' : (i == 4 ? 10 : answer.back()-'0');
        if (i < 4 && !trace) {
            session.cache_token(id);
            continue;
        }
        const auto result = bypass ? session.step_without_experts(id) : session.step(id);
        if (trace) {
            std::fprintf(stderr, "%s  in='%c'  KV=%d  experts=",
                i < 5 ? "prompt" : "decode", id == 10 ? '=' : '0'+id, session.cached());
            if (bypass) std::fputs("off", stderr);
            else std::fprintf(stderr, "%d:%.3f %d:%.3f", result.experts[0],
                    result.first_weight, result.experts[1], 1-result.first_weight);
            if (i >= 4) std::fprintf(stderr, "  out=%d", result.next());
            std::fputc('\n', stderr);
        }
        if (i >= 4) {
            if (result.next() == 10) throw std::runtime_error("model emitted separator");
            answer += char('0'+result.next());
        }
    }
    std::puts(answer.c_str());
    if (demo) {
        std::puts("Press Enter to close.");
        std::getchar();
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
