#include "pocketroute.hpp"
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) try {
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
    bool trace = argc == 4 && std::strcmp(argv[3], "--trace") == 0;
    if ((argc != 3 && !trace) || std::strlen(argv[2]) != 5 ||
        argv[2][4] != '=' || std::strspn(argv[2], "0123456789") != 4) {
        std::fprintf(stderr, "Usage: pocketroute models/reverse.pr 3702= [--trace]\n");
        return 2;
    }
    const auto model = pr::Model::load(argv[1]);
    pr::Session session(model);
    std::string answer;
    for (int i = 0; i < pr::T; ++i) {
        const int id = i < 4 ? argv[2][i]-'0' : (i == 4 ? 10 : answer.back()-'0');
        const auto result = session.step(id);
        if (trace) {
            std::fprintf(stderr, "%s  in='%c'  KV=%d  experts=%d:%.3f %d:%.3f",
                i < 5 ? "prompt" : "decode", id == 10 ? '=' : '0'+id, session.cached(),
                result.experts[0], result.first_weight, result.experts[1], 1-result.first_weight);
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
