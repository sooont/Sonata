// Compiled inside ggml-cpu.cpp by install_flow.py, never loaded by the client.
#pragma once
#include "cpu_team.hpp"
#include <new>
#include <type_traits>

extern "C" {
    size_t pr_decode_bytes(void);
    bool pr_decode_begin(void *, int, float, ggml_tensor *, ggml_tensor *, ggml_tensor *);
    void pr_decode_slice(void *, int);
}

namespace pr::moe {
using DecodeTeam = CpuTeam<2>;
static_assert(std::is_trivially_destructible<DecodeTeam>::value,
              "graph workspace must be safely reusable");
} // namespace pr::moe

extern "C" size_t pr_decode_bytes(void) {
    return sizeof(pr::moe::DecodeTeam)+alignof(pr::moe::DecodeTeam)-1;
}

// Caller reserves 64-byte-aligned graph scratch. All threads agree on
// eligibility before any of them writes to the result buffer.
extern "C" bool pr_decode_begin(void *storage, int nth, float cap, ggml_tensor *gate,
                                ggml_tensor *up, ggml_tensor *down) {
    pr::moe::CpuView view{gate->src[1],gate->src[2],down,{gate->src[0],up->src[0],down->src[0]}};
    auto *team = new(storage) pr::moe::DecodeTeam(view,static_cast<int>(view.ids->ne[1]),nth,cap);
    return team->prepare();
}

extern "C" void pr_decode_slice(void *storage, int ith) {
    auto *team = static_cast<pr::moe::DecodeTeam *>(storage);
    team->clear_inactive(ith);
    team->gates();
    team->down();
}
