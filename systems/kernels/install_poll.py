"""Optional experiment on a verified live tree. Count pending host callbacks."""

import hashlib
from argparse import ArgumentParser
from pathlib import Path

HASHES = {
    "internal-ops.cuh": "a40c416a87fbfdf519dc3b63c00f97598299189a1933d40ca7d62c408d8018a2",
    "internal-ops.cu": "364be23c14c49b8ec7c26220aa19b9534de00d8f4e126138fa93c2b14249935a",
    "ggml-cuda.cu": "43625277a568adf6f6e7b8f944fdbf7a7ce284bd329daa737ccc17f7982997c0",
}

# Only one side stream publishes requests per context. The runtime publishes
# queued_ns before pending.store(). The winner of pending.exchange() consumes
# that timestamp, writes one record and acknowledges the request as usual.
# Never call a CUDA API from the runtime callback. Dump timings at teardown.
CLOCK = r"""
    struct pr_event {
        int64_t queued;
        int64_t start;
        int64_t done;
        int source;
    };
    static constexpr int pr_limit = 32768;
    static bool pr_enabled(const char *name) {
        const char *v = std::getenv(name);
        return v && v[0] == '1' && !v[1];
    }
    std::unique_ptr<pr_event[]> pr_clock{pr_enabled("PR_HOST_CLOCK") ? new pr_event[pr_limit] : nullptr};
    int pr_size = 0;
    bool pr_poll = pr_enabled("PR_GRAPH_POLL");
"""

EXECUTE = r"""
static int64_t pr_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void host_call_run(ggml_cuda_internal_async::host_request * req, int source = 0) {
    auto &as = *req->as;
    const bool timing = as.pr_clock && as.pr_size < as.pr_limit;
    const int64_t start = timing ? pr_now_ns() : 0;
    req->fn(req->user);
    if (timing) {
        as.pr_clock[as.pr_size++] = {req->pr_queued, start, pr_now_ns(), source};
    }
    req->n_served.fetch_add(1);
}

// One try between graph chunks. There is no device synchronization or
// wait for a future request. The ordinary path can win the exchange too.
void pr_cuda_host_poll(ggml_cuda_internal_async & as) {
    if (as.pending.load(std::memory_order_relaxed)) {
        if (auto *req = as.pending.exchange(nullptr)) host_call_run(req, 1);
    }
}
"""

DUMP = r"""
    for (int i = 0; i < pr_size; ++i) {
        const auto &v = pr_clock[i];
        fprintf(stderr, "PR_CLOCK %d %lld %lld %lld %d\n", i,
                (long long) v.queued, (long long) v.start, (long long) v.done, v.source);
    }
"""


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("expected a unique source anchor: " + old[:60])
    return text.replace(old, new)


def install(root):
    directory = root / "ggml/src/ggml-cuda"
    files = {}
    for name, expected in HASHES.items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"unexpected live source {name}")
        files[name] = raw.decode("utf8")
    h = files["internal-ops.cuh"]
    h = replace(h, "#include <atomic>", "#include <atomic>\n#include <cstdlib>")
    tag = "        std::atomic<int64_t> n_served{0};"
    h = replace(h, tag, tag + "\n        int64_t pr_queued = 0;")
    tag = "    ~ggml_cuda_internal_async();"
    h = replace(h, tag, CLOCK + tag)
    files["internal-ops.cuh"] = (
        h + "\nvoid pr_cuda_host_poll(ggml_cuda_internal_async & as);\n"
    )

    c = files["internal-ops.cu"]
    c = replace(
        c,
        """static void host_call_run(ggml_cuda_internal_async::host_request * req) {
    req->fn(req->user);
    req->n_served.fetch_add(1);
}""",
        EXECUTE,
    )
    tag = "    req->as->pending.store(req);"
    c = replace(
        c, tag, "    if (req->as->pr_clock) req->pr_queued = pr_now_ns();\n" + tag
    )
    c = replace(
        c,
        "\n                host_call_run(req);",
        "\n                host_call_run(req, 2);",
    )
    tag = "ggml_cuda_internal_async::~ggml_cuda_internal_async() {"
    files["internal-ops.cu"] = (
        replace(c, tag, tag + DUMP)
        + """
#ifndef GGML_CUDA_INTERNAL_CACHE_OPS
void pr_cuda_host_poll(ggml_cuda_internal_async &) {}
#endif
"""
    )

    tag = "            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));"
    files["ggml-cuda.cu"] = replace(
        files["ggml-cuda.cu"],
        tag,
        tag
        + """
            auto &side = *cuda_ctx->internal_async;
            if (side.pr_poll) pr_cuda_host_poll(side);""",
    )
    for name, text in files.items():
        (directory / name).write_bytes(text.encode("utf8"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    install(parser.parse_args().source.resolve())
