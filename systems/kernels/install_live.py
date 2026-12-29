"""Wire the asynchronous PocketRoute executor to the pinned MoE cache callback."""

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADERS = ["cpu_team.hpp", "fanout.hpp", "live_plan.hpp", "sample.hpp", "worker.hpp"]
CMAKE_HASH = "58a73d6cefbfe7948e463591d028fb126541a717f9a28d240c76f20353983dde"
GRAPH_HASH = "e6f979c2307b06976ace93837a4b3ff29d1f7263f1c379855a9f5b48af019671"
CUDA_HASH = "e93a6216ff59b4e19f8f11150dca94d825db804370c562b6ffde6aed26d518e6"


def install(root):
    src = root / "src"
    cpp = src / "llama-moe-cache.cpp"
    cmake = src / "CMakeLists.txt"
    manifest = json.loads((ROOT / "manifest.json").read_text())
    unit = manifest["units"]["src/llama-moe-cache.cpp"]
    graph = src / "llama-graph.cpp"
    cuda = root / "ggml/src/ggml-cuda/internal-ops.cu"
    for path, expected in (
        (cpp, unit["to_sha256"]),
        (cmake, CMAKE_HASH),
        (graph, GRAPH_HASH),
        (cuda, CUDA_HASH),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected patched base: {path}")
    if not (root / "ggml/src/ggml-cpu/pr_decode.hpp").is_file():
        raise ValueError("install the CPU flow operator first")

    code = cpp.read_text(encoding="utf8")
    edits = [
        (
            """        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }""",
            """        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        const char *join = std::getenv("PR_GRAPH_JOIN");
        if (join && !std::strcmp(join,"1")) res->op_params[GGML_INTERNAL_OP_PARAMS+2] = 0x50524a31;
        return res;
    }""",
        ),
        (
            'scores.open("/opt/engine/pref.rank");',
            """\
const char *ranks = std::getenv("PR_GRAPH_RANKS");
                scores.open(ranks && *ranks ? ranks : "/opt/engine/pref.rank");""",
        ),
        ("namespace {\n\n// ClassLRU", '#include "pr_live.hpp"\n\nnamespace {\n\n// ClassLRU'),
        (
            "        struct part {\n            impl * cache",
            """\
        pr::moe::LiveGraph live;
        struct part {
            int layer = -1;
            impl * cache""",
        ),
        (
            "        res->cache    = this;",
            "        res->layer    = il;\n        res->cache    = this;",
        ),
        (
            "        if (count == 0) {\n            return;",
            """\
        if (count == 0) {
            hp.live.all_resident(p.n_ids);
            return;""",
        ),
        (
            "        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {",
            """\
        if (hp.live.compute(hp.backend.get(), p.graph, p.layer, p.n_ids, count, n_threads,
                            host_ids, (float *) (hp.base + hp.off_result))) {
            return;
        }
        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {""",
        ),
    ]
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError("invalid source anchor " + old)
        code = code.replace(old, new)
    build = (
        cmake.read_text(encoding="utf8")
        + """
# PocketRoute uses the same CPU row kernel as the baseline flow operator.
target_link_libraries(llama PRIVATE ggml-cpu)
if (GGML_NATIVE)
    set_property(SOURCE llama-moe-cache.cpp APPEND PROPERTY COMPILE_OPTIONS -march=native)
endif()
"""
    )
    graph_code = graph.read_text(encoding="utf8")
    anchor = "    // an expert output can be scaled by a norm weight"
    if graph_code.count(anchor) != 1:
        raise ValueError("missing FFN weight join")
    graph_code = graph_code.replace(
        anchor, (ROOT / "pr_join.inc").read_text(encoding="utf8") + "\n" + anchor
    )
    cuda_code = cuda.read_text(encoding="utf8")
    anchor = "// true if the node takes the result of an open host call"
    entry = '    { "ggml_internal_host_add",'
    if cuda_code.count(anchor) != 1 or cuda_code.count(entry) != 1:
        raise ValueError("missing CUDA host add")
    cuda_code = cuda_code.replace(anchor, '#include "pr_join.cuh"\n\n' + anchor)
    cuda_code = cuda_code.replace(
        entry, '    { "ggml_internal_pr_join", pr_join_supported, pr_join_forward },\n' + entry
    )
    device_headers = [ROOT / "pr_join.cuh", ROOT / "pr_join_kernel.cuh"]
    if any((cuda.parent / p.name).exists() or not p.is_file() for p in device_headers):
        raise ValueError("incomplete CUDA headers or destination already populated")
    headers = [ROOT.parent / "moe" / name for name in HEADERS] + [ROOT / "pr_live.hpp"]
    if any((src / p.name).exists() or not p.is_file() for p in headers):
        raise ValueError("incomplete headers or destination already populated")
    for h in headers:
        (src / h.name).write_bytes(h.read_bytes())
    for h in device_headers:
        (cuda.parent / h.name).write_bytes(h.read_bytes())
    cuda.write_bytes(cuda_code.encode("utf8"))
    graph.write_bytes(graph_code.encode("utf8"))
    cpp.write_bytes(code.encode("utf8"))
    cmake.write_bytes(build.encode("utf8"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    install(parser.parse_args().source.resolve())
