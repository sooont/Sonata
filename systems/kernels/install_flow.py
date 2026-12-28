"""Add the optional PocketRoute decode operator to a verified, patched source tree."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HOST = Path("ggml/src/ggml-cpu")
ABI = """\
// PocketRoute CPU decode. Eligibility is checked once per contiguous chain.
extern size_t pr_decode_bytes(void);
extern bool pr_decode_begin(void *, int, float, struct ggml_tensor *, struct ggml_tensor *, struct ggml_tensor *);
extern void pr_decode_slice(void *, int);
static bool pr_flow = false;
static bool pr_trace = false;

"""


def replace(text, start, new):
    if text.count(start) != 1:
        raise ValueError(f"expected one occurrence of {start!r}")
    return text.replace(start, new)


def add_socket_copy(code):
    """Reuse the verified host buffer allocation, copy validation and ownership."""
    # The original DS4_LOCAL experiment stripes each expert across two CPUs.
    # PR_COPY_CPUS requests a private first-touch copy on one socket instead.
    code = replace(code, '    if (!enable || std::string(enable)!="1") return;\n    if (!binding)',
        """    const char * picks=std::getenv("PR_COPY_CPUS");
    const bool one_node=picks && *picks;
    if (one_node) {
        if (enable && std::string(enable)=="1")
            throw std::runtime_error("choose one copy policy");
        binding=picks;
    } else if (!enable || std::string(enable)!="1") return;
    if (!binding)""")
    code = replace(code, "id/96!=1-int(cores.size()%2)",
        "(one_node ? (!cores.empty() && id/96!=cores.front()/96) : id/96!=1-int(cores.size()%2))")
    code = replace(code, 'throw std::runtime_error("DS4_LOCAL requires alternating sockets 1,0");',
        'throw std::runtime_error(one_node ? "PR_COPY_CPUS needs one socket" : "expected sockets 1,0");')
    code = replace(code, "    if (cores.size()<2 || (cores.size()%2)!=0 || sysconf(_SC_PAGESIZE)!=4096)",
        """    if (one_node) {
        if (!parse.eof() || cores.empty()) throw std::runtime_error("invalid PR_COPY_CPUS");
        for (int cpu:cores) {
            auto path=std::string("/sys/devices/system/cpu/cpu")+std::to_string(cpu)+
                      "/node"+std::to_string(cpu/96);
            if (access(path.c_str(),F_OK)) throw std::runtime_error("check CPU to node mapping");
        }
    }
    if ((!one_node && (cores.size()<2 || (cores.size()%2)!=0)) || sysconf(_SC_PAGESIZE)!=4096)""")
    code = replace(code, "total>104ULL*1024*1024*1024", "total>(one_node?128ULL:104ULL)*1024*1024*1024")
    code = replace(code, """            const size_t bytes=a.w->nb[2]/2;
            for (int e=i/2;e<384;e+=threads/2) {
                const size_t off=(2*e+(i&1))*bytes;""",
        """            const int pieces=one_node?1:2;
            const size_t bytes=a.w->nb[2]/pieces;
            for (int e=i/pieces;e<384;e+=threads/pieces) {
                const size_t off=(pieces*e+(i%pieces))*bytes;""")
    code = replace(code, 'LLAMA_LOG_INFO("DS4_LOCAL: %zu tensors,', 'LLAMA_LOG_INFO("%s: %zu tensors,')
    return replace(code, 'jobs.size(),total,(long long)(ggml_time_us()-begin));',
                   'one_node?"PR_COPY_CPUS":"DS4_LOCAL",jobs.size(),total,(long long)(ggml_time_us()-begin));')


def install(src):
    manifest = json.loads((ROOT/"manifest.json").read_text())
    base = src/HOST
    # The row kernel and shape predicates are supplied by the fixed baseline.
    for relative, meta in manifest["units"].items():
        if hashlib.sha256((src/relative).read_bytes()).hexdigest() != meta["to_sha256"]:
            raise ValueError(f"unexpected patched base: {relative}")
    model = src/'src/llama-model.cpp'
    model_code = add_socket_copy(model.read_text(encoding='utf8'))
    cpp = base/"ggml-cpu.cpp"
    c = base/"ggml-cpu.c"
    content = cpp.read_text(encoding="utf8")
    if '#include "pr_decode.hpp"' in content:
        raise ValueError("already enabled")
    additions = [(ROOT/"pr_decode.hpp", base/"pr_decode.hpp"),
                 (ROOT.parent/"moe/cpu_team.hpp", base/"cpu_team.hpp")]
    if any(p.exists() for _, p in additions):
        raise ValueError("use a fresh verified source tree")
    text = c.read_text(encoding="utf8")
    anchor = "struct ggml_cplan ggml_graph_plan("
    text = replace(text, anchor, ABI+anchor)
    anchor = "                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;"
    text = replace(text, anchor, anchor+"""
                        if (pr_flow && n_as == 384 && ids->ne[0] == 6 && ids->ne[1] <= 2) {
                            cur = MAX(cur,pr_decode_bytes()+64);
                        }""")
    anchor = "    if (ds4_act && node->op==GGML_OP_GLU"
    text = replace(text, anchor, (ROOT/"pr_flow.inc").read_text(encoding="utf8")+"\n"+anchor)
    anchor = '            const char * opt = getenv("DS4_ACT");'
    text = replace(text, anchor, """\
            const char * flow = getenv("PR_HOST_FLOW");
            pr_trace = flow && strcmp(flow, "trace") == 0;
            pr_flow = pr_trace || (flow && strcmp(flow, "1") == 0);
""" + anchor)
    for orig, dest in additions:
        dest.write_bytes(orig.read_bytes())
    cpp.write_bytes(('#include "pr_decode.hpp"\n' + content).encode("utf8"))
    c.write_bytes(text.encode("utf8"))
    model.write_bytes(model_code.encode("utf8"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    install(parser.parse_args().source.resolve())
