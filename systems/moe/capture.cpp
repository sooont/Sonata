// Capture a routed FFN or measure teacher-forced CPU or hybrid decode. No sampling.
#include "pair_start.hpp"
#include <cstdio>
#include <iomanip>
#include <llama.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef PR_HAVE_NVTX
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#endif
#include <ggml.h>
#include <algorithm>
#include <cmath>
#include <charconv>
#include <array>
#include <stdexcept>
#include <sstream>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace {
void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class T> void get(const ggml_tensor* t,std::vector<T>& out) {
    require(t->nb[0]==sizeof(T) && ggml_nelements(t)>0 && ggml_nelements(t)<10000000,
            "unexpected tensor strides or size");
    out.resize(ggml_nelements(t));
    std::size_t idx=0;
    for (int i3=0;i3<t->ne[3];++i3)
        for (int i2=0;i2<t->ne[2];++i2)
            for (int i1=0;i1<t->ne[1];++i1) {
                const std::size_t off=t->nb[1]*i1+t->nb[2]*i2+t->nb[3]*i3;
                ggml_backend_tensor_get(t,out.data()+idx,off,t->ne[0]*sizeof(T));
                idx+=t->ne[0];
            }
}
template<class T> void write(std::ostream& f,const std::vector<T>& data) {
    f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
}
struct Sample {
    int layer;
    int width;
    std::string suffix;
    std::vector<float> x,p,branches,expected;
    std::vector<int32_t> ids;
    float limit=0;
    bool failed=false,verbose=true;
    Sample(int l,int n):layer(l),width(n),suffix("-"+std::to_string(l)) {}

    bool callback(ggml_tensor* t,bool ask) {
        const std::string name=t->name;
        if (name.size()<=suffix.size() || name.substr(name.size()-suffix.size())!=suffix) return false;
        const std::string k=name.substr(0,name.size()-suffix.size());
        if (k!="ffn_norm" && k.rfind("ffn_moe_",0)!=0) return false;
        if (ask) {
            if (verbose) std::cerr<<k<<" "<<ggml_type_name(t->type)<<" "<<ggml_op_name(t->op)
                                  <<" "<<t->ne[0]<<" "<<t->ne[1]<<" "<<t->ne[2]<<"\n";
            if (k=="ffn_moe_swiglu_limited") {
                require(t->op==GGML_OP_GLU && ggml_get_glu_op(t)==GGML_GLU_OP_SWIGLU_CLAMP,
                        "unsupported gated activation");
                std::memcpy(&limit,t->op_params+3,sizeof(limit));
                // Metadata is available now. Asking for its data here
                // would split gate/up and down into different subgraphs.
                return false;
            }
            return k=="ffn_norm" || k=="ffn_moe_topk" || k=="ffn_moe_weights" ||
                   k=="ffn_moe_weights_norm" || k=="ffn_moe_weights_scaled" ||
                   k=="ffn_moe_down" || k=="ffn_moe_out";
        }
        if (k=="ffn_moe_topk") {
            require(t->type==GGML_TYPE_I32,"expected I32 indices");
            get(t,ids);
        } else {
            require(t->type==GGML_TYPE_F32,"expected FP32 tensor");
            if (k=="ffn_norm") get(t,x);
            if (k.rfind("ffn_moe_weights",0)==0) get(t,p);
            if (k=="ffn_moe_down") get(t,branches);
            if (k=="ffn_moe_out") get(t,expected);
        }
        return true;
    }
    void save(const std::string& file) const {
        const int n=width;
        const int dim=int(x.size())/width, k=int(ids.size())/width;
        require(!failed && k>0 && k<=64 && dim>0 && x.size()==std::size_t(n*dim) &&
            expected.size()==x.size() && ids.size()==std::size_t(n*k) &&
            p.size()==ids.size() && branches.size()==std::size_t(n*k*dim),"capture incomplete");
        double delta=0, ref=0;
        for(int b=0;b<n;++b) for(int c=0;c<dim;++c) {
            double v=0;
            for(int j=b*k;j<b*k+k;++j) v+=double(p[j])*branches[j*dim+c];
            const double exact=expected[b*dim+c];
            delta+=(v-exact)*(v-exact);ref+=exact*exact;
        }
        require(ref>0 && std::sqrt(delta/ref)<1e-5,"router weights cannot reproduce layer output");
        std::ostringstream f(std::ios::out|std::ios::binary);
        f.write("PRL1",4);
        const int32_t header[]={layer,n,dim,k};
        f.write(reinterpret_cast<const char*>(header),sizeof(header));
        f.write(reinterpret_cast<const char*>(&limit),sizeof(limit));
        write(f,x);write(f,ids);write(f,p);write(f,branches);write(f,expected);
        require(f.good(),"capture serialization failed");
        const std::string bytes=f.str();
        const int fd=::open(file.c_str(),O_CREAT|O_WRONLY|O_EXCL,0600);
        require(fd>=0,"use a new output file in a writable directory");
        std::size_t done=0;
        while (done<bytes.size()) {
            const auto m=::write(fd,bytes.data()+done,bytes.size()-done);
            if (m<0 && errno==EINTR) continue;
            if (m<=0) break;
            done+=std::size_t(m);
        }
        require(::close(fd)==0 && done==bytes.size(),"write failed");
        std::cout<<"captured layer="<<layer<<" width="<<n<<" dim="<<dim<<" k="<<k
                 <<" clamp="<<limit<<" reduction_relative_l2="<<std::sqrt(delta/ref)<<"\n";
    }
};

struct Capture {
    bool active=true;
    std::array<std::unique_ptr<Sample>,40> layers;
    Capture(int layer, int n) {
        for (int i=0;i<int(layers.size());++i) {
            if (layer<0 || i==layer) {
                layers[i]=std::make_unique<Sample>(i,n);
                layers[i]->verbose=(layer>=0);
            }
        }
    }
    static bool dispatch(ggml_tensor *t, bool ask, void *data) noexcept {
        auto &self=*static_cast<Capture*>(data);
        if (!self.active) return !ask;
        const auto *suffix=std::strrchr(t->name,'-');
        if (!suffix) return false;
        const auto *end=t->name+std::strlen(t->name);
        int idx=-1;
        auto parse=std::from_chars(suffix+1,end,idx);
        if (parse.ec!=std::errc() || parse.ptr!=end || idx<0 ||
            idx>=int(self.layers.size()) || !self.layers[idx]) return false;
        auto &s=*self.layers[idx];
        try {return s.callback(t,ask);}
        catch(const std::exception &e) {
            std::cerr<<"layer "<<idx<<" "<<e.what()<<"\n";
            s.failed=true;return false;
        }
    }
    void save(const std::filesystem::path &dst, bool all) const {
        if (all) require(std::filesystem::create_directory(dst),"use a fresh output directory");
        for (const auto &s:layers) {
            if (!s) continue;
            try {
                s->save(all ? dst/("layer-"+std::to_string(s->layer)+".prl") : dst);
            } catch (const std::exception &e) {
                std::cerr<<"layer "<<s->layer<<" x="<<s->x.size()<<" ids="<<s->ids.size()
                         <<" p="<<s->p.size()<<" branches="<<s->branches.size()
                         <<" out="<<s->expected.size()<<"\n";
                throw;
            }
        }
    }
};
}
int main(int argc,char** argv) try {
    require(argc>=6,"usage: pr_capture output.prl|directory|output.logits layer|all|steps=N|hybrid=N batch threads [--prefixes lines.txt] MODEL.gguf [shards...]");
    const std::string selection=argv[2];
    const bool all=selection=="all";
    const bool hybrid=selection.rfind("hybrid=",0)==0;
    const bool stepping=hybrid || selection.rfind("steps=",0)==0;
    auto number=[](const std::string &s) {
        int value=0;
        auto r=std::from_chars(s.data(),s.data()+s.size(),value);
        require(r.ec==std::errc() && r.ptr==s.data()+s.size(),"invalid integer");
        return value;
    };
    const int steps=stepping?number(selection.substr(hybrid ? 7 : 6)):1;
    require(steps>=1 && steps<=512,"expected 1..512 steps");
    const int layer=all?-1:stepping?0:number(selection),n=number(argv[3]),nth=number(argv[4]);
    require((all || (layer>=0 && layer<40)) && n>0 && n<=8 && nth>0 && nth<=192,"invalid parameters");
    umask(0077);
    Capture sample(layer,n);
    llama_backend_init();
    llama_model_params mp=llama_model_default_params();
    ggml_backend_dev_t devices[]={nullptr,nullptr};
    mp.devices=devices;mp.n_gpu_layers=0;mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    llama_model_tensor_buft_override overrides[] = {
        {R"(blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight)",ggml_backend_cpu_buffer_type()},
        {nullptr,nullptr}
    };
    if (hybrid) {
        devices[0]=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        require(n<=2 && devices[0],
                "hybrid control requires a GPU and one or two input sequences");
        mp.n_gpu_layers=41;
        mp.split_mode=LLAMA_SPLIT_MODE_LAYER;
        mp.tensor_buft_overrides=overrides;
    }
    const bool prefixed=std::string(argv[5])=="--prefixes";
    require(!prefixed || argc>=8,"prefix file and weights required");
    require(!stepping || prefixed,"teacher-forced steps require --prefixes");
    pr::moe::PairStart pair;
    std::vector<const char*> paths(argv+(prefixed?7:5),argv+argc);
    using M=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
    using C=std::unique_ptr<llama_context,decltype(&llama_free)>;
    using B=std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)>;
    M model(llama_model_load_from_splits(paths.data(),paths.size(),mp),llama_model_free);
    require(bool(model),"model load failed");
    auto cp=llama_context_default_params();
    cp.n_ctx=1024*n;cp.n_seq_max=n;cp.n_batch=64;cp.n_ubatch=64;
    cp.n_threads=cp.n_threads_batch=nth;
    cp.offload_kqv=false;cp.op_offload=false;cp.kv_unified=true;
    if (hybrid) {
        cp.n_ctx=262144*n;cp.n_batch=256;cp.n_ubatch=128;
        cp.offload_kqv=true;cp.kv_unified=false;
        // Match llama-server. The low-level C API defaults to full-size
        // storage even for the sliding-window part of this model.
        cp.swa_full=false;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.moe_cache_size=std::size_t(34700)<<20;cp.moe_cache_cpu_share=1.0f;
    }
    if (!stepping) {
        cp.cb_eval=Capture::dispatch;cp.cb_eval_user_data=&sample;
    }
    C ctx(llama_init_from_model(model.get(),cp),llama_free);
    require(bool(ctx),"context init failed");
    B batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    require(bool(batch),"batch allocation failed");
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    require(vocab>128,"expected a text model");
    std::vector<std::vector<llama_token>> tokens(n);
    for(int i=0;i<n;++i) tokens[i].push_back(100+(1837*i+43)%(vocab-100));
    const auto *trace_mode=std::getenv("PR_CUDA_TRACE");
    const bool trace=hybrid && trace_mode && !std::strcmp(trace_mode,"1");
#ifdef PR_HAVE_NVTX
    if (trace) {
        require(cudaProfilerStart()==cudaSuccess,"cannot start CUDA capture");
        nvtxRangePushA("PocketRoute.input");
    }
#else
    require(!trace,"rebuild with NVTX 3 headers for PR_CUDA_TRACE");
#endif
    if (prefixed) {
        std::ifstream file(argv[6]);
        std::string line;
        sample.active=false;
        for (int i=0;i<n;++i) {
            require(bool(std::getline(file,line)) && !line.empty() && line.size()<=16384,
                    "one short line per sequence is required");
            if (line.back()=='\r') line.pop_back();
            auto &seq=tokens[i];
            seq.resize(1024);
            const auto len=llama_tokenize(llama_model_get_vocab(model.get()),line.data(),
                                    int(line.size()),seq.data(),int(seq.size()),true,false);
            require(len>=2 && len<=1024,"expected 2..1024 tokens per sequence");
            require(len>steps,"sequence too short for requested teacher-forced steps");
            seq.resize(len);
            for (int start=0;start<len-steps;start+=64) {
                llama_batch_ext_clear(batch.get());
                const int end=std::min(len-steps,start+64);
                for (int pos=start;pos<end;++pos) {
                    int idx=llama_batch_ext_add_token(batch.get(),i,seq[pos]);
                    require(idx>=0 && llama_batch_ext_set_pos(batch.get(),idx,&pos) &&
                            llama_batch_ext_set_output_logits(batch.get(),idx,pos==end-1),
                            "prefix input");
                }
                require(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,
                        "prefix forward failed");
                llama_synchronize(ctx.get());
            }
        }
        llama_batch_ext_clear(batch.get());
        sample.active=true;
    }
    using File=std::unique_ptr<std::FILE,decltype(&std::fclose)>;
#ifdef PR_HAVE_NVTX
    if (trace) nvtxRangePop();
#endif
    File logits(nullptr,std::fclose);
    if (stepping) {
        logits.reset(std::fopen(argv[1],"wbx"));
        require(bool(logits),"use a fresh logits file in a private directory");
        std::cout<<"iteration,batch,threads,start_ns,total_us\n"<<std::setprecision(12);
    }
    for (int j=0;j<steps;++j) {
        llama_batch_ext_clear(batch.get());
        for (int i=0;i<n;++i) {
            int pos=int(tokens[i].size())-steps+j;
            const auto idx=llama_batch_ext_add_token(batch.get(),i,tokens[i][pos]);
            require(idx>=0 && llama_batch_ext_set_pos(batch.get(),idx,&pos) &&
                    llama_batch_ext_set_output_logits(batch.get(),idx,true),"batch input");
        }
        if (stepping) pair.wait();
#ifdef PR_HAVE_NVTX
        if (trace) nvtxRangePushA("PocketRoute.step");
#endif
        const auto start=pr::moe::Clock::now();
        require(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"forward failed");
        llama_synchronize(ctx.get());
        const auto end=pr::moe::Clock::now();
#ifdef PR_HAVE_NVTX
        if (trace) nvtxRangePop();
#endif
        if (stepping) {
            // No logging or file I/O in the timer. Compare all logits outside this process.
            for (int i=0;i<n;++i) {
                const float *row=llama_get_logits_ith(ctx.get(),i);
                require(row && std::all_of(row,row+vocab,[](float f){return std::isfinite(f);}),
                        "missing or non-finite logits");
                require(std::fwrite(row,sizeof(float),vocab,logits.get())==std::size_t(vocab),
                        "cannot store logits");
            }
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch());
            std::cout<<j<<','<<n<<','<<nth<<','<<ns.count()<<','<<pr::moe::micros(start,end)<<"\n";
        }
    }
#ifdef PR_HAVE_NVTX
    if (trace) require(cudaProfilerStop()==cudaSuccess,"cannot stop CUDA capture");
#endif
    if (stepping) require(std::fclose(logits.release())==0,"error closing logits file");
    else sample.save(argv[1],all);
    batch.reset();ctx.reset();model.reset();llama_backend_free();
} catch(const std::exception& err) {
    std::cerr<<"pr_capture: "<<err.what()<<"\n";return 1;
}
