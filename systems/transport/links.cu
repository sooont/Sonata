#include "measure.hpp"
#include <cuda_runtime.h>

using namespace prbench;
static void cuda_ok(cudaError_t s,const char* what) {
    if(s!=cudaSuccess){
        std::fprintf(stderr,"%s failed: %s\n",what,cudaGetErrorString(s));std::exit(3);
    }
}
#define CUDA_OK(e) cuda_ok((e),#e)
static std::string gpu_name(int g){return "gpu"+std::to_string(g);}

struct Pinned:Host {
    Pinned(int cpu): Host(cpu,max_bytes) {
        CUDA_OK(cudaHostRegister(ptr,size,cudaHostRegisterPortable));
        verify();
    }
    ~Pinned() {
        CUDA_OK(cudaHostUnregister(ptr));
        verify();
    }
};
struct Gpu {
    int id;
    cudaStream_t stream{};
    Bytes* ptr{};
    explicit Gpu(int dev):id(dev) {
        CUDA_OK(cudaSetDevice(id));
        CUDA_OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CUDA_OK(cudaMalloc(&ptr,max_bytes));
    }
    Gpu(const Gpu&)=delete;
    Gpu& operator=(const Gpu&)=delete;
    ~Gpu(){
        CUDA_OK(cudaSetDevice(id));
        CUDA_OK(cudaFree(ptr));
        CUDA_OK(cudaStreamDestroy(stream));
    }
    void wait(){ CUDA_OK(cudaStreamSynchronize(stream)); }
    void upload(const Bytes* data, std::size_t n) {
        CUDA_OK(cudaMemcpyAsync(ptr,data,n,cudaMemcpyHostToDevice,stream));wait();
    }
    void download(Bytes* data, std::size_t n) {
        CUDA_OK(cudaMemcpyAsync(data,ptr,n,cudaMemcpyDeviceToHost,stream));wait();
    }
    void peer(Gpu& other) {
        int ok=0;
        CUDA_OK(cudaDeviceCanAccessPeer(&ok,id,other.id));
        must(ok,"peer access unavailable, cannot label a staged copy as direct");
        CUDA_OK(cudaSetDevice(id));
        CUDA_OK(cudaDeviceEnablePeerAccess(other.id,0));
    }
    void clear(std::size_t n){
        CUDA_OK(cudaMemsetAsync(ptr,0,n,stream));wait();
    }
};

static void host_links(int cpu,int dev,int round) {
    pin(cpu);
    const auto name=cpu_name(cpu),card=gpu_name(dev);
    int node=get_node(cpu);
    Gpu g(dev);
    Pinned input(cpu),output(cpu);
    pattern(input);
    for(auto n:sizes(round)) {
        auto up=[&](){
            g.clear(n);
            auto samples=measure(reps(n),[&](int){g.upload(input.ptr,n);});
            g.download(output.ptr,n);
            must(!std::memcmp(input.ptr,output.ptr,n),"H2D verification");
            report(round,"h2d",name,card,node,n,0,samples);
        };
        auto down=[&](){
            g.upload(input.ptr,n);
            std::memset(output.ptr,0,n);
            auto samples=measure(reps(n),[&](int){g.download(output.ptr,n);});
            must(!std::memcmp(input.ptr,output.ptr,n),"D2H verification");
            report(round,"d2h",card,name,node,n,0,samples);
        };
        if(round%2){down();up();} else {up();down();}
    }
    // Two blocking transfers. CPU computation is deliberately excluded.
    // Include the 48-byte map for six routed positions per token.
    constexpr std::size_t activation=2*5120*4+2*6*4;
    for(int rows:{1,2,4,6,8,12}) {
        std::size_t reply=rows*5120*4;
        g.upload(input.ptr,max_bytes);
        std::memset(output.ptr,0,activation);
        auto samples=measure(201,[&](int){
            g.download(output.ptr,activation);
            g.upload(input.ptr,reply);
        });
        must(!std::memcmp(input.ptr,output.ptr,activation),"request verification");
        g.download(output.ptr,reply);
        must(!std::memcmp(input.ptr,output.ptr,reply),"reply verification");
        report(round,"request_reply",card,name,node,activation,reply,samples);
    }
}

static void peer_links(int cpu,int dev,int other,int round,bool stage) {
    must(dev!=other,"choose two different GPU IDs");
    pin(cpu);
    const int node=get_node(cpu);
    const auto a=gpu_name(dev), b=gpu_name(other);
    Gpu src(dev),dst(other);
    if (!stage) {src.peer(dst);dst.peer(src);}
    Pinned input(cpu),output(cpu),tmp(cpu);
    pattern(input);
    CUDA_OK(cudaSetDevice(dev));
    src.upload(input.ptr,max_bytes);
    for(auto n:sizes(round)) {
        CUDA_OK(cudaSetDevice(other));
        dst.clear(n);
        CUDA_OK(cudaSetDevice(dev));
        auto samples=measure(reps(n),[&](int){
            if(stage) {
                src.download(tmp.ptr,n);
                CUDA_OK(cudaSetDevice(other));
                dst.upload(tmp.ptr,n);
                CUDA_OK(cudaSetDevice(dev));
            }else{
                CUDA_OK(cudaMemcpyPeerAsync(dst.ptr,dst.id,src.ptr,src.id,n,src.stream));
                src.wait();
            }
        });
        CUDA_OK(cudaSetDevice(other));
        std::memset(output.ptr,0,n);
        dst.download(output.ptr,n);
        must(!std::memcmp(input.ptr,output.ptr,n),"GPU payload verification");
        report(round,stage?"staged":"p2p",a,b,node,n,0,samples);
    }
}
int main(int argc,char** argv) {
    must(argc==5 || argc==6,"usage: pr_links h2d|p2p|staged host_cpu gpu round [peer_gpu]");
    const int cpu=number(argv[2]),dev=number(argv[3]),r=number(argv[4]);
    const std::string mode=argv[1];
    heading();
    if(mode=="h2d" && argc==5)host_links(cpu,dev,r);
    else if((mode=="p2p"||mode=="staged")&&argc==6)peer_links(cpu,dev,number(argv[5]),r,mode=="staged");
    else must(false,"mode or argument count");
}
