#define PR_GGML_LAUNCH
#include "pr_join_kernel.cuh"
#undef PR_GGML_LAUNCH

static bool pr_join_supported(const ggml_tensor *dst) {
    const auto *x = dst->src[0];
    const auto *ticket = dst->src[1];
    const auto *ids = dst->src[2];
    const auto *scores = dst->src[5];
    const auto batch = dst->ne[1];
    const auto *host = ggml_cuda_internal_address(dst,0);
    return dst->type == GGML_TYPE_F32 && dst->ne[0] == 5120 && dst->ne[2] == 1 &&
           dst->ne[3] == 1 && batch > 0 && batch <= 8 && ggml_is_contiguous(dst) &&
           x && x->type == GGML_TYPE_F32 && x->ne[0] == 5120 && x->ne[1] == 6 &&
           x->ne[2] == batch && x->ne[3] == 1 && ggml_is_contiguous(x) &&
           ticket && ticket->type == GGML_TYPE_I32 && ggml_nelements(ticket) == 1 &&
           ids && ids->type == GGML_TYPE_I32 && ggml_nelements(ids) == 6*batch &&
           ggml_is_contiguous(ids) && dst->src[3] && dst->src[4] &&
           scores && scores->type == GGML_TYPE_F32 && scores->ne[0] == 1 &&
           scores->ne[1] == 6 && scores->ne[2] == batch && scores->ne[3] == 1 &&
           ggml_is_contiguous(scores) &&
           (!host || (uintptr_t(host)%sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host)));
}

static void pr_join_forward(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *reply = static_cast<const float *>(ggml_cuda_internal_address(dst,0));
    GGML_ASSERT(reply != nullptr);
    static thread_local bool announced = false;
    if (!announced) {
        GGML_LOG_INFO("PR_JOIN CUDA ordered top-6 active, accumulation=fma, first batch %d\n",int(dst->ne[1]));
        announced = true;
    }
    const dim3 grid(5120/128,dst->ne[1]);
    const ggml_cuda_kernel_launch_params params(grid,dim3(128),0,ctx.stream());
    ggml_cuda_kernel_launch(pr_join_kernel,params,
        static_cast<const float *>(dst->src[0]->data),
        static_cast<const int32_t *>(dst->src[1]->data),
        static_cast<const int32_t *>(dst->src[2]->data),
        reply,static_cast<const float *>(dst->src[5]->data),
        static_cast<float *>(dst->data));
}
