    // Combine the mapped host reply, router scores and ordered top-6 sum.
    // The host ticket and its input tensors stay live through the new node.
    // The marker is written only by our pinned build_host_add.
    if (experts->op == GGML_OP_CUSTOM && experts->op_params[GGML_INTERNAL_OP_PARAMS+2] == 0x50524a31 &&
        !weight_before_ffn && !down_exps_b && !post_exp_norm && n_embd == 5120 &&
        n_expert_used == 6 && hparams.n_expert_used(il) == 6 && n_tokens >= 1 && n_tokens <= 8) {
        ggml_backend_t gpu = ggml_backend_sched_get_tensor_backend(sched,experts);
        ggml_tensor *args[] = {experts->src[0],experts->src[1],experts->src[2],
                               experts->src[3],experts->src[4],weights};
        auto *joined = ggml_custom_4d(ctx0,GGML_TYPE_F32,n_embd,n_tokens,1,1,args,6,nullptr,1,
                                      const_cast<char *>("ggml_internal_pr_join"));
        std::memcpy(&joined->op_params[GGML_INTERNAL_OP_PARAMS],
                    &experts->op_params[GGML_INTERNAL_OP_PARAMS],sizeof(int64_t));
        if (gpu && ggml_backend_supports_op(gpu,joined)) {
            ggml_backend_sched_set_tensor_backend(sched,joined,gpu);
            ggml_build_forward_expand(gf,joined);
            cb(joined,"ffn_moe_out",il);
            return joined;
        }
    }
