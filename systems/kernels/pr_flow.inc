    if (pr_flow && node->op == GGML_OP_MUL_MAT_ID && node_n+3 < cgraph->n_nodes &&
        params->wdata && params->wsize >= pr_decode_bytes()+64) {
        struct ggml_tensor * up   = cgraph->nodes[node_n+1];
        struct ggml_tensor * mid  = cgraph->nodes[node_n+2];
        struct ggml_tensor * down = cgraph->nodes[node_n+3];
        const enum ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
        const int outputs[] = { node_n+3 };
        if (ds4_compatible_pair(node,up) && ds4_can_fuse_glu(mid,down) &&
            node->ne[2] <= 2 && node->src[1]->type == GGML_TYPE_F32 &&
            mid->src[0] == node && mid->src[1] == up && down->src[2] == node->src[2] &&
            node->src[0]->data && up->src[0]->data && node->src[1]->data &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(down->src[0]) &&
            ggml_is_contiguous(node->src[1]) && node->src[2]->nb[0] == sizeof(int32_t) &&
            ggml_can_fuse_subgraph(cgraph,node_n,4,ops,outputs,1)) {
            unsigned char * ok = (unsigned char *) params->wdata;
            void * storage = (void *) (((uintptr_t) params->wdata + 127u) & ~(uintptr_t) 63u);
            if (params->ith == 0) {
                *ok = pr_decode_begin(storage,params->nth,ggml_get_op_params_f32(mid,3),node,up,down);
                if (*ok) {
                    static atomic_int logged = 0;
                    if (pr_trace || (!atomic_load_explicit(&logged,memory_order_relaxed) &&
                            !atomic_exchange_explicit(&logged,1,memory_order_relaxed))) {
                        GGML_LOG_INFO("PocketRoute: CPU flow %d tokens, %d threads\n",(int) node->ne[2],params->nth);
                    }
                }
            }
            // All input vectors are now quantized. Scratch, IDs and input
            // storage may alias later outputs under the graph allocator.
            ggml_barrier(params->threadpool);
            if (*ok) {
                pr_decode_slice(storage,params->ith);
                return 3;
            }
            // Before the fallback reuses scratch, finish reading the status.
            ggml_barrier(params->threadpool);
        }
    }
