#pragma once
#include "engine.hpp"
#include <memory>

namespace pr {
// One instance per scheduler. The current CUDA device and model must remain
// the same for its lifetime. A bit set in the mask assigns an expert to CUDA.
class CudaExperts {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    CudaExperts(const Model& model, unsigned mask);
    CudaExperts(Model&&, unsigned) = delete;
    ~CudaExperts();
    CudaExperts(const CudaExperts&) = delete;
    CudaExperts& operator=(const CudaExperts&) = delete;
    void operator()(const Model& model, const Dispatch& d, Branches& out);
};
} // namespace pr
