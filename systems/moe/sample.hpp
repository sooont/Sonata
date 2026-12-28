#pragma once
// Local, little-endian capture format. Never send PRL files to the server
// or publish them as measurement data. They contain model activations.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <array>
#include <sstream>
#include <string>
#include <vector>

namespace pr::moe {
inline void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

template<class T> inline std::vector<T> read_values(std::istream &in, std::size_t n) {
    std::vector<T> result(n);
    in.read(reinterpret_cast<char *>(result.data()), n * sizeof(T));
    check(bool(in), "truncated capture");
    return result;
}

inline double relative_l2(const std::vector<float> &out, const std::vector<float> &ref) {
    check(out.size() == ref.size(), "wrong result size");
    double energy = 0, delta = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double v = ref[i], e = double(out[i]) - v;
        energy += v * v;
        delta += e * e;
    }
    check(energy > 0 && std::isfinite(energy) && std::isfinite(delta), "unstable result");
    return std::sqrt(delta / energy);
}

struct Sample {
    int layer, batch, dim, k;
    float clamp;
    std::vector<float> x, scores, branches, expected;
    std::vector<int32_t> ids, unique;

    int rows() const { return batch * k; }
    int index(int32_t id) const {
        const auto it = std::find(unique.begin(), unique.end(), id);
        check(it != unique.end(), "unknown expert");
        return int(it - unique.begin());
    }
    // Each line lists the resident expert IDs for one layer, in sequence.
    // This is a placement policy only. It never changes token routing scores.
    int apply_placement(const std::string &file) {
        std::ifstream input(file);
        std::string line;
        for (int l = 0; l <= layer; ++l)
            check(bool(std::getline(input,line)), "missing layer in placement file");
        std::istringstream row(line);
        std::array<bool,384> resident{};
        int id;
        while (row >> std::ws && !row.eof()) {
            check(bool(row >> id) && id >= 0 && id < 384 && !resident[id],
                  "invalid resident expert ID");
            resident[id] = true;
        }
        const auto split = std::stable_partition(unique.begin(),unique.end(),
            [&](int x) { return resident[x]; });
        return int(unique.end() - split);
    }
    explicit Sample(const std::string &name) {
        std::ifstream in(name, std::ios::binary);
        check(bool(in), "missing input capture");
        auto header = read_values<int32_t>(in, 5);
        check(header[0] == 0x314c5250, "expected PRL1 on little-endian CPU");
        layer = header[1]; batch = header[2]; dim = header[3]; k = header[4];
        clamp = read_values<float>(in, 1)[0];
        check(layer >= 0 && layer <= 512 && batch > 0 && batch <= 8 &&
              dim == 5120 && k == 6 && std::isfinite(clamp) && clamp >= 0,
              "expected a DeepSeek V4.1 Flash FFN capture");
        x = read_values<float>(in, batch * dim);
        ids = read_values<int32_t>(in, rows());
        scores = read_values<float>(in, rows());
        branches = read_values<float>(in, rows() * dim);
        expected = read_values<float>(in, x.size());
        check(in.peek() == std::char_traits<char>::eof(), "trailing capture data");
        std::vector<float> sum(x.size());
        // Visit rank 0 in each sequence, then rank 1, etc. A placement
        // assigns an expert ID consistently, even if several tokens use it.
        for (int j = 0; j < k; ++j) {
            for (int t = 0; t < batch; ++t) {
                const int row = t * k + j;
                const auto id = ids[row];
                check(id >= 0 && id < 384 && std::isfinite(scores[row]), "invalid route");
                check(std::find(ids.begin()+t*k,ids.begin()+row,id) == ids.begin()+row,
                      "duplicate expert for one token");
                if (std::find(unique.begin(), unique.end(), id) == unique.end()) unique.push_back(id);
                for (int i = 0; i < dim; ++i)
                    sum[t * dim + i] += scores[row] * branches[row * dim + i];
            }
        }
        check(std::all_of(x.begin(), x.end(), [](float v) {return std::isfinite(v);}) &&
              relative_l2(sum, expected) < 1e-5, "inconsistent capture");
    }
};

struct Partition {
    std::vector<int32_t> cpu, gpu, offsets;
    std::vector<int> host_rows;
    int count;
    bool packed;

    Partition(const Sample &s, int host_count, bool compact)
        : cpu(s.rows(), -1), gpu(s.rows(), -1), offsets(s.rows(), -1),
          count(host_count), packed(compact) {
        check(count >= 0 && count <= int(s.unique.size()), "invalid placement");
        for (int r = 0; r < s.rows(); ++r) {
            const int idx = s.index(s.ids[r]);
            if (idx < int(s.unique.size()) - count) {
                gpu[r] = idx;
            } else {
                cpu[r] = s.ids[r];
                offsets[r] = packed ? int(host_rows.size()) : r;
                host_rows.push_back(r);
            }
        }
    }
    bool on_host() const { return !host_rows.empty(); }
    bool on_gpu() const { return host_rows.size() != gpu.size(); }
    int replies() const {
        if (!on_host()) return 0;
        return int(packed ? host_rows.size() : cpu.size());
    }
};
} // namespace pr::moe
