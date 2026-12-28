#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pr {
constexpr int D = 32, H = 48, E = 4, V = 11, T = 8;
template <int N> using Vec = std::array<float, N>;
using Hidden = Vec<D>;

template <int Rows, int Cols>
struct Matrix {
    std::array<Vec<Cols>, Rows> rows{};

    // First optimization exercise: change just this scalar kernel.
    Vec<Rows> operator()(const Vec<Cols>& x) const {
        Vec<Rows> y{};
        for (int r = 0; r < Rows; ++r)
            for (int c = 0; c < Cols; ++c)
                y[r] += rows[r][c] * x[c];
        return y;
    }
};

// Scales in PRC1 are finite, nonnegative IEEE binary16 values.
inline float scale16(uint16_t bits) {
    const int exp = bits >> 10, frac = bits & 1023;
    if (exp >= 31) throw std::runtime_error("invalid W4 scale");
    return exp ? std::ldexp(float(1024 + frac), exp - 25)
               : std::ldexp(float(frac), -24);
}

// Pruned layers have runtime dimensions. Keep the input/output scratch arrays
// at their maximum size, but store and multiply only the retained weights.
template<int MaxRows, int MaxCols>
class Projection {
    int rows = 0, cols = 0;
    std::vector<float> dense, scales;
    std::vector<uint8_t> packed;
public:
    // Borrowed until expand(), load() or destruction of this projection.
    struct View {
        int rows, cols;
        const float* fp32;
        const float* scale;
        const uint8_t* code;
    };
    View view() const {
        return {rows, cols, is_packed() ? nullptr : dense.data(),
                is_packed() ? scales.data() : nullptr, is_packed() ? packed.data() : nullptr};
    }

    bool is_packed() const { return !packed.empty(); }
    std::size_t weight_bytes() const {
        return (dense.size() + scales.size()) * sizeof(float) + packed.size();
    }

    // Same quantized values, different execution cost. No lost bits are restored.
    void expand() {
        if (!is_packed()) return;
        dense.resize(rows * cols);
        for (int i = 0; i < rows * cols; ++i) {
            const int code = (packed[i / 2] >> (4 * (i % 2))) & 15;
            dense[i] = (code - 7) * scales[i / 8];
        }
        std::vector<float>().swap(scales);
        std::vector<uint8_t>().swap(packed);
    }

    void load(std::istream& in, int r, int c, bool w4 = false) {
        if (r < 1 || r > MaxRows || c < 1 || c > MaxCols || (w4 && c % 8))
            throw std::runtime_error("invalid projection shape");
        rows = r;
        cols = c;
        const int count = rows * cols;
        dense.clear(); packed.clear(); scales.clear();
        if (!w4) {
            dense.resize(count);
            if (!in.read(reinterpret_cast<char*>(dense.data()), count * sizeof(float)))
                throw std::runtime_error("truncated projection");
            for (float x : dense)
                if (!std::isfinite(x)) throw std::runtime_error("non-finite projection");
            return;
        }
        for (int i = 0; i < count / 8; ++i) {
            uint16_t bits;
            if (!in.read(reinterpret_cast<char*>(&bits), sizeof(bits)))
                throw std::runtime_error("truncated W4 scales");
            scales.push_back(scale16(bits));
        }
        packed.resize(count / 2);
        if (!in.read(reinterpret_cast<char*>(packed.data()), count / 2))
            throw std::runtime_error("truncated W4 codes");
        for (auto pair : packed)
            if ((pair & 15) == 15 || (pair >> 4) == 15)
                throw std::runtime_error("reserved W4 code");
    }

    // Run the same projection for all lanes selecting this expert. Weights
    // are read and unpacked once per coefficient, then reused across lanes.
    // Accumulation along a row follows the scalar reference order.
    template<std::size_t Width>
    std::array<Vec<MaxRows>, Width> grouped(
        const std::array<Vec<MaxCols>, Width>& x, std::size_t count) const {
        if (count > Width) throw std::out_of_range("too many grouped rows");
        std::array<Vec<MaxRows>, Width> y{};
        if (count == 0) return y;
        if (count == 1) {
            y[0] = (*this)(x[0]);
            return y;
        }
        for (int r = 0; r < rows; ++r) {
            std::array<float, Width> acc{};
            auto add = [&](int c, float w) {
                for (std::size_t lane = 0; lane < count; ++lane)
                    acc[lane] += w * x[lane][c];
            };
            if (packed.empty()) {
                for (int c = 0; c < cols; ++c) add(c, dense[r*cols+c]);
            } else {
                for (int c = 0; c < cols; c += 8) {
                    const int base = r*cols + c;
                    const float scale = scales[base/8];
                    for (int j = 0; j < 8; j += 2) {
                        const int pair = packed[(base+j)/2];
                        add(c+j, ((pair & 15) - 7) * scale);
                        add(c+j+1, ((pair >> 4) - 7) * scale);
                    }
                }
            }
            for (std::size_t lane = 0; lane < count; ++lane) y[lane][r] = acc[lane];
        }
        return y;
    }

    Vec<MaxRows> operator()(const Vec<MaxCols>& x) const {
        Vec<MaxRows> y{};
        if (packed.empty()) {
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    y[r] += dense[r*cols+c] * x[c];
            return y;
        }
        // Each byte encodes two consecutive weights, low nibble first.
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; c += 8) {
                const int offset = r*cols + c;
                const float scale = scales[offset/8];
                for (int j = 0; j < 8; j += 2) {
                    const int pair = packed[(offset+j)/2];
                    y[r] += ((pair & 15) - 7) * scale * x[c+j];
                    y[r] += ((pair >> 4) - 7) * scale * x[c+j+1];
                }
            }
        return y;
    }
};

// A real pair of routed experts can be replayed without rerunning attention.
struct ExpertInput {
    Hidden activation;
    std::array<int, 2> experts;
    float first_weight;
};

struct Model {
    Matrix<V, D> token;
    Matrix<T, D> position;
    Matrix<D, D> q, k;
    Projection<D, D> v, o;
    Matrix<E, D> router;
    std::array<Projection<H, D>, E> up;
    std::array<Projection<D, H>, E> down;
    Matrix<V, D> head;

    void expand_experts() {
        for (auto& w : up) w.expand();
        for (auto& w : down) w.expand();
    }

    std::size_t expert_bytes() const {
        std::size_t n = 0;
        for (const auto& w : up) n += w.weight_bytes();
        for (const auto& w : down) n += w.weight_bytes();
        return n;
    }

    void add_experts(Hidden& x, const ExpertInput& input) const {
        for (int slot = 0; slot < 2; ++slot) {
            const int expert = input.experts[slot];
            auto z = up[expert](input.activation);
            for (float& value : z) value = std::max(0.0f, value);
            const auto out = down[expert](z);
            const float w = slot == 0 ? input.first_weight : 1-input.first_weight;
            for (int j = 0; j < D; ++j) x[j] += w*out[j];
        }
    }

    static Model load(const std::string& path) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const uint16_t check = 1;
        if (*reinterpret_cast<const unsigned char*>(&check) != 1)
            throw std::runtime_error("PocketRoute needs a little-endian CPU");
        std::ifstream in(path, std::ios::binary);
        char magic[4];
        if (!in.read(magic, 4)) throw std::runtime_error("missing or truncated model: " + path);
        int h = H, value = D, bits = 32;
        if (std::string(magic, 4) == "PRC1") {
            h = in.get(); value = in.get(); bits = in.get();
            if (h < 8 || h > H || h % 8 || value < 1 || value > D || (bits != 4 && bits != 32))
                throw std::runtime_error("invalid PRC1 header");
        } else if (std::string(magic, 4) != "PR01") {
            throw std::runtime_error("unknown model format");
        }
        auto read = [&](auto& matrix) {
            for (auto& row : matrix.rows) {
                if (!in.read(reinterpret_cast<char*>(row.data()), row.size()*sizeof(float)))
                    throw std::runtime_error("truncated weights");
                for (float value : row)
                    if (!std::isfinite(value)) throw std::runtime_error("non-finite weights");
            }
        };
        Model m;
        read(m.token); read(m.position);
        read(m.q); read(m.k);
        m.v.load(in, value, D); m.o.load(in, D, value);
        read(m.router);
        for (auto& w : m.up) w.load(in, h, D, bits == 4);
        for (auto& w : m.down) w.load(in, D, h, bits == 4);
        read(m.head);
        if (in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("unexpected trailing bytes");
        return m;
    }
};

inline Hidden rms(Hidden x) {
    float sum = 0;
    for (float v : x) sum += v*v;
    float scale = 1.0f / std::sqrt(sum/D + 1e-5f);
    for (auto& v : x) v *= scale;
    return x;
}

struct Step {
    Vec<V> logits;
    std::array<int, 2> experts;
    float first_weight;
    int next() const {
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};

struct Routed {
    Hidden residual;
    ExpertInput input;
};

class Engine;

// One session per sequence. An immutable Model can be shared by all sessions.
class Session {
    friend class Engine; // May rewind an uncommitted, append-only KV suffix.
    const Model& m;
    std::array<Hidden, T> keys{}, values{};
    int used = 0;

    Hidden embed(int id) const {
        if (id < 0 || id >= V) throw std::invalid_argument("token outside vocabulary");
        if (used >= T) throw std::length_error("context exhausted");
        auto x = m.token.rows[id];
        for (int j = 0; j < D; ++j) x[j] += m.position.rows[used][j];
        return x;
    }

    void store_kv(const Hidden& a) {
        keys[used] = m.k(a);
        values[used] = m.v(a);
    }

    Hidden attention(const Hidden& a) {
        const auto query = m.q(a);
        store_kv(a);
        Vec<T> scores{};
        for (int t = 0; t <= used; ++t) {
            for (int j = 0; j < D; ++j) scores[t] += query[j]*keys[t][j];
            scores[t] /= std::sqrt(float(D));
        }
        const float peak = *std::max_element(scores.begin(), scores.begin()+used+1);
        float total = 0;
        for (int t = 0; t <= used; ++t)
            total += (scores[t] = std::exp(scores[t]-peak));
        Hidden context{};
        for (int t = 0; t <= used; ++t)
            for (int j = 0; j < D; ++j)
                context[j] += (scores[t]/total)*values[t][j];
        return m.o(context);
    }

    Hidden attention_residual(int id) {
        auto x = embed(id);
        const auto att = attention(rms(x));
        for (int j = 0; j < D; ++j) x[j] += att[j];
        ++used;
        return x;
    }

public:
    explicit Session(const Model& weights) : m(weights) {}
    Session(Model&&) = delete;
    int cached() const { return used; }
    void reset() { used = 0; }

    // The only layer's K,V depend directly on the embedding. Use this only
    // for prompt positions whose logits and routes are not requested.
    void cache_token(int id) {
        store_kv(rms(embed(id)));
        ++used;
    }

    // Diagnostic ablation: omit *both* router and expert outputs.
    Step step_without_experts(int id) {
        return {m.head(rms(attention_residual(id))), {-1, -1}, 0.0f};
    }

    Routed route(int id) {
        auto x = attention_residual(id);
        const auto a = rms(x);
        const auto scores = m.router(a);
        std::array<int, E> order{0, 1, 2, 3};
        std::partial_sort(order.begin(), order.begin()+2, order.end(),
            [&](int i, int j) { return scores[i] == scores[j] ? i < j : scores[i] > scores[j]; });
        const float w = 1.0f / (1.0f + std::exp(scores[order[1]]-scores[order[0]]));
        return {x, {a, {order[0], order[1]}, w}};
    }

    Step step(int id, ExpertInput* capture = nullptr) {
        auto r = route(id);
        if (capture) *capture = r.input;
        m.add_experts(r.residual, r.input);
        return {m.head(rms(r.residual)), r.input.experts, r.input.first_weight};
    }
};
} // namespace pr
