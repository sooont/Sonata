#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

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

struct Model {
    Matrix<V, D> token;
    Matrix<T, D> position;
    Matrix<D, D> q, k, v, o;
    Matrix<E, D> router;
    std::array<Matrix<H, D>, E> up;
    std::array<Matrix<D, H>, E> down;
    Matrix<V, D> head;

    static Model load(const std::string& path) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const uint16_t check = 1;
        if (*reinterpret_cast<const unsigned char*>(&check) != 1)
            throw std::runtime_error("PR01 needs a little-endian CPU");
        std::ifstream in(path, std::ios::binary);
        char magic[4];
        if (!in.read(magic, 4) || std::string(magic, 4) != "PR01")
            throw std::runtime_error("missing or invalid PR01 file: " + path);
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
        read(m.q); read(m.k); read(m.v); read(m.o); read(m.router);
        for (auto& w : m.up) read(w);
        for (auto& w : m.down) read(w);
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

// One session per sequence. An immutable Model can be shared by all sessions.
class Session {
    const Model& m;
    std::array<Hidden, T> keys{}, values{};
    int used = 0;

    Hidden attention(const Hidden& a) {
        const auto query = m.q(a);
        keys[used] = m.k(a);
        values[used] = m.v(a);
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

public:
    explicit Session(const Model& weights) : m(weights) {}
    Session(Model&&) = delete;
    int cached() const { return used; }
    void reset() { used = 0; }

    Step step(int id) {
        if (id < 0 || id >= V) throw std::invalid_argument("token outside vocabulary");
        if (used >= T) throw std::length_error("context exhausted");
        auto x = m.token.rows[id];
        for (int j = 0; j < D; ++j) x[j] += m.position.rows[used][j];
        const auto att = attention(rms(x));
        for (int j = 0; j < D; ++j) x[j] += att[j];

        const auto a = rms(x);
        const auto scores = m.router(a);
        std::array<int, E> order{0, 1, 2, 3};
        std::partial_sort(order.begin(), order.begin()+2, order.end(),
            [&](int i, int j) { return scores[i] == scores[j] ? i < j : scores[i] > scores[j]; });
        const float w = 1.0f / (1.0f + std::exp(scores[order[1]]-scores[order[0]]));
        for (int slot = 0; slot < 2; ++slot) {
            const int expert = order[slot];
            auto z = m.up[expert](a);
            for (float& v : z) v = std::max(0.0f, v);
            const auto out = m.down[expert](z);
            for (int j = 0; j < D; ++j) x[j] += (slot == 0 ? w : 1-w)*out[j];
        }
        ++used;
        return {m.head(rms(x)), {order[0], order[1]}, w};
    }
};
} // namespace pr
