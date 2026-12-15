#pragma once

#include <algorithm>
#include <cstddef>

namespace mg_sweep {

// A row belongs to exactly one tile, including both of its periodic x cells.
enum class Stage { FirstResidual, Smooth, LastResidual };
enum class Phase { Interior, SmoothEdges, ResidualEdges };
enum class Field { U, V, R };

struct Tile {
    int y0, y1, z0, z1;
};

struct Grid {
    static constexpr int height = 64;
    static constexpr int depth = 128;
    int ny, nz;  // Interior extents, without the periodic cells.
    int columns() const { return (ny + height - 1) / height; }
    int count() const { return columns() * ((nz + depth - 1) / depth); }

    Tile tile(int i) const {
        const int y = 1 + (i % columns()) * height;
        const int z = 1 + (i / columns()) * depth;
        return {y, std::min(y + height, ny + 1),
                z, std::min(z + depth, nz + 1)};
    }
};

// In each tile, A(z) is the last reader of old U(z-1), then B(z-1)
// is the last reader of A(z-2). A = resid, B = psinv, C = resid again.
// Other tiles can still be computing A. Leave U's outer ring and R's
// outer two rings untouched by B and C respectively until the joins.
template <class Visit>
void visit(Tile t, Phase phase, Visit run) {
    if (phase == Phase::Interior) {
        for (int z = t.z0; z < t.z1; ++z) {
            run(Stage::FirstResidual, z, t.y0, t.y1);
            if (z >= t.z0 + 2 && t.y1 - t.y0 > 2)
                run(Stage::Smooth, z - 1, t.y0 + 1, t.y1 - 1);
            if (z >= t.z0 + 4 && t.y1 - t.y0 > 4)
                run(Stage::LastResidual, z - 2, t.y0 + 2, t.y1 - 2);
        }
        return;
    }

    const bool smoothing = phase == Phase::SmoothEdges;
    const Stage stage = smoothing ? Stage::Smooth : Stage::LastResidual;
    const int d = smoothing ? 1 : 2;
    for (int z = t.z0; z < t.z1; ++z) {
        // Intersecting rims in a short final tile cover the row just once.
        if (z < t.z0 + d || z >= t.z1 - d || t.y1 - t.y0 <= 2 * d) {
            run(stage, z, t.y0, t.y1);
        } else {
            run(stage, z, t.y0, t.y0 + d);
            run(stage, z, t.y1 - d, t.y1);
        }
    }
}

// Operate only on the row's intersection with the current FarVector object.
// Adjacent tiles can own different rows in one object. Never copy a whole
// object back, or hold a local pointer across a potentially yielding nextn().
template <bool Store, std::size_t GroupSize, class Iterator, class Scope>
void transfer(Iterator it, Scope& scope, std::size_t start, std::size_t count,
              double* row, bool profile_elements) {
    if (profile_elements) {
        for (std::size_t i = 0; i < count; ++i) {
            if constexpr (Store) *it = row[i];
            else row[i] = *it;
            if (i + 1 < count) it.next(scope);
        }
        it.flush_profile();
        return;
    }
    while (count != 0) {
        const auto n = std::min(count, GroupSize - start % GroupSize);
        if constexpr (Store) std::copy_n(row, n, &*it);
        else std::copy_n(&*it, n, row);
        count -= n;
        if (!count) return;
        it.nextn(n, scope);
        row += n;
        start += n;
    }
}

// Twelve short rows per fibre, independent of plane size and tile count.
// All results, including the first residual, go through the normal writer.
template <std::size_t Width>
struct Scratch {
    double rows[3][3][Width], sides[Width], corners[Width], result[Width];

    template <class Read, class Write>
    void run(Stage stage, int z, int begin, int end, int n1,
             const double a[4], const double c[4], Read read, Write write) {
        const bool smooth = stage == Stage::Smooth;
        const auto load = [&](int y, double (*dest)[Width]) {
            for (int dz = -1; dz <= 1; ++dz)
                read(smooth ? Field::R : Field::U, z + dz, y, dest[dz + 1]);
        };
        auto* prev = rows[0];
        auto* curr = rows[1];
        auto* next = rows[2];
        load(begin - 1, prev);
        load(begin, curr);
        for (int y = begin; y < end; ++y) {
            load(y + 1, next);
            for (int x = 0; x < n1; ++x) {
                sides[x] = prev[1][x] + next[1][x] + curr[0][x] + curr[2][x];
                corners[x] = prev[0][x] + next[0][x] + prev[2][x] + next[2][x];
            }
            read(smooth ? Field::U : Field::V, z, y, result);
            const double* center = curr[1];
            if (smooth) {
                for (int x = 1; x < n1 - 1; ++x) {
                    result[x] += c[0] * center[x] +
                        c[1] * (center[x - 1] + center[x + 1] + sides[x]) +
                        c[2] * (corners[x] + sides[x - 1] + sides[x + 1]);
                }
            } else {
                for (int x = 1; x < n1 - 1; ++x) {
                    result[x] = result[x] - a[0] * center[x] -
                        a[2] * (corners[x] + sides[x - 1] + sides[x + 1]) -
                        a[3] * (corners[x - 1] + corners[x + 1]);
                }
            }
            result[0] = result[n1 - 2];
            result[n1 - 1] = result[1];
            write(smooth ? Field::U : Field::R, z, y, result);
            auto* spare = prev;
            prev = curr;
            curr = next;
            next = spare;
        }
    }
};

}  // namespace mg_sweep
