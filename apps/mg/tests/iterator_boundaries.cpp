#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../finest_sweep.hpp"

#include "data_structure/far_vector.hpp"

template <size_t GroupSize>
bool check_negative_offsets() {
    using Vector = starfish::FarVector<double, GroupSize>;
    using Group = std::array<double, GroupSize>;
    using GroupPtr = starfish::UniqueFarPtr<Group>;

    constexpr size_t group_count = 8;
    std::array<GroupPtr, group_count> groups{};
    constexpr size_t origin_group = 5;
    using Iterator = typename Vector::const_lite_iterator;
    const Iterator origin(groups.data() + origin_group, 0, groups.data(),
                          groups.data() + groups.size());

    const std::array<int64_t, 10> offsets = {
        -1,
        -static_cast<int64_t>(GroupSize),
        -static_cast<int64_t>(GroupSize) - 1,
        -2 * static_cast<int64_t>(GroupSize),
        -2 * static_cast<int64_t>(GroupSize) - 1,
        -3 * static_cast<int64_t>(GroupSize) + 1,
        0,
        1,
        static_cast<int64_t>(GroupSize),
        static_cast<int64_t>(GroupSize) + 1,
    };
    bool ok = true;
    for (const int64_t offset : offsets) {
        const Iterator shifted(origin, offset);
        if (!shifted.valid() || shifted - origin != offset) {
            std::cerr << "GroupSize=" << GroupSize << " offset=" << offset
                      << " valid=" << shifted.valid()
                      << " distance=" << (shifted - origin) << '\n';
            ok = false;
        }
    }
    return ok;
}

bool check_mg_psinv_halo() {
    using Vector = starfish::FarVector<double, 509>;
    using Group = std::array<double, 509>;
    using GroupPtr = starfish::UniqueFarPtr<Group>;
    using Iterator = typename Vector::const_lite_iterator;

    // MG level k=6, n=66, ir=1235212832, fibre=6, i3=19.
    constexpr int64_t k6_start = 1235295663;
    static_assert(k6_start % 509 == 0);

    std::array<GroupPtr, 8> groups{};
    constexpr size_t origin_group = 5;
    const Iterator narrow_origin(groups.data() + origin_group, 0,
                                  groups.data() + origin_group,
                                  groups.data() + groups.size());
    const Iterator narrow_left(narrow_origin, -1);
    const Iterator narrow_right(narrow_origin, 1);

    bool ok = true;
    if (narrow_left.valid()) {
        std::cerr << "narrow left unexpectedly valid\n";
        ok = false;
    }
    if (!narrow_right.valid() || narrow_right - narrow_origin != 1) {
        std::cerr << "narrow right halo mismatch\n";
        ok = false;
    }

    const Iterator widened_origin(groups.data() + origin_group, 0,
                                  groups.data() + origin_group - 1,
                                  groups.data() + groups.size());
    const Iterator widened_left(widened_origin, -1);
    if (!widened_left.valid() || widened_left - widened_origin != -1) {
        std::cerr << "widened left halo mismatch\n";
        ok = false;
    }
    return ok;
}

// The two rows can share either end object with a different worker.
// Padding separates test objects so a single oversized copy is observable.
bool check_row_transfer() {
    constexpr size_t group_size = 509;
    struct Cursor {
        double (*groups)[group_size + 1];
        size_t pos;
        int& flushes;
        void flush_profile() { ++flushes; }
        double& operator*() { return groups[pos / group_size][pos % group_size]; }
        void nextn(size_t n, int&) { pos += n; }
        void next(int&) { ++pos; }
    };
    double groups[5][group_size + 1]{};
    double row[1026], readback[1026]{};
    for (size_t i = 0; i < 1026; ++i) row[i] = i + 1;
    int scope = 0;
    for (bool profile : {true, false}) {
        for (size_t start : {size_t{0}, group_size - 1, group_size, group_size + 1}) {
            for (auto& group : groups) std::fill_n(group, group_size + 1, -1.);
            int flushes = 0;
            mg_sweep::transfer<true, group_size>(
                Cursor{groups, start, flushes}, scope, start, 1026, row, profile);
            mg_sweep::transfer<false, group_size>(
                Cursor{groups, start, flushes}, scope, start, 1026, readback, profile);
            if (flushes != (profile ? 2 : 0)) return false;
            if (!std::equal(row, row + 1026, readback)) return false;
            for (size_t g = 0; g < 5; ++g) {
                if (groups[g][group_size] != -1.) return false;
                for (size_t j = 0; j < group_size; ++j) {
                    const size_t p = g * group_size + j;
                    const double expected =
                        p >= start && p < start + 1026 ? row[p - start] : -1.;
                    if (groups[g][j] != expected) return false;
                }
            }
        }
    }
    return true;
}

// Check the complete grid against three serial stencils with periodic indices.
// Integer inputs and dyadic coefficients allow exact comparisons. Track the
// version of every row read by the tiled stencil, including periodic wraps.
bool check_tiled_sweep(int ny, int nz, bool reverse) {
    using namespace mg_sweep;
    constexpr int nx = 7;
    using Row = std::array<double, nx + 2>;
    using Volume = std::vector<Row>;
    const Grid grid{ny, nz};
    const auto index = [&](int z, int y) {
        return ((z + nz - 1) % nz) * ny + (y + ny - 1) % ny;
    };
    Volume u(ny * nz), v(ny * nz), r(ny * nz);
    for (int i = 0; i < ny * nz; ++i) {
        for (int x = 0; x < nx + 2; ++x) {
            const int k = (x + nx - 1) % nx;
            u[i][x] = (i * 13 + k * 3) % 41 - 20;
            v[i][x] = (i * 17 - k * 7) % 59;
        }
    }
    constexpr double a[4] = {-2., 0., 0.25, 0.125};
    constexpr double c[4] = {-0.375, 0.03125, -0.015625, 0.};
    const auto serial = [&](const Volume& src, const Volume& rhs, bool smooth) {
        Volume out(ny * nz);
        for (int z = 1; z <= nz; ++z) {
            for (int y = 1; y <= ny; ++y) {
                const int i = index(z, y);
                const auto side = [&](int x) {
                    return src[index(z, y - 1)][x] + src[index(z, y + 1)][x] +
                           src[index(z - 1, y)][x] + src[index(z + 1, y)][x];
                };
                const auto corner = [&](int x) {
                    return src[index(z - 1, y - 1)][x] + src[index(z - 1, y + 1)][x] +
                           src[index(z + 1, y - 1)][x] + src[index(z + 1, y + 1)][x];
                };
                for (int x = 1; x <= nx; ++x) {
                    const auto term = corner(x) + side(x - 1) + side(x + 1);
                    if (smooth) {
                        out[i][x] = rhs[i][x] + (c[0] * src[i][x] +
                            c[1] * (src[i][x - 1] + src[i][x + 1] + side(x)) +
                            c[2] * term);
                    } else {
                        out[i][x] = rhs[i][x] - a[0] * src[i][x] -
                            a[2] * term - a[3] * (corner(x - 1) + corner(x + 1));
                    }
                }
                out[i][0] = out[i][nx];
                out[i][nx + 1] = out[i][1];
            }
        }
        return out;
    };
    const auto first = serial(u, v, false);
    const auto solution = serial(first, u, true);
    const auto last = serial(solution, v, false);
    std::vector<int> version(ny * nz);
    Scratch<nx + 2> scratch;
    bool ok = true;
    for (auto phase : {Phase::Interior, Phase::SmoothEdges, Phase::ResidualEdges}) {
        for (int t = 0; t < grid.count(); ++t) {
            const auto tile = grid.tile(reverse ? grid.count() - t - 1 : t);
            visit(tile, phase, [&](Stage stage, int z, int begin, int end) {
                const int step = static_cast<int>(stage);
                scratch.run(stage, z, begin, end, nx + 2, a, c,
                    [&](Field f, int zz, int yy, double* dst) {
                        const int i = index(zz, yy);
                        if (f == Field::R) ok &= version[i] == 1 || version[i] == 2;
                        if (f == Field::U) ok &= (version[i] >= 2) == (step == 2);
                        const auto& src = f == Field::U ? u : f == Field::R ? r : v;
                        std::copy_n(src[i].data(), nx + 2, dst);
                    },
                    [&](Field f, int zz, int yy, double* src) {
                        const int i = index(zz, yy);
                        ok &= version[i]++ == step;
                        ok &= f == (step == 1 ? Field::U : Field::R);
                        const auto& expected = step == 0 ? first :
                                               step == 1 ? solution : last;
                        ok &= std::equal(src, src + nx + 2, expected[i].begin());
                        std::copy_n(src, nx + 2, (f == Field::U ? u : r)[i].data());
                    });
            });
        }
    }
    return ok && u == solution && r == last &&
           std::all_of(version.begin(), version.end(), [](int x) { return x == 3; });
}

int main() {
    bool ok = true;
    ok = check_negative_offsets<509>() && ok;
    ok = check_negative_offsets<510>() && ok;
    ok = check_negative_offsets<512>() && ok;
    ok = check_mg_psinv_halo() && ok;
    if (!check_row_transfer()) {
        std::cerr << "MG row transfer crossed a row or object boundary\n";
        ok = false;
    }
    for (bool reverse : {false, true}) {
        if (!check_tiled_sweep(2, 4, reverse) ||
            !check_tiled_sweep(64, 128, reverse) ||
            !check_tiled_sweep(65, 131, reverse) ||
            !check_tiled_sweep(71, 137, reverse)) {
            std::cerr << "MG tiled sweep differs from serial reference\n";
            ok = false;
        }
    }
    return ok ? 0 : 1;
}
