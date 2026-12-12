#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace research::reservoir
{
    // W = sum of RIS weights / (M * target of selected sample).
    // Both functions operate on native floating point or Luisa DSL expressions.
    template<typename A, typename B, typename C>
    static constexpr auto merge_weight(const A &target, const B &weight, const C &count)
    {
        return target * weight * count;
    }

    template<typename A, typename B, typename C>
    static constexpr auto contribution_weight(const A &sum, const B &count, const C &target)
    {
        return sum / (count * target);
    }

    template<typename A, typename B>
    static constexpr auto balance(const A &target_density, const B &other_density)
    {
        return target_density / (target_density + other_density);
    }

    // MIS normalization for a partial bijective primary-space shift.
    // J is d(destination primary dimensions) / d(source dimensions).
    template<typename A, typename B, typename C>
    static constexpr auto canonical_scale(const A &canonical, const B &incoming, const C &reverse_j)
    {
        return (canonical + incoming) / (canonical + incoming * reverse_j);
    }

    template<typename A, typename B, typename C>
    static constexpr auto shifted_scale(const A &canonical, const B &incoming, const C &forward_j)
    {
        return (canonical + incoming) * forward_j / (canonical * forward_j + incoming);
    }

    // Integrate a partial affine shift exactly. The source interval [0, L]
    // maps to [0, J*L] and the remainder is canonical-only.
    static bool geometric_mis_test()
    {
        for (double j : {.25, .5, 1., 2., 4.})
        for (double a : {1., 4., 16.})
        for (double b : {1., 3., 12.})
        {
            double length = .75 / std::max(1., j);
            double covered = j * length;
            auto integral = [](double x) { return x + x * x + x * x * x; };
            double canonical = a / (a + b) * (
                canonical_scale(a, b, 1. / j) * integral(covered) +
                canonical_scale(a, b, 0.) * (integral(1.) - integral(covered)));
            double shifted = b / (a + b) * shifted_scale(a, b, j) *
                integral(covered) / j;
            if (std::abs(canonical + shifted - integral(1.)) > 1e-10)
                return false;
        }
        return true;
    }

    // One terminal event must reproduce the sum of all possible contributions,
    // including the environment exit and an emitter-only final vertex.
    static bool terminal_event_test()
    {
        constexpr std::array<double, 4> emission{0., 2., 0., 3.};
        constexpr std::array<double, 4> nee{.5, 1.5, .2, 4.};
        constexpr std::array<double, 4> throughput{1., .7, .35, .18};

        for (int depth = 1; depth <= 4; ++depth)
        for (bool lights : {false, true})
        for (bool environment : {false, true})
        {
            double expected = 0., estimate = 0., reach = 1.;
            for (int i = 0; i < depth; ++i)
            {
                if (environment && i == depth - 1)
                {
                    expected += throughput[i] * .3;
                    estimate += reach * throughput[i] * .3 / reach;
                    break;
                }

                double e = throughput[i] * emission[i];
                double l = lights ? throughput[i] * nee[i] : 0.;
                double pe = emission[i] > 0. ? .25 : 0.;
                double pl = lights ? .25 : 0.;
                expected += e + l;
                if (i == depth - 1 && pe + pl > 0.)
                {
                    double total = pe + pl;
                    pe /= total;
                    pl /= total;
                }
                if (pe > 0.) estimate += reach * pe * e / (reach * pe);
                if (pl > 0.) estimate += reach * pl * l / (reach * pl);
                reach *= 1. - pe - pl;
            }
            if (std::abs(estimate - expected) > 1e-10) return false;
        }
        return true;
    }

    static bool bsdf_inverse_test()
    {
        for (double alpha : {.0025, .01, .1, .5, 1.})
        for (int i = 1; i < 1000; ++i)
        {
            double u = double(i) / 1000.;
            double c2 = (1. - u) / (1. - u + alpha * alpha * u);
            double s2 = 1. - c2;
            double reconstructed = s2 / (s2 + alpha * alpha * c2);
            if (std::abs(reconstructed - u) > 1e-9) return false;
            double diffuse_c = std::sqrt(1. - u);
            if (std::abs(1. - diffuse_c * diffuse_c - u) > 1e-12) return false;
        }
        return true;
    }

    // Exhaustively enumerate two proposals with partial overlap. The third
    // and fourth endpoints are exclusive to one receiver; the fifth has
    // incompatible orientation and must not be shared even though visible.
    static bool pair_test()
    {
        constexpr std::array<double, 5> a{.10, .25, .40, 0., .25};
        constexpr std::array<double, 5> b{.35, .15, 0., .30, .20};
        constexpr std::array<double, 5> fa{.2, 8., 1., 0., 4.};
        constexpr std::array<double, 5> fb{2., .1, 0., 6., 3.};
        double expected_a = 0., expected_b = 0.;
        double actual_a = 0., actual_b = 0.;

        for (size_t i = 0; i < a.size(); ++i)
        {
            expected_a += a[i] * fa[i];
            expected_b += b[i] * fb[i];
            for (size_t j = 0; j < b.size(); ++j)
            {
                double va = fa[i], vb = fb[j];
                if (i < 2)
                {
                    double w = balance(a[i], b[i]);
                    va *= w;
                    vb += fb[i] * (1. - w);
                }
                if (j < 2)
                {
                    double w = balance(a[j], b[j]);
                    va += fa[j] * w;
                    vb -= fb[j] * w;
                }
                actual_a += a[i] * b[j] * va;
                actual_b += a[i] * b[j] * vb;
            }
        }

        return std::abs(actual_a - expected_a) < 1e-10 &&
            std::abs(actual_b - expected_b) < 1e-10;
    }

    static bool pair_ownership_test()
    {
        for (int w = 1; w <= 19; ++w)
        for (int h = 1; h <= 19; ++h)
        for (int phase = 0; phase < 4; ++phase)
        for (int mode = 0; mode < 3; ++mode)
        {
            std::array<int, 361> partner{};
            std::array<uint32_t, 361> writes{};
            auto link = [&](int a, int b) {
                partner[a] = b;
                partner[b] = a;
                ++writes[a];
                ++writes[b];
            };

            int ox = phase & 1, oy = (phase >> 1) & 1;
            for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
            {
                int tx = ((x + ox) / 2) * 2 - ox;
                int ty = ((y + oy) / 2) * 2 - oy;
                int i = x + y * w;

                if (tx < 0 || ty < 0 || tx + 1 >= w || ty + 1 >= h)
                {
                    partner[i] = i;
                    ++writes[i];
                }
                else if (x == tx && y == ty)
                {
                    int a = i, b = i + 1, c = i + w, d = c + 1;
                    if (mode == 0) { link(a, b); link(c, d); }
                    else if (mode == 1) { link(a, c); link(b, d); }
                    else { link(a, d); link(b, c); }
                }
            }

            for (int i = 0; i < w * h; ++i)
                if (writes[i] != 1 || partner[partner[i]] != i) return false;
        }
        return true;
    }

    // Exhaustive finite-domain test of RIS followed by cross-domain replay.
    // Includes zero radiance, unequal targets, and deterministic history caps.
    static bool self_test()
    {
        constexpr std::array<double, 4> source{.01, 3., 1., 8.};
        constexpr std::array<double, 4> radiance{0., 2., 12., .5};
        constexpr double expected = (0. + 2. + 12. + .5) / 4.;
        constexpr double n = 4.;

        for (double kept : {1., 2.})
        {
            double estimate = 0.;

            for (size_t a = 0; a < source.size(); ++a)
            for (size_t b = 0; b < source.size(); ++b)
            for (size_t fresh = 0; fresh < source.size(); ++fresh)
            {
                const double sum = source[a] + source[b];

                for (size_t selected : {a, b})
                {
                    const double probability = source[selected] / sum;
                    const double w = contribution_weight(sum, 2., source[selected]);
                    const double t0 = radiance[fresh] + .01;
                    const double t1 = radiance[selected] + .01;
                    const double w1 = merge_weight(t1, w, kept);
                    const double total = t0 + w1;
                    const double m = 1. + kept;

                    estimate += probability * (
                        t0 / total * radiance[fresh] * contribution_weight(total, m, t0) +
                        w1 / total * radiance[selected] * contribution_weight(total, m, t1)
                    ) / (n * n * n);
                }
            }

            if (std::abs(estimate - expected) > 1e-10) return false;
        }

        return true;
    }
}
