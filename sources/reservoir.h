#pragma once

#include <array>
#include <cmath>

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
