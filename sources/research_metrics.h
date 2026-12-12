#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace research
{
    struct Metrics {
        double mse{}, rmse{}, relative_rmse{}, relative_bias{};
        size_t valid{}, invalid{};
    };

    // Linear RGB radiance, not exposure-adjusted or tone-mapped display pixels.
    template<typename Pixel>
    static Metrics compare(const Pixel *reference, const Pixel *candidate, size_t count)
    {
        Metrics metrics{};
        double sumsq = 0, ref2 = 0, refsum = 0, delta = 0;

        for (size_t i = 0; i < count; ++i)
        {
            auto a = reference[i], b = candidate[i];

            if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
                !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z))
            {
                ++metrics.invalid;
                continue;
            }

            ++metrics.valid;

            for (int k = 0; k < 3; ++k)
            {
                const double r = k == 0 ? a.x : k == 1 ? a.y : a.z;
                const double c = k == 0 ? b.x : k == 1 ? b.y : b.z;

                sumsq += (c - r) * (c - r);
                ref2 += r * r;
                refsum += r;
                delta += c - r;
            }
        }

        auto nan = std::numeric_limits<double>::quiet_NaN();

        metrics.mse = metrics.valid ? sumsq / (3.0 * metrics.valid) : nan;
        metrics.rmse = std::sqrt(metrics.mse);
        metrics.relative_rmse = ref2 > 0 ? std::sqrt(sumsq / ref2) : nan;
        metrics.relative_bias = refsum > 0 ? delta / refsum : nan;

        return metrics;
    }
}
