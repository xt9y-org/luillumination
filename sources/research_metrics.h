#pragma once

#include <cmath>
#include <algorithm>
#include <cstddef>
#include <limits>

namespace research
{
    struct Metrics {
        double mse{}, rmse{}, relative_rmse{}, relative_bias{};
        double gradient_rmse{}, gradient_energy_ratio{}, block_rmse{};
        size_t valid{}, invalid{};
    };

    // Linear RGB radiance, not exposure-adjusted or tone-mapped display pixels.
    template<typename Pixel>
    static Metrics compare(const Pixel *reference, const Pixel *candidate, size_t count, size_t width = 0u)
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

        metrics.gradient_rmse = metrics.gradient_energy_ratio = metrics.block_rmse = nan;
        if (width && count % width == 0u)
        {
            size_t height = count / width;
            auto luminance = [](const Pixel &p) {
                return .2126 * double(p.x) + .7152 * double(p.y) + .0722 * double(p.z);
            };
            double ref_gradient = 0., candidate_gradient = 0., error_gradient = 0.;
            auto edge = [&](size_t i, size_t j) {
                double a = luminance(reference[i]) - luminance(reference[j]);
                double b = luminance(candidate[i]) - luminance(candidate[j]);
                if (!std::isfinite(a) || !std::isfinite(b)) return;
                ref_gradient += a * a; candidate_gradient += b * b;
                error_gradient += (a - b) * (a - b);
            };
            for (size_t y = 0u; y < height; ++y)
                for (size_t x = 0u; x < width; ++x)
                {
                    size_t i = y * width + x;
                    if (x + 1u < width) edge(i, i + 1u);
                    if (y + 1u < height) edge(i, i + width);
                }
            if (ref_gradient > 0.)
            {
                metrics.gradient_rmse = std::sqrt(error_gradient / ref_gradient);
                metrics.gradient_energy_ratio = candidate_gradient / ref_gradient;
            }
            // Block averages expose low-frequency lighting errors (blotches)
            // without treating the original pixel noise as an image feature.
            double block_ref = 0., block_error = 0.;
            for (size_t y = 0u; y < height; y += 16u)
                for (size_t x = 0u; x < width; x += 16u)
                {
                    double a = 0., b = 0.;
                    size_t n = 0u;
                    for (size_t yy = y; yy < std::min(y + 16u, height); ++yy)
                        for (size_t xx = x; xx < std::min(x + 16u, width); ++xx)
                        {
                            size_t i = yy * width + xx;
                            double v = luminance(reference[i]), w = luminance(candidate[i]);
                            if (!std::isfinite(v) || !std::isfinite(w)) continue;
                            a += v; b += w; ++n;
                        }
                    if (n)
                    {
                        a /= double(n); b /= double(n);
                        block_ref += a * a * n; block_error += (a - b) * (a - b) * n;
                    }
                }
            if (block_ref > 0.) metrics.block_rmse = std::sqrt(block_error / block_ref);
        }
        return metrics;
    }
}
