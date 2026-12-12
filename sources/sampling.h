#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace research
{
    struct LightAlias {
        uint32_t alias;
        float threshold;
        float probability;
    };

    static std::vector<LightAlias> light_alias(const std::vector<double> &weights)
    {
        const size_t count = weights.size();
        if (!count) return {};

        double sum = 0.;
        for (double w : weights) sum += std::max(w, 0.);

        std::vector<LightAlias> table(count);
        std::vector<double> scaled(count);
        std::vector<uint32_t> small, large;

        for (uint32_t i = 0; i < count; ++i)
        {
            // Reserve uniform support even for very weak emitters.
            double p = sum > 0. ? .99 * std::max(weights[i], 0.) / sum + .01 / count : 1. / count;
            table[i] = {i, 1.f, static_cast<float>(p)};
            scaled[i] = p * count;
            (scaled[i] < 1. ? small : large).push_back(i);
        }

        while (!small.empty() && !large.empty())
        {
            uint32_t a = small.back(), b = large.back();
            small.pop_back();
            large.pop_back();
            table[a].alias = b;
            table[a].threshold = static_cast<float>(std::clamp(scaled[a], 0., 1.));
            scaled[b] += scaled[a] - 1.;
            (scaled[b] < 1. ? small : large).push_back(b);
        }

        for (uint32_t i : small) table[i].threshold = 1.f;
        for (uint32_t i : large) table[i].threshold = 1.f;

        // Record the actual distribution represented by the float thresholds.
        std::vector<double> actual(count, 0.);
        for (uint32_t i = 0; i < count; ++i)
        {
            actual[i] += double(table[i].threshold) / count;
            actual[table[i].alias] += (1. - double(table[i].threshold)) / count;
        }

        for (uint32_t i = 0; i < count; ++i)
            table[i].probability = static_cast<float>(actual[i]);

        return table;
    }

    static bool light_alias_test()
    {
        for (const auto &weights : {std::vector<double>{0., 1., 9., 1000.},
            std::vector<double>{0.}, std::vector<double>{0., 0., 0.}})
        {
            auto table = light_alias(weights);
            double sum = 0.;
            for (const auto &entry : table)
            {
                if (entry.alias >= table.size() || entry.threshold < 0.f ||
                    entry.threshold > 1.f || entry.probability <= 0.f) return false;
                sum += entry.probability;
            }
            if (std::abs(sum - 1.) > 1e-6) return false;
            if (weights.size() == 4 && !(table[3].probability > .97f)) return false;
        }
        return true;
    }
}
