#pragma once

#include "sources/reference.h"

namespace research
{
    // First six direction numbers of 32 Joe-Kuo Sobol dimensions.
    // Supports the UI's 1..64 samples; deeper dimensions use a hash fallback.
    static constexpr uint32_t sobol_directions[] = {
        0x80000000u, 0x40000000u, 0x20000000u, 0x10000000u, 0x08000000u, 0x04000000u,
        0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u, 0x88000000u, 0xcc000000u,
        0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u,
        0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u,
        0x80000000u, 0x40000000u, 0x20000000u, 0xb0000000u, 0xf8000000u, 0xdc000000u,
        0x80000000u, 0x40000000u, 0x60000000u, 0x30000000u, 0xc8000000u, 0x24000000u,
        0x80000000u, 0xc0000000u, 0xa0000000u, 0xd0000000u, 0x58000000u, 0x94000000u,
        0x80000000u, 0x40000000u, 0xa0000000u, 0x50000000u, 0x88000000u, 0x24000000u,
        0x80000000u, 0x40000000u, 0xa0000000u, 0x50000000u, 0x28000000u, 0xd4000000u,
        0x80000000u, 0x40000000u, 0xe0000000u, 0xb0000000u, 0x98000000u, 0x94000000u,
        0x80000000u, 0x40000000u, 0xa0000000u, 0x10000000u, 0x08000000u, 0x6c000000u,
        0x80000000u, 0x40000000u, 0x20000000u, 0x30000000u, 0x58000000u, 0xac000000u,
        0x80000000u, 0xc0000000u, 0xa0000000u, 0x50000000u, 0xf8000000u, 0x8c000000u,
        0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0x38000000u, 0xc4000000u,
        0x80000000u, 0x40000000u, 0x20000000u, 0xf0000000u, 0xa8000000u, 0x54000000u,
        0x80000000u, 0xc0000000u, 0x20000000u, 0xd0000000u, 0xd8000000u, 0xc4000000u,
        0x80000000u, 0x40000000u, 0x20000000u, 0xf0000000u, 0x38000000u, 0x14000000u,
        0x80000000u, 0xc0000000u, 0x20000000u, 0xf0000000u, 0x68000000u, 0x64000000u,
        0x80000000u, 0x40000000u, 0xa0000000u, 0x50000000u, 0x98000000u, 0xf4000000u,
        0x80000000u, 0x40000000u, 0xe0000000u, 0xb0000000u, 0xb8000000u, 0x3c000000u,
        0x80000000u, 0xc0000000u, 0xe0000000u, 0xd0000000u, 0x68000000u, 0x3c000000u,
        0x80000000u, 0x40000000u, 0x60000000u, 0xd0000000u, 0x38000000u, 0x8c000000u,
        0x80000000u, 0xc0000000u, 0xa0000000u, 0x90000000u, 0x08000000u, 0x64000000u,
        0x80000000u, 0xc0000000u, 0x20000000u, 0xd0000000u, 0x48000000u, 0x8c000000u,
        0x80000000u, 0x40000000u, 0x20000000u, 0x50000000u, 0xd8000000u, 0xf4000000u,
        0x80000000u, 0x40000000u, 0xa0000000u, 0xb0000000u, 0x98000000u, 0xa4000000u,
        0x80000000u, 0xc0000000u, 0xa0000000u, 0x30000000u, 0x18000000u, 0x34000000u,
        0x80000000u, 0x40000000u, 0xe0000000u, 0xd0000000u, 0x08000000u, 0x4c000000u,
        0x80000000u, 0xc0000000u, 0xe0000000u, 0x50000000u, 0x68000000u, 0x4c000000u,
        0x80000000u, 0x40000000u, 0x60000000u, 0x90000000u, 0xc8000000u, 0x74000000u,
        0x80000000u, 0xc0000000u, 0xa0000000u, 0xd0000000u, 0xb8000000u, 0x04000000u,
        0x80000000u, 0x40000000u, 0xe0000000u, 0x30000000u, 0x68000000u, 0xec000000u,
    };

    static lcompute::UInt sample_hash(lcompute::UInt x)
    {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return x;
    }

    // The sample index is at most 63. Precompute the Gray-code XOR
    // and bit reversal on the CPU, leaving one lookup per dimension.
    static constexpr auto sobol_table = [] {
        std::array<uint32_t, 64u * 32u> table{};
        for (uint32_t dimension = 0; dimension < 32u; ++dimension)
            for (uint32_t index = 0; index < 64u; ++index)
            {
                uint32_t gray = index ^ (index >> 1u), value = 0u;
                for (uint32_t bit = 0; bit < 6u; ++bit)
                    if (gray & (1u << bit)) value ^= sobol_directions[dimension * 6u + bit];
                uint32_t reversed = 0u;
                for (uint32_t bit = 0; bit < 32u; ++bit)
                    reversed |= ((value >> bit) & 1u) << (31u - bit);
                table[dimension * 64u + index] = reversed;
            }
        return table;
    }();

    // Fast Owen-style nested scrambling (Burley/Laine-Karras).
    static lcompute::Float sample_dimension(lcompute::Buffer<uint32_t> &directions,
        lcompute::UInt index, lcompute::UInt dimension, lcompute::UInt seed)
    {
        using namespace lcompute;
        UInt scramble = sample_hash(seed ^ (dimension * 0x9e3779b9u));
        UInt value = 0u;
        if_(dimension < 32u, [&] {
            UInt x = directions->read(dimension * 64u + index);
            x ^= x * 0x3d20adeau;
            x += scramble;
            x *= (scramble >> 16u) | 1u;
            x ^= x * 0x05526c56u;
            x ^= x * 0x53a22864u;
            value = reverse(x);
        }).else_([&] { value = sample_hash(index ^ scramble); });
        return cast<float>(value >> 8u) * (1.f / 16777216.f);
    }
}
