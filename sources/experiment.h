#pragma once

#include "sources/reference.h"
#include <memory>
#include <vector>

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint64_t revision;
        uint32_t frame, seed, max_depth;
        uint64_t transport_revision;
    };

    // Each experiment owns its history and writes a complete linear HDR image.
    // The host supplies the common scene and camera. Never read the reference.
    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual const char *status() const { return ""; }
        virtual bool needs_update(const Frame &) const { return true; }

        virtual bool render(
            lcompute::Stream &stream, const Frame &frame, lcompute::Image<float> &output
        ) = 0;
    };

}
