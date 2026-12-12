#pragma once
#include "sources/reference.h"
#include <memory>
namespace research {
struct Frame {
    luisa::float3 position,forward,right,up;
    float tan_half_fov,environment;
    uint64_t revision;
    uint32_t frame,seed,max_depth;
};
// Candidate is independent of the reference. The host owns the output image.
// Write a complete linear HDR image at the common resolution on the supplied stream.
// On revision changes discard/reproject history as appropriate; never read the
// accumulated reference. Returning false means no comparable output exists.
class Experiment {
public:
    virtual ~Experiment()=default;
    virtual const char *name()const=0;
    virtual bool render(lc::Stream &,const Frame &,lc::Image<float> &output)=0;
};
inline std::vector<std::unique_ptr<Experiment>> make_experiments(lc::Device &,const GpuScene &,luisa::uint2){
    return {}; // main contains no experimental GI.
}
}
