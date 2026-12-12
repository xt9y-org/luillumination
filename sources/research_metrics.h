#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace research {
struct Metrics {
    double mse{},rmse{},relative_rmse{},relative_bias{};
    size_t valid{},invalid{};
};
// Linear RGB radiance, not exposure-adjusted or tone-mapped display pixels.
template<class Pixel>
Metrics compare(const Pixel *reference,const Pixel *candidate,size_t count){
    Metrics m; double sumsq=0,ref2=0,refsum=0,delta=0;
    for(size_t i=0;i<count;++i){
        auto a=reference[i],b=candidate[i];
        if(!std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(a.z)||
           !std::isfinite(b.x)||!std::isfinite(b.y)||!std::isfinite(b.z)){
            ++m.invalid;continue;
        }
        ++m.valid;
        for(int k=0;k<3;++k){
            const double r=k==0?a.x:k==1?a.y:a.z;
            const double c=k==0?b.x:k==1?b.y:b.z;
            sumsq+=(c-r)*(c-r);ref2+=r*r;refsum+=r;delta+=c-r;
        }
    }
    auto nan=std::numeric_limits<double>::quiet_NaN();
    m.mse=m.valid?sumsq/(3.0*m.valid):nan;m.rmse=std::sqrt(m.mse);
    m.relative_rmse=ref2>0?std::sqrt(sumsq/ref2):nan;
    m.relative_bias=refsum>0?delta/refsum:nan;
    return m;
}
}
