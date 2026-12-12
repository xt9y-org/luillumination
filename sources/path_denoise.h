#pragma once

#include "sources/reference.h"

namespace research
{
    struct PathBuffers
    {
        lcompute::Image<float> raw, primary, position, normal, albedo;
        lcompute::Image<float> direct[2], indirect[2];
        lcompute::Buffer<luisa::uint4> counters;
        size_t counter_capacity = 1u;

        explicit PathBuffers(lcompute::Device &gpu)
        {
            counters = gpu.create_buffer<luisa::uint4>(1u);
        }

        void allocate_counters(lcompute::Device &gpu, size_t count)
        {
            if (count <= counter_capacity) return;
            counters = gpu.create_buffer<luisa::uint4>(count);
            counter_capacity = count;
        }

        void allocate_guides(lcompute::Device &gpu, luisa::uint2 size)
        {
            auto image = [&] { return gpu.create_image<float>(lcompute::PixelStorage::FLOAT4, size); };
            raw = image(); primary = image(); position = image(); normal = image(); albedo = image();
            for (int i = 0; i < 2; ++i) { direct[i] = image(); indirect[i] = image(); }
        }
    };

    static auto spatial_filter_shader(lcompute::Device &gpu, PathBuffers &buffers)
    {
        using namespace lcompute;
        auto &positions = buffers.position;
        auto &normals = buffers.normal;
        auto &albedos = buffers.albedo;
        return gpu.compile<2>([&](ImageFloat direct_in, ImageFloat indirect_in,
            ImageFloat direct_out, ImageFloat indirect_out, UInt step, Float pixel_angle) {
            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            auto center_p = positions->read(xy);
            auto center_n = normals->read(xy);
            auto center_a = albedos->read(xy).xyz();
            auto center_d = direct_in.read(xy);
            auto center_i = indirect_in.read(xy);
            Float4 result_d = center_d, result_i = center_i;
            UInt sample_step = max(step, 1u);
            Bool prefilter = step == 0u;
            if_(center_p.w > .5f, [&] {
                Float3 sum_d = make_float3(0.f), sum_i = make_float3(0.f);
                Float wd_sum = 0.f, wi_sum = 0.f, vd = 0.f, vi = 0.f;
                const auto lum = make_float3(.2126f, .7152f, .0722f);
                Float lum_d = dot(center_d.xyz(), lum), lum_i = dot(center_i.xyz(), lum);
                Float sigma_d = sqrt(max(center_d.w, 0.f));
                Float sigma_i = sqrt(max(center_i.w, 0.f));
                Float footprint = max(1e-5f, center_n.w * pixel_angle);
                // Compact 3x3 a-trous stencil. Direct light uses a tighter
                // luminance gate and is not filtered at the widest radius.
                for (int y = -1; y <= 1; ++y)
                {
                    for (int x = -1; x <= 1; ++x)
                    {
                        Int qx = cast<int>(xy.x) + x * cast<int>(sample_step);
                        Int qy = cast<int>(xy.y) + y * cast<int>(sample_step);
                        if_((qx >= 0) & (qy >= 0) & (qx < cast<int>(size.x)) & (qy < cast<int>(size.y)), [&] {
                            auto q = make_uint2(cast<uint32_t>(qx), cast<uint32_t>(qy));
                            auto p = positions->read(q);
                            auto n = normals->read(q);
                            auto a = albedos->read(q).xyz();
                            Float ndot = dot(center_n.xyz(), n.xyz());
                            Float plane = abs(dot(center_n.xyz(), p.xyz() - center_p.xyz()));
                            Float tolerance = footprint * (1.f + .5f * cast<float>(sample_step));
                            Float adiff = max(abs(a.x - center_a.x), max(abs(a.y - center_a.y), abs(a.z - center_a.z)));
                            if_((p.w > .5f) & (ndot > .85f) & (plane <= tolerance * 2.f) & (adiff <= .08f), [&] {
                                Float geometric = pow(max(ndot, 0.f), 32.f) * exp(-plane / max(tolerance, 1e-6f));
                                float kernel = float((x == 0 ? 2 : 1) * (y == 0 ? 2 : 1));
                                auto d = direct_in.read(q);
                                auto i = indirect_in.read(q);
                                Float dd = abs(dot(d.xyz(), lum) - lum_d);
                                Float di = abs(dot(i.xyz(), lum) - lum_i);
                                Float scale_d = 2.f * max(sigma_d, sqrt(max(d.w, 0.f))) + .02f * max(lum_d, .01f);
                                Float scale_i = 4.f * max(sigma_i, sqrt(max(i.w, 0.f))) + .04f * max(lum_i, .01f);
                                Float wd = kernel * geometric * exp(-dd / max(scale_d, 1e-5f));
                                Float wi = kernel * geometric * exp(-di / max(scale_i, 1e-5f));
                                sum_d += d.xyz() * wd; wd_sum += wd;
                                sum_i += i.xyz() * wi; wi_sum += wi;
                                if_(prefilter, [&] { vd += d.w * wd; vi += i.w * wi; })
                                    .else_([&] { vd += d.w * wd * wd; vi += i.w * wi * wi; });
                            });
                        });
                    }
                }
                if_(prefilter, [&] {
                    // Only smooth the uncertainty estimate, not the radiance.
                    if_(wd_sum > 0.f, [&] { result_d.w = vd / wd_sum; });
                    if_(wi_sum > 0.f, [&] { result_i.w = vi / wi_sum; });
                }).else_([&] {
                    Bool noisy_d = sigma_d > .005f + .02f * max(lum_d, 0.f);
                    Bool noisy_i = sigma_i > .003f + .015f * max(lum_i, 0.f);
                    if_((step < 4u) & noisy_d & (wd_sum > 0.f), [&] {
                        result_d = make_float4(sum_d / wd_sum, vd / (wd_sum * wd_sum));
                    });
                    if_(noisy_i & (wi_sum > 0.f), [&] {
                        result_i = make_float4(sum_i / wi_sum, vi / (wi_sum * wi_sum));
                    });
                });
            });
            direct_out.write(xy, result_d);
            indirect_out.write(xy, result_i);
        });
    }

    static auto compose_path_shader(lcompute::Device &gpu, PathBuffers &buffers)
    {
        using namespace lcompute;
        auto &raw = buffers.raw;
        auto &primary = buffers.primary;
        auto &positions = buffers.position;
        auto &albedos = buffers.albedo;
        return gpu.compile<2>([&](ImageFloat output, ImageFloat direct, ImageFloat indirect) {
            auto xy = dispatch_id().xy();
            Float3 result = raw->read(xy).xyz();
            if_(positions->read(xy).w > .5f, [&] {
                auto albedo = max(albedos->read(xy).xyz(), make_float3(.001f));
                result = primary->read(xy).xyz() +
                    albedo * (direct.read(xy).xyz() + indirect.read(xy).xyz());
            });
            output.write(xy, make_float4(max(result, make_float3(0.f)), 1.f));
        });
    }
}
