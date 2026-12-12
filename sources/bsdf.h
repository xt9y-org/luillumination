#pragma once

#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>

namespace research::bsdf
{
    using namespace luisa::compute;

    struct Material {
        Float3 color;
        Float metallic, alpha;
    };

    static Material material(Float4 packed)
    {
        UInt bits = cast<uint32_t>(packed.w);
        Float roughness = cast<float>(bits >> 12u) / 4095.f;
        return {packed.xyz(), cast<float>(bits & 4095u) / 4095.f,
            max(roughness * roughness, .0025f)};
    }

    static Float3 fresnel(Float3 f0, Float cosine)
    {
        Float m = clamp(1.f - cosine, 0.f, 1.f);
        Float m2 = m * m;
        return f0 + (1.f - f0) * (m2 * m2 * m);
    }

    static Float distribution(Float alpha, Float nh)
    {
        Float a2 = alpha * alpha;
        Float t = nh * nh * (a2 - 1.f) + 1.f;
        return a2 / max(3.14159265359f * t * t, 1e-20f);
    }

    static Float smith(Float alpha, Float nv)
    {
        Float a2 = alpha * alpha;
        return 2.f * nv / max(nv + sqrt(a2 + (1.f - a2) * nv * nv), 1e-12f);
    }

    static Float specular_probability(const Material &m, Float nv)
    {
        Float3 f0 = lerp(make_float3(.04f), m.color, m.metallic);
        Float3 f = fresnel(f0, nv);
        Float lum = dot(f, make_float3(.2126f, .7152f, .0722f));
        return clamp(lerp(lum, 1.f, m.metallic), .1f, 1.f);
    }

    struct Evaluation {
        Float3 value = make_float3(0.f); // f * cos(theta_i)
        Float pdf = 0.f;                // solid angle mixture PDF
    };

    static Evaluation evaluate(const Material &m, Float3 n, Float3 wo, Float3 wi)
    {
        Evaluation result;
        Float nv = dot(n, wo), nl = dot(n, wi);
        Float3 hv = wo + wi;

        if_((nv > 0.f) & (nl > 0.f) & (dot(hv, hv) > 1e-16f), [&] {
            Float3 h = normalize(hv);
            Float nh = max(dot(n, h), 0.f);
            Float vh = max(dot(wo, h), 1e-8f);
            Float d = distribution(m.alpha, nh);
            Float g = smith(m.alpha, nv) * smith(m.alpha, nl);
            Float3 f = fresnel(lerp(make_float3(.04f), m.color, m.metallic), vh);
            Float3 diffuse = (1.f - f) * m.color * ((1.f - m.metallic) * .31830988618f);
            Float3 glossy = f * (d * g / max(4.f * nv * nl, 1e-12f));

            Float p = specular_probability(m, nv);
            result.value = (diffuse + glossy) * nl;
            result.pdf = (1.f - p) * nl * .31830988618f + p * d * nh / (4.f * vh);
        });

        return result;
    }

    struct Sample {
        Float3 direction = make_float3(0.f);
        Float3 weight = make_float3(0.f);
        Float pdf = 0.f;
    };

    static Sample sample(const Material &m, Float3 n, Float3 wo,
        Float choice, Float u, Float v)
    {
        Float3 axis = make_float3(0.f, 1.f, 0.f);
        if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });
        Float3 tangent = normalize(cross(axis, n));
        Float3 bitangent = cross(n, tangent);
        Float phi = 6.28318530718f * v;
        Float3 radial = tangent * cos(phi) + bitangent * sin(phi);
        Sample result;

        if_(choice < specular_probability(m, max(dot(n, wo), 0.f)), [&] {
            // GGX NDF sampling. Rejected below-horizon samples have zero
            // contribution; evaluate() uses the same unconditioned PDF.
            Float a2 = m.alpha * m.alpha;
            Float c = sqrt((1.f - u) / max(1.f + (a2 - 1.f) * u, 1e-12f));
            Float3 h = normalize(radial * sqrt(max(1.f - c * c, 0.f)) + n * c);
            result.direction = 2.f * dot(wo, h) * h - wo;
        }).else_([&] {
            result.direction = normalize(radial * sqrt(u) + n * sqrt(1.f - u));
        });

        auto e = evaluate(m, n, wo, result.direction);
        result.pdf = e.pdf;
        result.weight = e.value / max(e.pdf, 1e-20f);
        return result;
    }
}
