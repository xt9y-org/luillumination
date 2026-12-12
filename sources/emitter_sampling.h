#pragma once

#include "sources/software_scene.h"

namespace research
{
    struct SphericalEmitter
    {
        lcompute::Float3 a, b, c;
        lcompute::Float omega, cosine, sine;
        lcompute::Bool usable;
    };

    static SphericalEmitter emitter_sphere(lcompute::Float3 point,
        lcompute::Float3 a, lcompute::Float3 b, lcompute::Float3 c)
    {
        using namespace lcompute;
        Float3 va = a - point, vb = b - point, vc = c - point;
        Float la = length(va), lb = length(vb), lc = length(vc);
        va /= max(la, 1e-12f); vb /= max(lb, 1e-12f); vc /= max(lc, 1e-12f);
        Float3 ab = cross(va, vb), ca = cross(vc, va);
        Float nab = length(ab), nca = length(ca);
        Float cosine = clamp(-dot(ab, ca) / max(nab * nca, 1e-20f), -1.f, 1.f);
        Float sine = sqrt(max(1.f - cosine * cosine, 0.f));
        Float omega = 2.f * atan2(abs(dot(va, cross(vb, vc))),
            1.f + dot(va, vb) + dot(vb, vc) + dot(vc, va));
        Bool usable = (omega > .02f) & (omega < 5.5f) & (sine > 1e-4f) &
            (nab > 1e-5f) & (nca > 1e-5f) & (min(la, min(lb, lc)) > 1e-7f);
        return {va, vb, vc, omega, cosine, sine, usable};
    }

    // Uniform solid-angle sampling of a spherical triangle (Arvo, 1995).
    // For narrow or numerically degenerate projected triangles, use uniform
    // area sampling. The same geometry-only decision is made in the PDF.
    static auto sample_emitter(SoftwareScene &scene, lcompute::UInt id,
        lcompute::Float3 point, lcompute::Float u, lcompute::Float v, lcompute::Bool solid)
    {
        using namespace lcompute;
        auto a = scene.vertices->read(id * 3u).xyz();
        auto b = scene.vertices->read(id * 3u + 1u).xyz();
        auto c = scene.vertices->read(id * 3u + 2u).xyz();
        auto na = scene.normals->read(id);
        Float r = sqrt(u);
        Float3 target = a + (b - a) * (r * (1.f - v)) + (c - a) * (r * v);
        Float3 delta = target - point;
        Float distance2 = dot(delta, delta);
        Float cosine = abs(dot(na.xyz(), delta / max(sqrt(distance2), 1e-12f)));
        Float pdf = distance2 / max(na.w * cosine, 1e-30f);
        if_(solid, [&] {
            auto s = emitter_sphere(point, a, b, c);
            if_(s.usable, [&] {
                Float angle = 3.14159265359f + clamp(u, 1e-7f, .9999999f) * s.omega;
                Float sp = sin(angle) * s.cosine - cos(angle) * s.sine;
                Float cp = cos(angle) * s.cosine + sin(angle) * s.sine;
                Float k1 = cp + s.cosine;
                Float k2 = sp - s.sine * dot(s.a, s.b);
                Float denom = (k2 * sp + k1 * cp) * s.sine;
                Float cos_b = 1.f;
                if_(abs(denom) > 1e-15f, [&] {
                    cos_b = clamp((k2 + (k2 * cp - k1 * sp) * s.cosine) / denom, -1.f, 1.f);
                });
                Float3 tangent = s.c - s.a * dot(s.a, s.c);
                Float3 cprime = s.a * cos_b + tangent / max(length(tangent), 1e-12f) *
                    sqrt(max(1.f - cos_b * cos_b, 0.f));
                Float cos_theta = clamp(1.f - v * (1.f - dot(cprime, s.b)), -1.f, 1.f);
                tangent = cprime - s.b * dot(cprime, s.b);
                Float3 ray = s.b * cos_theta + tangent / max(length(tangent), 1e-12f) *
                    sqrt(max(1.f - cos_theta * cos_theta, 0.f));
                auto e1 = b - a, e2 = c - a;
                auto cross_e = cross(ray, e2);
                Float det = dot(e1, cross_e);
                Float b1 = 0.f, b2 = 0.f;
                if_(abs(det) > 1e-20f, [&] {
                    auto offset = point - a;
                    b1 = clamp(dot(offset, cross_e) / det, 0.f, 1.f);
                    b2 = clamp(dot(ray, cross(offset, e1)) / det, 0.f, 1.f);
                    Float normalizer = max(b1 + b2, 1.f);
                    b1 /= normalizer; b2 /= normalizer;
                });
                target = a + e1 * b1 + e2 * b2;
                pdf = 1.f / s.omega;
            });
        });
        return std::pair{target, pdf};
    }

    static lcompute::Float emitter_pdf(SoftwareScene &scene, lcompute::UInt id,
        lcompute::Float3 point, lcompute::Float3 hit, lcompute::Bool solid)
    {
        using namespace lcompute;
        auto na = scene.normals->read(id);
        auto delta = hit - point;
        Float d2 = dot(delta, delta);
        Float cosine = abs(dot(na.xyz(), delta / max(sqrt(d2), 1e-12f)));
        Float pdf = d2 / max(na.w * cosine, 1e-30f);
        if_(solid, [&] {
            auto s = emitter_sphere(point, scene.vertices->read(id * 3u).xyz(),
                scene.vertices->read(id * 3u + 1u).xyz(), scene.vertices->read(id * 3u + 2u).xyz());
            if_(s.usable, [&] { pdf = 1.f / s.omega; });
        });
        return pdf;
    }

    static lcompute::Float3 sample_cosine(lcompute::Float3 n, lcompute::Float u, lcompute::Float v)
    {
        using namespace lcompute;
        Float r = sqrt(u), phi = 6.28318530718f * v;
        Float3 axis = make_float3(0.f, 1.f, 0.f);
        if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });
        auto tangent = normalize(cross(axis, n));
        auto bitangent = cross(n, tangent);
        return normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) +
            n * sqrt(max(0.f, 1.f - r * r)));
    }
}
