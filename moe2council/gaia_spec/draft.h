#pragma once
#include <ATen/ops/cat.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/index_select.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/silu.h>

// Called during graph construction. The target graph already projects its
// three taps through fc. Only the first draft input uses that target state.
static std::vector<at::Tensor> draft_k_steps_native(
        at::Tensor hidden, at::Tensor ids, at::Tensor pos, at::Tensor temperature,
        at::Tensor embed, at::Tensor mapping, at::Tensor positions, at::Tensor kv,
        at::Tensor cos_table, at::Tensor sin_table, std::vector<at::Tensor> norms,
        std::vector<std::vector<at::Tensor>> layers, bool legacy) {
    TORCH_CHECK(norms.size()==4 && layers.size()==8 && ids.numel()==4 && pos.numel()==3,
                "Invalid EAGLE-3 plan");
    auto linear = [&](int i, const at::Tensor& x) {
        const auto& p = layers[i];
        TORCH_CHECK(p.size()==3, "Expected packed weights, scales and output");
        project(x, p[0], p[1], p[2], false, legacy, std::nullopt);
        return p[2];
    };
    auto norm = [&](const at::Tensor& x, int i) {
        return at::rms_norm(x.to(at::kFloat), {H}, std::nullopt, 1e-6).to(at::kHalf).mul(norms[i]);
    };
    auto tokens = ids.view({4});
    auto cos = cos_table.index_select(0, pos);
    auto sin = sin_table.index_select(0, pos);
    std::vector<at::Tensor> probs;
    for (int j=0; j<3; ++j) {
        auto token = embed.index_select(0, tokens.narrow(0,j,1));
        auto x = at::cat({norm(token,0), norm(hidden,1)}, -1);
        auto rotate = [&](const at::Tensor& flat) {
            auto heads = flat.view({-1,1,D});
            auto halves = heads.chunk(2,-1);
            auto rotated = at::cat({halves[1].neg(), halves[0]}, -1);
            return heads.mul(cos[j]).add(rotated.mul(sin[j]));
        };
        auto index = pos.narrow(0,j,1);
        kv[0].index_copy_(1,index,rotate(linear(0,x)));
        kv[1].index_copy_(1,index,linear(1,x).view({8,1,D}));
        auto q = rotate(linear(2,x)).view({1,8,4,D});
        auto mask = positions.le(index).unsqueeze(0);
        auto context = at::scaled_dot_product_attention(q,kv.narrow(0,0,1),kv.narrow(0,1,1),mask);
        auto h = hidden.add(linear(3,context.reshape({1,Q})));
        auto y = norm(h,2);
        auto gate = at::silu(linear(4,y)).mul(linear(5,y));
        hidden = h.add(linear(6,gate));
        auto scores = linear(7,norm(hidden,3)).flatten();
        if (temperature.numel()) {
            auto prob = scores.to(at::kFloat).div(temperature).softmax(0);
            probs.push_back(prob);
            scores = prob.div(at::empty_like(prob).exponential_());
        }
        auto next = tokens.narrow(0,j+1,1);
        at::index_select_out(next,mapping,0,scores.argmax().view({1}));
    }
    return probs;
}
