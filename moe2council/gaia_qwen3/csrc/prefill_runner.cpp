#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/Functions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "decode.h"
#include "prefill_w4a16_mma.h"

using at::Tensor;
using Tensors = std::vector<Tensor>;
void unpack4(const void*, const void*, void*, int, cudaStream_t);
void prefill_norm(const void*,const void*,void*,int,cudaStream_t);
void rotate_kv(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,
               int,int,int,int,int,int,int,void*,cudaStream_t);

static void check(const Tensor& t, int64_t size, at::ScalarType type=at::kHalf) {
    TORCH_CHECK(t.device()==c10::cuda::getCurrentCUDAStream().device() &&
        t.scalar_type()==type && t.is_contiguous() && t.numel()==size &&
        uintptr_t(t.data_ptr())%16==0, "Invalid prefill buffer of size ",size);
}

static void project(const Tensor& x, const Tensor& w, const Tensor& scales, Tensor out,
                    const Tensor& scratch, cudaStream_t stream) {
    int m=x.size(0), k=x.size(1), n=out.size(1);
    if (!scratch.defined()) {
        Projections p={{w.data_ptr()},{scales.data_ptr()},{out.data_ptr()},{n}};
        C10_CUDA_CHECK(prefill_mma(x.data_ptr(),p,m,k,stream));
        return;
    }
    auto matrix=scratch.narrow(0,0,n*k).view({n,k});
    unpack4(w.data_ptr(),scales.data_ptr(),matrix.data_ptr(),n*k,stream);
    for (int j=0;j<m;j+=256) {
        auto y=out.narrow(0,j,std::min(256,m-j));
        at::mm_out(y,x.narrow(0,j,y.size(0)),matrix.t());
    }
}

static Tensor norm(const Tensor& h, const Tensor& w, bool fused) {
    if (fused && h.size(0)%4==0 && h.size(0)>=128) {
        auto out=at::empty_like(h);
        prefill_norm(h.data_ptr(),w.data_ptr(),out.data_ptr(),h.size(0),c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    auto x = h.to(at::kFloat);
    auto scale = x.square().mean(-1,true).add_(1.e-6).rsqrt_();
    return x.mul_(scale).to(at::kHalf).mul_(w);
}

struct Prefill {
    std::vector<Tensors> weights;
    Tensors banks;
    Tensor chart, factors, down, scratch;
    int anchors, window, capacity;
    c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();

    Prefill(std::vector<Tensors> layers, Tensors kv, Tensor host, Tensor rings, Tensor last,
            int a, int w, int n) : weights(std::move(layers)), banks(std::move(kv)),
            chart(host), factors(rings), down(last), anchors(a), window(w), capacity(n) {
        TORCH_CHECK(weights.size()==L && banks.size()==2*L && n>0 && n<=32768 &&
                    a>=0 && a<=32768 && (w==0 || (w>=256 && w<=32768)), "Invalid cache layout");
        if (w) {
            TORCH_CHECK(chart.sizes()==at::IntArrayRef({L,2,8,n,D}) &&
                        chart.scalar_type()==at::kHalf && chart.is_contiguous(), "Invalid chart");
            if (chart.is_cuda()) check(chart,int64_t(L)*2*KV*n);
            else TORCH_CHECK(chart.device().is_cpu() && chart.is_pinned(),"Expected pinned chart");
        }
        for (auto& bank:banks) check(bank,KV*(w?a+w:n));
        for (auto& r:weights) {
            TORCH_CHECK(r.size()==18,"Expected 7 packed projections");
            for (int i=0;i<4;i++) check(r[i],i<2?H:D);
            int i=4;
            for (int size:{H*Q,H*KV,H*KV,Q*H,H*FF,H*FF,FF*H}) {
                check(r[i++],size/2,at::kByte);
                check(r[i++],size/64);
            }
        }
        scratch = at::empty({512*(2*Q+2*KV+2*FF+H)},banks[0].options());
    }

    Tensor run(Tensor h, Tensor cos, Tensor sin, int start, Tensors masks,
               std::vector<int> active, py::dict taps, py::object trace, bool fused,
               Tensors deep) {
        int m=h.size(0);
        TORCH_CHECK(stream==c10::cuda::getCurrentCUDAStream() && h.dim()==2 && h.size(1)==H &&
                    m>=5 && m<=512 && start>=0 && start<=capacity-m && active.size()==L &&
                    masks.size()==(m+255)/256, "Invalid prefill block");
        check(h,m*H); check(cos,m*D); check(sin,m*D);
        if (!deep.empty()) {
            TORCH_CHECK(deep.size()==2);
            check(deep[0],L*8*FF); check(deep[1],L*8*H);
        }
        bool profile=!trace.is_none(), hooks=taps.size()!=0;
        py::gil_scoped_release release;
        auto mark=[&](const char* label) {
            if (profile) { py::gil_scoped_acquire lock; trace(label); }
        };
        // Ragged tails can select a different cuBLAS reduction order.
        int tail=m%256;
        Tensor expansion;
        if (!fused || (tail && tail<193 && m!=128))
            expansion=at::empty({H*FF},scratch.options());
        int offset=0;
        auto tile=[&](int cols) {
            auto t=scratch.narrow(0,offset,m*cols).view({m,cols});
            offset+=m*cols;
            return t;
        };
        auto q=tile(Q),k=tile(KV),v=tile(KV),context=tile(Q),gate=tile(FF),up=tile(FF),delta=tile(H);
        for (int i=0;i<L;++i) {
            auto& r=weights[i];
            auto linear=[&](const Tensor& x, int idx, std::initializer_list<Tensor> outputs) {
                Projections p={};
                int j=0;
                for (auto& out:outputs) {
                    if (expansion.defined() || m==128) {
                        project(x,r[idx],r[idx+1],out,expansion,stream.stream());
                    } else {
                        p.weights[j]=r[idx].data_ptr();
                        p.scales[j]=r[idx+1].data_ptr();
                        p.outputs[j]=out.data_ptr();
                        p.cols[j++]=out.size(1);
                    }
                    idx+=2;
                }
                if (j) C10_CUDA_CHECK(prefill_mma(x.data_ptr(),p,m,x.size(1),stream.stream()));
            };
            Tensor x;
            if (hooks && (i==1 || i==2 || i==18 || i==33)) {
                py::gil_scoped_acquire lock;
                py::int_ index(i);
                if (taps.contains(index))
                    x=taps[index](h.unsqueeze(0)).cast<Tensor>().view({m,H});
            }
            if (!x.defined()) x=norm(h,r[0],fused);
            check(x,m*H);
            mark("qkv");
            linear(x,4,{q,k,v});
            auto key=banks[2*i].view({window?8:capacity,window?anchors+window:8,D});
            auto value=banks[2*i+1].view_as(key);
            if (!window) { key=key.transpose(0,1); value=value.transpose(0,1); }
            // Publish one legacy attention tile at a time, even for paired GEMMs.
            for (int j=0;j<m;j+=256) {
                mark("rope_kv");
                int count=std::min(256,m-j), pos=start+j;
                int width=std::min<int>(pos+count,key.size(1));
                auto host=window ? chart[i] : Tensor();
                rotate_kv(q[j].data_ptr(),k[j].data_ptr(),v[j].data_ptr(),r[2].data_ptr(),r[3].data_ptr(),
                    cos[j].data_ptr(),sin[j].data_ptr(),key.data_ptr(),value.data_ptr(),
                    window && host.is_cuda()?host.data_ptr():nullptr,key.stride(0),key.stride(1),
                    pos,anchors,window,capacity,count,fused ? gate.data_ptr() : nullptr,stream.stream());
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                if (window && !host.is_cuda()) {
                    for (int t=pos;t<pos+count;) {
                        int slot=t<anchors?t:anchors+(t-anchors)%window;
                        int len=std::min(pos+count-t,anchors+window-slot);
                        for (int b=0;b<2;++b)
                            C10_CUDA_CHECK(cudaMemcpy2DAsync(host[b][0][t].data_ptr(),capacity*256,
                                (b?value:key)[0][slot].data_ptr(),(anchors+window)*256,len*256,8,
                                cudaMemcpyDeviceToHost,stream.stream()));
                        t+=len;
                    }
                }
                mark("attention");
                auto keys=key.narrow(1,0,width).unsqueeze(0);
                auto values=value.narrow(1,0,width).unsqueeze(0);
                Tensor out;
                if (fused) {
                    // Reuse the idle gate tile for grouped Q. The sm75 efficient
                    // attention kernel tiles K/V and keeps an online softmax.
                    auto query=gate.view(-1).narrow(0,0,count*Q).view({1,8,count*4,D});
                    out=std::get<0>(at::_scaled_dot_product_efficient_attention(
                        query,keys,values,masks[j/256],false));
                } else {
                    auto query=q.narrow(0,j,count).view({1,count,8,4,D}).transpose(1,2)
                                .reshape({1,8,count*4,D});
                    out=at::scaled_dot_product_attention(query,keys,values,masks[j/256]);
                }
                context.narrow(0,j,count).view({count,8,4,D}).copy_(
                    out.view({8,count,4,D}).transpose(0,1));
            }
            mark("o");
            linear(context,10,{delta});
            mark("other");
            h=h.add(delta);
            x=norm(h,r[1],fused);
            mark("gate_up");
            linear(x,12,{gate,up});
            mark("other");
            at::silu_(gate).mul_(up);
            mark("down");
            linear(gate,16,{delta});
            if (!deep.empty()) delta.addmm_(gate.mm(deep[0][i].t()),deep[1][i]);
            mark("other");
            if (active[i]) {
                auto lhs=active[i]<0 ? at::mm(gate,down.t()) : at::mm(x,factors[i][0].t());
                delta.addmm_(lhs,factors[i][1]);
            }
            h=h.add(delta);
        }
        return h;
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("benchmark_projection", [](Tensor x, Tensor w, Tensor scales, Tensor out,
                                      std::optional<Tensor> scratch) {
        TORCH_CHECK(x.dim()==2 && out.dim()==2 && out.size(0)==x.size(0) &&
                    x.size(0)>=5 && x.size(0)<=512 && x.size(1)>0 && x.size(1)<=FF &&
                    out.size(1)>0 && out.size(1)<=FF && x.size(1)%64==0 && out.size(1)%128==0);
        auto size=x.size(1)*out.size(1);
        check(x,x.numel()); check(out,out.numel());
        check(w,size/2,at::kByte); check(scales,size/64);
        if (scratch) check(*scratch,size);
        project(x,w,scales,out,scratch.value_or(Tensor()),c10::cuda::getCurrentCUDAStream());
    });
    py::class_<Prefill>(m,"Prefill")
        .def(py::init<std::vector<Tensors>,Tensors,Tensor,Tensor,Tensor,int,int,int>())
        .def("run",&Prefill::run);
}
