#include <torch/csrc/utils/pybind.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "decode.h"

namespace {
using Tensor = at::Tensor;
using Stream = cudaStream_t;

template<typename T=F16>
T* buffer(const Tensor& t, int64_t length, at::ScalarType type=at::kHalf) {
    TORCH_CHECK(t.device()==c10::cuda::getCurrentCUDAStream().device() &&
                t.is_contiguous() && t.scalar_type()==type && t.numel()==length &&
                uintptr_t(t.data_ptr())%16==0, "Invalid CUDA decode buffer, expected ",
                length," aligned contiguous elements of type ",type);
    return static_cast<T*>(t.data_ptr());
}

int width(const Tensor& t, int cols) {
    auto m=t.numel()/cols;
    TORCH_CHECK(m>=1 && m<=4 && t.size(-1)==cols,"Expected 1-4 decode rows");
    return int(m);
}

struct Projection {
    const unsigned char* w;
    const F16* scale;
    int n, rows;
    void operator()(const F16* x, F16* y, int m, Stream s) const {
        launch(x,w,scale,y,m,n,rows,s,true,false);
    }
};

struct Layer {
    Projection q,k,v,o,gate,up,down;
    F16 *input,*post,*qw,*kw,*tap=nullptr;
    Ring ring;
    Bank bank;
};

// Bind the optional down-projection slot before graph capture. The two ATen
// operations below become graph nodes and never dispatch on the host at replay.
struct Decode {
    std::vector<Tensor> owned;
    Tensor deep_a,deep_b,z,y;
    int device,m;
    float eps;
    Layer layers[L];
    F16 *h,*x,*q,*k,*v,*context,*delta,*gate,*up,*final_norm,*workspace;
    float *table,*tmp;
    int64_t* pos;

    Decode(py::dict args,py::list weights,py::list banks,int capacity,float epsilon)
        : device(c10::cuda::getCurrentCUDAStream().device_index()), eps(epsilon) {
        TORCH_CHECK(capacity>=1 && capacity<=32768 && weights.size()==L,
                    "Expected Qwen3-4B layers and native context");
        auto get=[&](py::handle obj) -> const Tensor& {
            owned.emplace_back(obj.cast<Tensor>());
            return owned.back();
        };
        auto tensor=[&](const char* name) -> const Tensor& { return get(args[name]); };
        auto scratch=[&](const char* name,int cols) { return buffer(tensor(name),m*cols); };
        m=width(tensor("h"),H);
        h=scratch("h",H); x=scratch("x",H);
        q=scratch("q",Q); k=scratch("k",KV); v=scratch("v",KV);
        context=scratch("context",Q); delta=scratch("delta",H);
        gate=scratch("gate",FF); up=scratch("up",FF);
        if (args.contains("deep_a")) {
            deep_a=tensor("deep_a").view({L,8,FF});
            deep_b=tensor("deep_b").view({L,8,H});
            buffer(deep_a,L*8*FF); buffer(deep_b,L*8*H);
            z=tensor("gate").view({m,FF});
            y=tensor("delta").view({m,H});
        }
        workspace=m==4 ? scratch("workspace",FF) : nullptr;
        final_norm=buffer(tensor("norm"),H);
        table=buffer<float>(tensor("rope"),capacity*D,at::kFloat);
        pos=buffer<int64_t>(tensor("pos"),m,at::kLong);
        auto taps=args.contains("taps") ? scratch("taps",3*H) : nullptr;
        auto active=buffer<int>(tensor("active"),L,at::kInt);
        const auto& factors=tensor("factors");
        int64_t rank=factors.size(2);
        TORCH_CHECK(rank>0 && rank<=INT_MAX/FF, "Invalid residual rank");
        auto ptr=buffer(factors,L*2*rank*H);
        auto down=buffer(tensor("down"),rank*FF);

        Bank b{};
        b.capacity=capacity;
        if (banks.empty()) {
            auto zone=[&](const char* name,int& n) {
                const auto& t=tensor(name);
                TORCH_CHECK(t.size(3)>0 && t.size(3)<=32768,"Invalid bank width");
                n=int(t.size(3));
                return buffer(t,L*2LL*n*KV);
            };
            b.local=zone("local",b.local_size);
            b.spot=zone("spot",b.spot_size);
            b.key=buffer(tensor("staged"),L*2*4*KV);
            b.value=b.key+4*KV;
            b.queries=buffer<float>(tensor("queries"),L*m*Q,at::kFloat);
            b.slots=buffer<int64_t>(tensor("slots"),capacity,at::kLong);
            b.published=buffer<int64_t>(tensor("published"),1,at::kLong);
            if (args.contains("tail")) {
                b.tail=zone("tail",b.tail_size);
                b.bias=buffer<float>(tensor("bias"),L*8*b.tail_size,at::kFloat);
            }
        } else {
            TORCH_CHECK(banks.size()==L*2,"Expected 72 static banks");
        }
        tmp=buffer<float>(tensor("partials"),m*32*b.tiles()*(D+4),at::kFloat);
        for (int i=0;i<L;i++) {
            auto& l=layers[i];
            py::list w=weights[i].cast<py::list>();
            TORCH_CHECK(w.size()==18,"Missing layer weights");
            int j=0;
            auto weight=[&](int n) { return buffer(get(w[j++]),n); };
            auto projection=[&](int n,int rows) {
                auto bytes=buffer<unsigned char>(get(w[j++]),n*rows/2,at::kByte);
                return Projection{bytes,weight(n*rows/64),n,rows};
            };
            l.input=weight(H); l.post=weight(H); l.qw=weight(D); l.kw=weight(D);
            l.q=projection(H,Q); l.k=projection(H,KV); l.v=projection(H,KV);
            l.o=projection(Q,H); l.gate=projection(H,FF); l.up=projection(H,FF);
            l.down=projection(FF,H);
            l.ring={active+i,ptr,ptr+rank*H,down,x,gate};
            ptr+=2*rank*H;
            if (taps && (i==1 || i==17 || i==32)) {
                l.tap=taps;
                taps+=H;
            }
            if (!b.local) {
                b.key=buffer(get(banks[i*2]),capacity*KV);
                b.value=buffer(get(banks[i*2+1]),capacity*KV);
            }
            l.bank=b;
            if (b.local && i+1<L) {
                b.local+=2*b.local_size*KV; b.spot+=2*b.spot_size*KV;
                b.key+=8*KV; b.value+=8*KV;
                b.queries+=m*Q;
                if (b.tail) { b.tail+=2*b.tail_size*KV; b.bias+=8*b.tail_size; }
            }
        }
    }

    void forward_decode_native() const {
        auto stream=c10::cuda::getCurrentCUDAStream();
        TORCH_CHECK(stream.device_index()==device,"Wrong CUDA device");
        Stream s=stream.stream();
        auto input=[&](F16* src,int n) {
            if (!workspace) return src;
            prepare_four(src,workspace,n,s);
            return workspace;
        };
        add_norm(h,nullptr,layers[0].input,x,m,eps,s);
        for (int i=0;i<L;i++) {
            const auto& l=layers[i];
            auto a=input(x,H);
            l.q(a,q,m,s); l.k(a,k,m,s); l.v(a,v,m,s);
            rotate_kv(q,k,v,l.qw,l.kw,table,pos,l.bank,m,eps,s);
            attend(q,context,tmp,pos,l.bank,m,s);
            l.o(input(context,Q),delta,m,s);
            add_norm(h,delta,l.post,x,m,eps,s);
            auto b=input(x,H);
            l.gate(b,gate,m,s); l.up(b,up,m,s);
            swiglu(gate,up,m,s);
            l.down(input(gate,FF),delta,m,s);
            if (deep_a.defined()) y.addmm_(z.mm(deep_a[i].t()),deep_b[i]);
            auto next=i+1<L ? layers[i+1].input : final_norm;
            add_norm(h,delta,next,x,m,eps,s,l.ring,l.tap);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};
} // namespace

void bind_decode(py::module_& mod) {
    py::class_<Decode>(mod,"Decode")
        .def(py::init<py::dict,py::list,py::list,int,float>())
        .def("forward_decode_native",&Decode::forward_decode_native);

    mod.def("fused_add_rms_norm",[](Tensor h,Tensor d,Tensor w,Tensor out,float eps) {
        int m=width(h,H);
        add_norm(buffer(h,m*H),buffer(d,m*H),buffer(w,H),buffer(out,m*H),
                 m,eps,c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    mod.def("fused_silu_mul",[](Tensor g,Tensor u) {
        int m=width(g,FF);
        swiglu(buffer(g,m*FF),buffer(u,m*FF),m,c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    mod.def("fused_qk_norm_rope_kv",[](Tensor q,Tensor k,Tensor v,Tensor qw,Tensor kw,
                                       Tensor rope,Tensor pos,Tensor keys,Tensor vals,float eps) {
        int m=width(q,Q);
        TORCH_CHECK(rope.size(0)>0 && rope.size(0)<=32768,"Invalid rotary table");
        Bank b{};
        b.capacity=int(rope.size(0));
        b.key=buffer(keys,b.capacity*KV); b.value=buffer(vals,b.capacity*KV);
        rotate_kv(buffer(q,m*Q),buffer(k,m*KV),buffer(v,m*KV),buffer(qw,D),buffer(kw,D),
                  buffer<float>(rope,b.capacity*D,at::kFloat),buffer<int64_t>(pos,m,at::kLong),
                  b,m,eps,c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}
