#include "arena.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <thread>
#include <stdexcept>

namespace {
// Qwen3 applies RMSNorm before RoPE. Use four symmetric levels with
// thresholds -1,0,1. Adjacent 32-component stripes share one byte per lane.
void pack(const uint16_t* key, uint8_t* dst) {
    for (int i = 0; i < 32; i += 8) {
        auto bits = _mm256_setzero_si256();
        for (int s = 3; s >= 0; --s) {
            auto x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(key + i + 32*s)));
            auto lo = _mm256_cmp_ps(x, _mm256_set1_ps(-1.f), _CMP_GE_OQ);
            auto mid = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GE_OQ);
            auto hi = _mm256_cmp_ps(x, _mm256_set1_ps(1.f), _CMP_GE_OQ);
            bits = _mm256_slli_epi32(bits, 2);
            for (auto mask : {lo,mid,hi})
                bits = _mm256_sub_epi32(bits, _mm256_castps_si256(mask));
        }
        auto words = _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits,1));
        _mm_storel_epi64((__m128i*)(dst+i), _mm_packus_epi16(words, words));
    }
}

// Positive scale and constant offset of each individual query's scores
// cancel in its top-K. No query or key compression in the attention path.
struct Query {
    __m256i stripe[4];
    explicit Query(const float* q) {
        float peak = 1.e-12f;
        for (int i=0; i<128; ++i) peak = std::max(peak, std::abs(q[i]));
        alignas(32) int8_t bytes[128];
        for (int i=0; i<128; ++i) bytes[i] = int8_t(std::round((q[i]/peak)*127));
        std::memcpy(stripe, bytes, sizeof(bytes));
    }
    int dot(const uint8_t* key) const {
        auto bits = _mm256_loadu_si256((const __m256i*)key);
        auto sums = _mm256_setzero_si256();
        for (int s=0; s<4; ++s) {
            auto code = _mm256_and_si256(bits, _mm256_set1_epi8(3));
            sums = _mm256_add_epi16(sums, _mm256_maddubs_epi16(code, stripe[s]));
            bits = _mm256_srli_epi16(bits,2);
        }
        auto pairs = _mm256_madd_epi16(sums, _mm256_set1_epi16(1));
        auto x = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs,1));
        x = _mm_add_epi32(x, _mm_srli_si128(x,8));
        return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_srli_si128(x,4)));
    }
};

// Scores fit in 17 signed bits (128*3*127 + 12000). A stale prediction
// may only increase work: if it undershoots K, use the entire cutoff bin.
void topk(const std::vector<int>& scores, int k, float* ema,
          std::vector<int>& order, std::vector<int>& tmp) {
    int hist[256] = {};
    int predicted = ema && std::isfinite(*ema) ? int(std::clamp(*ema,-65536.f,65535.f)) : -65536;
    int above = 0;
    for (int v : scores) {
        ++hist[(v+65536)>>9];
        above += v >= predicted;
    }
    int cut = 255, need = k;
    while (hist[cut] < need) need -= hist[cut--];
    int threshold = (cut<<9)-65536;
    if (above >= k) threshold = std::max(threshold, predicted);
    int n = 0;
    for (int p=0; p<int(scores.size()); ++p)
        if (scores[p] >= threshold) order[n++] = p;

    // Stable linear radix refinement preserves the original page-id tie
    // break and exact rank round-robin across the four independent queries.
    for (int shift : {0, 8, 16}) {
        int offsets[256] = {};
        auto bin = [&](int p) { return ((65535-scores[p]) >> shift) & 255; };
        for (int i=0; i<n; ++i) ++offsets[bin(order[i])];
        int sum = 0;
        for (int& v : offsets) { int count = v; v = sum; sum += count; }
        for (int i=0; i<n; ++i) tmp[offsets[bin(order[i])]++] = order[i];
        order.swap(tmp);
    }
    if (ema) {
        float kth = float(scores[order[k-1]]);
        *ema = std::isfinite(*ema) ? .8f * *ema + .2f*kth : kth;
    }
}

// Mean per-channel temporal variance on the original FP16 key page.
float variance(const uint16_t* key, int page) {
    __m256 total = _mm256_setzero_ps();
    for (int d=0; d<128; d+=8) {
        auto sum = _mm256_setzero_ps(), sq = sum;
        for (int t=0; t<page; ++t) {
            auto x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(key+t*128+d)));
            sum = _mm256_add_ps(sum,x);
            sq = _mm256_add_ps(sq,_mm256_mul_ps(x,x));
        }
        total = _mm256_add_ps(total, _mm256_sub_ps(sq,
            _mm256_mul_ps(_mm256_mul_ps(sum,sum),_mm256_set1_ps(1.f/page))));
    }
    float values[8];
    _mm256_storeu_ps(values,total);
    return std::accumulate(values,values+8,0.f);
}
}

void pack_range(const uint16_t* chart, uint8_t* index, int layers, int heads,
                int capacity, int start, int stop) {
    for (int job=0; job<layers*heads; ++job) {
        size_t bank = 2*(job/heads)*heads + job%heads;
        for (int t=start; t<stop; ++t)
            pack(chart+(bank*capacity+t)*128, index+(job*capacity+t)*32);
    }
}

// Layer zero is context independent before RoPE. Compare incoming key
// probes in the candidate's rotary frame, using only the packed index.
// Two heads and a small mismatch tolerance accommodate FP16 rounding.
int find_focus(const uint16_t* chart, uint8_t* index, const float* probes,
               const float* rope, int heads, int capacity, int first, int stop, int count) {
    for (int h=0; h<std::min(heads,2); ++h)
        for (int t=first; t<stop; ++t)
            pack(chart+(h*capacity+t)*128, index+(h*capacity+t)*32);
    std::vector<int> unique;
    for (int p=0; p<count; ++p) {
        int match = -1;
        for (int t=first; t<stop; ++t) {
            auto cs = rope+t*128;
            bool same = true;
            for (int h=0; h<std::min(heads,2); ++h) {
                auto key = probes+(p*heads+h)*128;
                alignas(32) uint16_t rotated[128];
                for (int j=0; j<64; j+=8) {
                    auto a = _mm256_loadu_ps(key+j), b = _mm256_loadu_ps(key+j+64);
                    auto c = _mm256_loadu_ps(cs+j), s = _mm256_loadu_ps(cs+j+64);
                    auto x = _mm256_sub_ps(_mm256_mul_ps(a,c), _mm256_mul_ps(b,s));
                    auto y = _mm256_add_ps(_mm256_mul_ps(b,c), _mm256_mul_ps(a,s));
                    _mm_store_si128((__m128i*)(rotated+j), _mm256_cvtps_ph(x,0));
                    _mm_store_si128((__m128i*)(rotated+j+64), _mm256_cvtps_ph(y,0));
                }
                uint8_t code[32];
                pack(rotated,code);
                auto equal = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)code),
                    _mm256_loadu_si256((const __m256i*)(index+(h*capacity+t)*32)));
                if (_mm_popcnt_u32(_mm256_movemask_epi8(equal)) < 28) {
                    same = false;
                    break;
                }
            }
            if (!same) continue;
            if (match >= 0) { match = -1; break; }
            match = t;
        }
        if (match >= 0) unique.push_back(match);
    }
    // Ambiguous or scattered matches leave retrieval entirely to Q.K.
    if (unique.empty()) return -1;
    auto range = std::minmax_element(unique.begin(), unique.end());
    return *range.second-*range.first < 128 ? unique.front() : -1;
}

int scan(const uint16_t* chart, uint8_t* index, const float* queries,
          uint16_t* staging, int* selected, int layers, int heads, int capacity,
          int indexed, int length, int first, int stop, int page, int k,
          int query_count, int threads, int focus, float* ema,
          const int* resident, int64_t* slots, int stride, int pins, int retained) {
    std::atomic<int> next{0}, misses{0};
    std::exception_ptr failure;
    std::mutex guard;
    auto worker = [&]() {
        try {
            int pages = (stop-first)/page;
            std::vector<int> scores(pages), order(pages), tmp(pages), ranks(query_count*k);
            std::vector<int> slot(pages), wanted(k);
            std::vector<float> var(pages);
            std::vector<uint8_t> seen(pages), used(k);
            for (;;) {
                int job = next++;
                if (job >= layers*heads) return;
                int bank = 2*(job/heads)*heads + job%heads;
                auto key = chart + size_t(bank)*capacity*128;
                auto packed = index + job*capacity*32;
                for (int t=indexed; t<length; ++t)
                    pack(key+t*128, packed+t*32);

                // Keep independent rankings for each GQA query, including each
                // query position in the prompt tail. Never pool key vectors.
                for (int i=0; i<query_count; ++i) {
                    Query q(queries + (job*query_count+i)*128);
                    for (int p=0; p<pages; ++p) {
                        int best = -100000;
                        for (int t=0; t<page; ++t)
                            best = std::max(best, q.dot(packed+(first+p*page+t)*32));
                        // Prefer nearby context around a unique key match.
                        // Each head still ranks all pages with its own Q.K.
                        int distance = std::abs(first+p*page+page/2-focus);
                        int prior = focus < 0 ? 0 : std::max(0, 12000-6000*distance/(k*page));
                        scores[p] = best + prior;
                    }
                    topk(scores, k, ema ? ema+job*query_count+i : nullptr, order, tmp);
                    for (int r=0; r<k; ++r) ranks[r*query_count+i] = order[r];
                }
                std::fill(seen.begin(), seen.end(), 0);
                std::fill(used.begin(), used.end(), 0);
                std::fill(slot.begin(), slot.end(), -1);
                if (resident) {
                    for (int r=0; r<k; ++r) {
                        int start = resident[job*k+r];
                        if (start == -1 && r >= retained) continue;
                        if (start < first || start >= stop || (start-first)%page)
                            throw std::invalid_argument("Invalid resident page");
                        int p = (start-first)/page;
                        if (slot[p] != -1) throw std::invalid_argument("Duplicate resident page");
                        slot[p] = r;
                        if (r < retained) { seen[p] = 1; wanted[r] = p; }
                    }
                }
                int count = retained;
                if (pins > retained) {
                    for (int p=0; p<pages; ++p)
                        var[p] = seen[p] ? -INFINITY : variance(key+(first+p*page)*128,page);
                    while (count < pins) {
                        int p = int(std::max_element(var.begin(),var.end())-var.begin());
                        wanted[count++] = p;
                        seen[p] = 1;
                        var[p] = -INFINITY;
                    }
                }
                for (int p : ranks) {
                    if (count == k) break;
                    if (!seen[p]) { wanted[count++] = p; seen[p] = 1; }
                }
                // Reserve every hit before choosing victims. Pinned slots are
                // established at cold start and cannot be reassigned.
                int* ids = selected + job*k;
                for (int p : wanted) {
                    if (slot[p] < 0) continue;
                    used[slot[p]] = 1;
                    ids[slot[p]] = first+p*page;
                }
                int free = 0;
                for (int p : wanted) {
                    if (slot[p] >= 0) continue;
                    while (used[free]) ++free;
                    int start = first+p*page;
                    ids[free] = start;
                    int pos = slots ? misses.fetch_add(2) : 0;
                    if (staging) for (int kv=0; kv<2; ++kv) {
                        int b = bank+kv*heads;
                        int dst = slots ? pos+kv : b*k+free;
                        if (slots) slots[dst] = b*stride+free;
                        std::memcpy(staging+size_t(dst)*page*128,
                            chart+(size_t(b)*capacity+start)*128, page*128*sizeof(uint16_t));
                    }
                    ++free;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(guard);
            failure = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int i=1; i<threads; ++i) pool.emplace_back(worker);
        worker();
    } catch (...) {
        for (auto& t : pool) t.join();
        throw;
    }
    for (auto& t : pool) t.join();
    if (failure) std::rethrow_exception(failure);
    return slots ? misses.load() : layers*heads*k*2;
}
