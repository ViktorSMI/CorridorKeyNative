#pragma once
#include "Engine/Gpu/GpuContext.h"
#include <map>
#include <optional>
#include <tuple>

namespace ckn::layers {
struct AttentionLayout {
    size_t batch,frames,height,width,paddedHeight,paddedWidth,windowHeight,windowWidth;
    size_t windows() const;
    size_t tokens() const;
    auto operator<=>(const AttentionLayout&) const = default;
};
struct AttentionGroup {
    size_t firstHead,heads;
    AttentionLayout layout;
    size_t rotaryFrames,rotaryHeight,rotaryWidth;
    bool spatial;
    size_t shiftY,shiftX,realHeight,realWidth;
};
struct QueryKeyNormalization { GpuTensor query,key; size_t heads,headWidth; };
struct AttentionMask { GpuTensor regions,spans,order; };
class AttentionCache {
public:
    std::pair<GpuTensor,GpuTensor> rotary(GpuContext& gpu,size_t head,size_t frames,size_t height,size_t width,bool spatial);
    std::optional<AttentionMask> mask(GpuContext& gpu,const AttentionGroup& group);
    std::optional<AttentionMask> maskWindowRowSlice(GpuContext& gpu,const AttentionGroup& fullGroup,size_t firstWindowRow,size_t windowRowCount);
    GpuTensor ones(GpuContext& gpu);
    GpuTensor zeros(GpuContext& gpu);
private:
    std::map<std::tuple<size_t,size_t,size_t,size_t,bool>,std::pair<GpuTensor,GpuTensor>> rotary_;
    std::map<std::tuple<AttentionLayout,size_t,size_t,size_t,size_t>,std::optional<AttentionMask>> masks_;
    std::optional<GpuTensor> ones_,zeros_;
};
void attend(GpuContext& gpu,AttentionCache& cache,const GpuTensor& queryKeyValue,const GpuTensor& gate,const GpuTensor& output,
            const QueryKeyNormalization& normalization,AttentionGroup group);
void attendWithMask(GpuContext& gpu,AttentionCache& cache,const GpuTensor& queryKeyValue,const GpuTensor& gate,const GpuTensor& output,
                    const QueryKeyNormalization& normalization,AttentionGroup group,const std::optional<AttentionMask>& explicitMask);
GpuTensor visionAttention(GpuContext& gpu,const GpuTensor& queryKeyValue,size_t batch,size_t tokens,size_t heads,size_t headWidth,const GpuTensor& ones);
}
