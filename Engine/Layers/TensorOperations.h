#pragma once
#include "Engine/Gpu/GpuContext.h"
#include <array>

namespace ckn::layers {
using Tensor = GpuTensor;
struct Convolution { size_t kernel, stride, padding; size_t out(size_t n) const; std::pair<size_t,size_t> inverse(size_t h,size_t w) const; };
struct Shift { size_t height, width, y = 0, x = 0; bool moved(size_t h,size_t w) const; static Shift none(size_t h,size_t w); };
enum class Activation { Silu, Gelu, GeluTanh };
struct Mix { Tensor norm, taps, bias, gamma; };
std::array<size_t,4> nhwc(const Tensor& tensor);
Tensor im2col(GpuContext& gpu,const Tensor& x,bool channelsLast,Convolution geometry);
Tensor im2colStrip(GpuContext& gpu,const Tensor& x,bool channelsLast,Convolution geometry,size_t firstOy,size_t stripOh);
void convolution(GpuContext& gpu,const Tensor& x,bool channelsLast,Convolution geometry,const Tensor& weights,const Tensor& bias,
                 const Tensor& output,size_t stride = 0,size_t offset = 0,bool accumulate = false);
Tensor pixelShuffle(GpuContext& gpu,const Tensor& x,size_t factor);
void pixelShuffleInto(GpuContext& gpu,const Tensor& x,const Tensor& output,size_t factor);
Tensor half(GpuContext& gpu,const Tensor& x);
Tensor activate(GpuContext& gpu,const Tensor& x,Activation kind,ScalarType type,size_t tail = 0);
void channelsLast(GpuContext& gpu,const Tensor& x,const Tensor& output,size_t stride,size_t offset);
void place(GpuContext& gpu,const Tensor& x,const Tensor& output,size_t stride,size_t offset,float scale);
void axpy(GpuContext& gpu,const Tensor& x,const Tensor& y,float scale);
void addScaled(GpuContext& gpu,const Tensor& x,const Tensor& y,const Tensor& scale);
void addGated(GpuContext& gpu,const Tensor& x,const Tensor& y,const Tensor& gate,size_t stride,size_t offset,size_t per = 0,size_t gateStride = 0);
Tensor normalize(GpuContext& gpu,const Tensor& x,const Tensor& weight,Shift shift);
Tensor normalizeStrip(GpuContext& gpu,const Tensor& x,const Tensor& weight,Shift shift,size_t gy0,size_t stripH);
Tensor normalizeModulated(GpuContext& gpu,const Tensor& x,const Tensor& weight,const Tensor& parameters,size_t per,size_t shift,size_t scale);
void unshiftAdd(GpuContext& gpu,const Tensor& x,const Tensor& add,Shift shift);
void unshiftAddStrip(GpuContext& gpu,const Tensor& x,const Tensor& add,Shift shift,size_t gy0,size_t stripH);
Tensor extractRowsBf16(GpuContext& gpu,const Tensor& src,size_t rowOffset,size_t outH);
Tensor extractRectBf16(GpuContext& gpu,const Tensor& src,size_t yOffset,size_t xOffset,size_t outH,size_t outW);
Tensor gatherRectF32(GpuContext& gpu,const Tensor& src,size_t y0,size_t x0,size_t sh,size_t sw);
void scatterAddRectF32(GpuContext& gpu,const Tensor& src,const Tensor& dst,size_t y0,size_t x0);
void scatterRectChannelsBf16(GpuContext& gpu,const Tensor& src,const Tensor& dst,size_t y0,size_t x0,size_t chStart,size_t chCount,bool copyTail);
Tensor swiglu(GpuContext& gpu,const Tensor& x);
Tensor localMix(GpuContext& gpu,Tensor x,const Mix& mix);
void depthwiseQkv(GpuContext& gpu,const Tensor& x,const Tensor& taps,const Tensor& bias,const Tensor& output);
}
