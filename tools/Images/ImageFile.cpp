#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <wincodec.h>
#include "ImageFile.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace ckn::image_file {
namespace {
void check(HRESULT status,const char* operation) { if(FAILED(status)) throw std::runtime_error(std::string(operation)+" (Windows "+std::to_string(uint32_t(status))+")"); }
template<class T> struct Com {
    T* value=nullptr;
    ~Com() { if(value) value->Release(); }
    T* operator->() const { return value; }
    T** put() { if(value) throw std::runtime_error("COM output already assigned"); return &value; }
};
struct Apartment {
    HRESULT status=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    Apartment() { if(status!=RPC_E_CHANGED_MODE) check(status,"Initialize Windows image codecs"); }
    ~Apartment() { if(SUCCEEDED(status)) CoUninitialize(); }
};
}
Frame read(const std::filesystem::path& file) {
    Apartment apartment; Com<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(factory.put())),"Create image decoder factory");
    Com<IWICBitmapDecoder> decoder; check(factory->CreateDecoderFromFilename(file.c_str(),nullptr,GENERIC_READ,WICDecodeMetadataCacheOnLoad,decoder.put()),"Read image");
    Com<IWICBitmapFrameDecode> source; check(decoder->GetFrame(0,source.put()),"Read image frame");
    UINT width=0,height=0; check(source->GetSize(&width,&height),"Read image dimensions");
    if(!width||!height||width>16384||height>16384) throw std::runtime_error("Validation image dimensions are invalid");
    Com<IWICFormatConverter> converter; check(factory->CreateFormatConverter(converter.put()),"Create pixel converter");
    check(converter->Initialize(source.value,GUID_WICPixelFormat32bppRGBA,WICBitmapDitherTypeNone,nullptr,0,WICBitmapPaletteTypeCustom),"Decode RGBA pixels");
    std::vector<BYTE> pixels(size_t(width)*height*4);
    check(converter->CopyPixels(nullptr,width*4,UINT(pixels.size()),pixels.data()),"Copy image pixels");
    Frame result{int(width),int(height),std::vector<float>(pixels.size())};
    for(size_t i=0;i<pixels.size();++i) result.rgba[i]=float(pixels[i])/255.f;
    return result;
}
void write(const std::filesystem::path& file,const Frame& frame,bool premultiplied) {
    frame.validate(); Apartment apartment; Com<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(factory.put())),"Create image encoder factory");
    Com<IWICStream> stream; check(factory->CreateStream(stream.put()),"Create PNG stream");
    check(stream->InitializeFromFilename(file.c_str(),GENERIC_WRITE),"Open PNG output");
    Com<IWICBitmapEncoder> encoder; check(factory->CreateEncoder(GUID_ContainerFormatPng,nullptr,encoder.put()),"Create PNG encoder");
    check(encoder->Initialize(stream.value,WICBitmapEncoderNoCache),"Initialize PNG output");
    Com<IWICBitmapFrameEncode> output; Com<IPropertyBag2> properties;
    check(encoder->CreateNewFrame(output.put(),properties.put()),"Create PNG frame");
    check(output->Initialize(properties.value),"Initialize PNG frame"); check(output->SetSize(UINT(frame.width),UINT(frame.height)),"Set PNG dimensions");
    WICPixelFormatGUID format=GUID_WICPixelFormat32bppBGRA;
    check(output->SetPixelFormat(&format),"Set PNG pixel format");
    const bool bgra=IsEqualGUID(format,GUID_WICPixelFormat32bppBGRA);
    if(!bgra&&!IsEqualGUID(format,GUID_WICPixelFormat32bppRGBA))
        throw std::runtime_error("PNG encoder did not accept a 32-bit format with alpha");
    std::vector<BYTE> pixels(frame.rgba.size());
    for(size_t i=0;i<pixels.size();i+=4) {
        float alpha=std::clamp(frame.rgba[i+3],0.f,1.f);
        for(size_t c=0;c<4;++c) {
            float value=frame.rgba[i+c];
            if(c<3&&premultiplied) value=alpha>1e-8f?value/alpha:0.f;
            const size_t channel=bgra&&c<3?2-c:c;
            pixels[i+channel]=BYTE(std::clamp(std::isfinite(value)?value:0.f,0.f,1.f)*255.f+0.5f);
        }
    }
    check(output->WritePixels(UINT(frame.height),UINT(frame.width)*4,UINT(pixels.size()),pixels.data()),"Encode PNG pixels");
    check(output->Commit(),"Finish PNG frame"); check(encoder->Commit(),"Finish PNG image");
}
}
