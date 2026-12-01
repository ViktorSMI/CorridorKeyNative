#pragma once
#include "Engine/Image/Image.h"
#include <filesystem>
namespace ckn::image_file {
Frame read(const std::filesystem::path& file);
void write(const std::filesystem::path& file,const Frame& frame,bool premultiplied);
}
