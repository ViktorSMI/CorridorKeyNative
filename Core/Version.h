#pragma once

#if defined(__has_include)
#if __has_include("BuildInfo.h")
#include "BuildInfo.h"
#endif
#endif

#ifndef CKN_VERSION_MAJOR
#define CKN_VERSION_MAJOR 0
#endif
#ifndef CKN_VERSION_MINOR
#define CKN_VERSION_MINOR 3
#endif
#ifndef CKN_VERSION_PATCH
#define CKN_VERSION_PATCH 0
#endif
#ifndef CKN_VERSION_STR
#define CKN_VERSION_STR "0.3.0"
#endif
#ifndef CKN_COMMIT_SHA
#define CKN_COMMIT_SHA "dev"
#endif
#ifndef CKN_GITHUB_REPO
#define CKN_GITHUB_REPO ""
#endif
