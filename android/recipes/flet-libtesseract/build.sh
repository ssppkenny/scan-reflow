#!/bin/bash
# libtesseract as one shared library with Leptonica inside. No image formats:
# the app hands over the page as raw gray pixels.
set -eu
version=1.87.0
sum=c73363397f96eb1295602bf44d708a994ad42046c791bf03ea0505d829bdb6a7
curl -fsSL -o leptonica.tar.gz https://github.com/DanBloomberg/leptonica/releases/download/$version/leptonica-$version.tar.gz
echo "$sum  leptonica.tar.gz" | shasum -a 256 -c -
tar xzf leptonica.tar.gz
common=(-G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_TOOLCHAIN_FILE=$NDK_ROOT/build/cmake/android.toolchain.cmake
    -DANDROID_ABI=$ANDROID_ABI -DANDROID_PLATFORM=$SDK_VERSION -DANDROID_STL=c++_static
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH)
local=$PWD/leptonica-install
env -u CFLAGS -u CXXFLAGS -u LDFLAGS cmake -S leptonica-$version -B build-lept "${common[@]}" \
    -DCMAKE_INSTALL_PREFIX=$local -DBUILD_SHARED_LIBS=OFF -DBUILD_PROG=OFF -DSW_BUILD=OFF \
    -DENABLE_ZLIB=OFF -DENABLE_PNG=OFF -DENABLE_GIF=OFF -DENABLE_JPEG=OFF -DENABLE_TIFF=OFF \
    -DENABLE_WEBP=OFF -DENABLE_OPENJPEG=OFF
env -u CFLAGS -u CXXFLAGS -u LDFLAGS cmake --build build-lept -j $CPU_COUNT --target install > lept.log 2>&1 || { tail -40 lept.log; exit 1; }
# Tesseract asks for the NDK's cpufeatures as a CMake package; the NDK has it as source
mkdir -p ndkcompat/lib/cmake/cpufeatures ndkcompat/include/ndk_compat
cat > ndkcompat/lib/cmake/cpufeatures/CpuFeaturesNdkCompatConfig.cmake <<CONFIG
if(NOT TARGET CpuFeatures::ndk_compat)
  add_library(ndk_compat STATIC $NDK_ROOT/sources/android/cpufeatures/cpu-features.c)
  target_include_directories(ndk_compat PUBLIC \$<BUILD_INTERFACE:$NDK_ROOT/sources/android/cpufeatures>)
  add_library(CpuFeatures::ndk_compat ALIAS ndk_compat)
endif()
CONFIG
env -u CFLAGS -u CXXFLAGS -u LDFLAGS cmake -S . -B build-tess "${common[@]}" \
    -DCpuFeaturesNdkCompat_DIR=$PWD/ndkcompat/lib/cmake/cpufeatures \
    -DLeptonica_DIR=$(dirname $(find $local -name LeptonicaConfig.cmake)) -DBUILD_SHARED_LIBS=ON \
    -DSW_BUILD=OFF -DBUILD_TRAINING_TOOLS=OFF -DBUILD_TESTS=OFF -DGRAPHICS_DISABLED=ON -DOPENMP_BUILD=OFF \
    -DDISABLE_CURL=ON -DDISABLE_ARCHIVE=ON -DDISABLE_TIFF=ON -DLEPT_TIFF_RESULT=1 -DLEPT_TIFF_RESULT__TRYRUN_OUTPUT= -DINSTALL_CONFIGS=OFF -DENABLE_LTO=OFF \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384 -Wl,--exclude-libs,ALL"
env -u CFLAGS -u CXXFLAGS -u LDFLAGS cmake --build build-tess -j $CPU_COUNT --target libtesseract > tess.log 2>&1 || { tail -60 tess.log; exit 1; }
mkdir -p "$PREFIX/lib" "$PREFIX/share"
cp "$(find build-tess -name 'libtesseract*.so' -type f | head -1)" "$PREFIX/lib/libtesseract.so"
rmdir "$PREFIX/share"
cp leptonica-$version/leptonica-license.txt LICENSE-leptonica.txt
