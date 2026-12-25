#!/bin/bash
# libdjvulibre as one shared library; djvu.decode and djvu.sexpr must share it
# (it keeps global state), so it is not linked statically.
set -eu

# the C++ runtime goes into the library (its C interface throws nothing outwards)
./configure --host=$HOST_TRIPLET --build=$BUILD_TRIPLET --prefix=$PREFIX \
    --enable-shared --disable-static --disable-xmltools --disable-desktopfiles \
    --without-jpeg --without-tiff \
    LDFLAGS="$LDFLAGS -Wl,-z,max-page-size=16384"
# libtool drops -static-libstdc++, so link the library by hand from its objects
make -C libdjvu -j $CPU_COUNT CXXFLAGS="${CXXFLAGS:-$CFLAGS} -O3 -fPIC" CFLAGS="$CFLAGS -O3 -fPIC" 
mkdir -p "$PREFIX/lib" "$PREFIX/include/libdjvu"
cxx=${CXX:-${CC/%clang/clang++}}
$cxx -shared -static-libstdc++ $LDFLAGS -Wl,-z,max-page-size=16384 -Wl,--exclude-libs,ALL \
    -Wl,-soname,libdjvulibre.so -o "$PREFIX/lib/libdjvulibre.so" libdjvu/.libs/*.o -lm
cp libdjvu/ddjvuapi.h libdjvu/miniexp.h "$PREFIX/include/libdjvu/"
