"""Windowed reads from trusted single-band public prediction TIFFs using libtiff."""
import ctypes as c
import ctypes.util
import os

import numpy as np


class TiledMap:
    dtype = np.dtype("u1")

    def __init__(self, path):
        link = ctypes.util.find_library("tiff")
        if not link:
            raise RuntimeError("Install libtiff or use a uint8 .npy map")
        lib = self.lib = c.CDLL(link)
        ptr, u32, u16 = c.c_void_p, c.c_uint32, c.c_uint16
        for name, result, args in (
                ("TIFFOpen", ptr, [c.c_char_p, c.c_char_p]),
                ("TIFFClose", None, [ptr]),
                ("TIFFIsTiled", c.c_int, [ptr]),
                ("TIFFGetFieldDefaulted", c.c_int, [ptr, u32]),
                ("TIFFTileSize64", c.c_uint64, [ptr]),
                ("TIFFComputeTile", u32, [ptr, u32, u32, u32, u16]),
                ("TIFFReadEncodedTile", c.c_ssize_t, [ptr, u32, ptr, c.c_ssize_t])):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = result, args
        handle = self.handle = lib.TIFFOpen(os.fsencode(path), b"rm")
        if not handle:
            raise OSError("Could not read TIFF")

        def field(tag, kind=u16):
            v = kind()
            if not lib.TIFFGetFieldDefaulted(handle, tag, c.byref(v)):
                raise ValueError(f"Missing TIFF field {tag}")
            return v.value

        self.cache = {}
        try:
            if not lib.TIFFIsTiled(handle) or any(field(tag)!=expected for tag, expected in
                    ((258,8), (277,1), (262,1), (274,1), (339,1))):
                raise ValueError("Require tiled, unsigned 8-bit, single-band, top-left, black-zero TIFF")
            self.shape = (field(257,u32), field(256,u32))
            h, w = self.tile = (field(323,u32), field(322,u32))
            if (min(*self.shape,h,w)<1 or max(h,w)>1024 or
                    lib.TIFFTileSize64(handle)!=h*w):
                raise ValueError("Expected positive dimensions and tiles up to 1024 square")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def close(self):
        if self.handle:
            self.lib.TIFFClose(self.handle)
            self.handle = None
            self.cache.clear()

    def __exit__(self, *exc):
        self.close()

    def _get(self, y, x):
        number = self.lib.TIFFComputeTile(self.handle,x,y,0,0)
        if number not in self.cache:
            if len(self.cache) >= 4:
                del self.cache[next(iter(self.cache))]
            a = np.empty(self.tile, self.dtype)
            if self.lib.TIFFReadEncodedTile(self.handle,number,a.ctypes.data,a.nbytes)!=a.nbytes:
                raise OSError("Unreadable TIFF tile")
            self.cache[number] = a
        return self.cache[number]

    def __getitem__(self, key):
        if not self.handle:
            raise ValueError("Closed TIFF")
        if not isinstance(key,tuple) or len(key)!=2 or any(
                not isinstance(k,slice) or k.step not in (1,None) for k in key):
            raise ValueError("Expected two contiguous slices")
        (y,b,_),(x,r,_) = [k.indices(n) for k,n in zip(key,self.shape)]
        if max(b-y,r-x)>4096:
            raise ValueError("Read smaller windows")
        a = np.empty((max(0,b-y),max(0,r-x)),self.dtype)
        h,w = self.tile
        for i in range(y//h*h,b,h):
            for j in range(x//w*w,r,w):
                top,left = max(y,i),max(x,j)
                bottom,right = min(b,i+h),min(r,j+w)
                a[top-y:bottom-y,left-x:right-x] = self._get(i,j)[top-i:bottom-i,left-j:right-j]
        return a
