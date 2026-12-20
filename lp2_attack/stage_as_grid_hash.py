"""Stage AS: 5-algorithm digest census, 2D base-60 grid readings, RC4/modern ciphers, and LP2 keystream checks."""

from __future__ import annotations

import argparse
import bz2
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import lzma
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import time
from typing import Any
import zlib

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from . import common

STAGE_ID = "stage_as_grid_hash"
THRESHOLD_LOG_LR = 30.0
STAGE_Y_DISTINCT_THRESHOLD = 120
RC4_DROP_COUNTS: tuple[int, ...] = (0, 256, 512, 768, 1024, 3072, 3301)
CENSUS_ALGOS: tuple[str, ...] = ("sha512", "sha3_512", "keccak_512", "blake2b_512", "whirlpool")
WINDOW_ALGOS: tuple[str, ...] = ("sha256", "sha1", "md5")

_KECCAK_RC: tuple[int, ...] = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _keccak_f1600(s: list[int]) -> None:
    """Apply the 24-round Keccak-f[1600] permutation in-place on 25 64-bit lanes."""
    s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24 = s
    mask = _MASK64
    for rc in _KECCAK_RC:
        c0 = s0 ^ s5 ^ s10 ^ s15 ^ s20
        c1 = s1 ^ s6 ^ s11 ^ s16 ^ s21
        c2 = s2 ^ s7 ^ s12 ^ s17 ^ s22
        c3 = s3 ^ s8 ^ s13 ^ s18 ^ s23
        c4 = s4 ^ s9 ^ s14 ^ s19 ^ s24

        d0 = c4 ^ (((c1 << 1) | (c1 >> 63)) & mask)
        d1 = c0 ^ (((c2 << 1) | (c2 >> 63)) & mask)
        d2 = c1 ^ (((c3 << 1) | (c3 >> 63)) & mask)
        d3 = c2 ^ (((c4 << 1) | (c4 >> 63)) & mask)
        d4 = c3 ^ (((c0 << 1) | (c0 >> 63)) & mask)

        b0 = s0 ^ d0
        t = s1 ^ d1; b10 = ((t << 1) | (t >> 63)) & mask
        t = s2 ^ d2; b20 = ((t << 62) | (t >> 2)) & mask
        t = s3 ^ d3; b5 = ((t << 28) | (t >> 36)) & mask
        t = s4 ^ d4; b15 = ((t << 27) | (t >> 37)) & mask
        t = s5 ^ d0; b16 = ((t << 36) | (t >> 28)) & mask
        t = s6 ^ d1; b1 = ((t << 44) | (t >> 20)) & mask
        t = s7 ^ d2; b11 = ((t << 6) | (t >> 58)) & mask
        t = s8 ^ d3; b21 = ((t << 55) | (t >> 9)) & mask
        t = s9 ^ d4; b6 = ((t << 20) | (t >> 44)) & mask
        t = s10 ^ d0; b7 = ((t << 3) | (t >> 61)) & mask
        t = s11 ^ d1; b17 = ((t << 10) | (t >> 54)) & mask
        t = s12 ^ d2; b2 = ((t << 43) | (t >> 21)) & mask
        t = s13 ^ d3; b12 = ((t << 25) | (t >> 39)) & mask
        t = s14 ^ d4; b22 = ((t << 39) | (t >> 25)) & mask
        t = s15 ^ d0; b23 = ((t << 41) | (t >> 23)) & mask
        t = s16 ^ d1; b8 = ((t << 45) | (t >> 19)) & mask
        t = s17 ^ d2; b18 = ((t << 15) | (t >> 49)) & mask
        t = s18 ^ d3; b3 = ((t << 21) | (t >> 43)) & mask
        t = s19 ^ d4; b13 = ((t << 8) | (t >> 56)) & mask
        t = s20 ^ d0; b14 = ((t << 18) | (t >> 46)) & mask
        t = s21 ^ d1; b24 = ((t << 2) | (t >> 62)) & mask
        t = s22 ^ d2; b9 = ((t << 61) | (t >> 3)) & mask
        t = s23 ^ d3; b19 = ((t << 56) | (t >> 8)) & mask
        t = s24 ^ d4; b4 = ((t << 14) | (t >> 50)) & mask

        s0 = (b0 ^ ((~b1) & b2)) ^ rc
        s1 = b1 ^ ((~b2) & b3); s2 = b2 ^ ((~b3) & b4); s3 = b3 ^ ((~b4) & b0); s4 = b4 ^ ((~b0) & b1)
        s5 = b5 ^ ((~b6) & b7); s6 = b6 ^ ((~b7) & b8); s7 = b7 ^ ((~b8) & b9); s8 = b8 ^ ((~b9) & b5); s9 = b9 ^ ((~b5) & b6)
        s10 = b10 ^ ((~b11) & b12); s11 = b11 ^ ((~b12) & b13); s12 = b12 ^ ((~b13) & b14); s13 = b13 ^ ((~b14) & b10); s14 = b14 ^ ((~b10) & b11)
        s15 = b15 ^ ((~b16) & b17); s16 = b16 ^ ((~b17) & b18); s17 = b17 ^ ((~b18) & b19); s18 = b18 ^ ((~b19) & b15); s19 = b19 ^ ((~b15) & b16)
        s20 = b20 ^ ((~b21) & b22); s21 = b21 ^ ((~b22) & b23); s22 = b22 ^ ((~b23) & b24); s23 = b23 ^ ((~b24) & b20); s24 = b24 ^ ((~b20) & b21)
    s[:] = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24)


def keccak_512(data: bytes) -> bytes:
    """Compute pre-2015 Keccak-512 digest (domain separation pad 0x01, rate 72 bytes)."""
    rate = 72
    rem = len(data) % rate
    pad_len = rate - rem
    pad = bytearray(pad_len)
    pad[0] = 0x01
    pad[-1] |= 0x80
    padded = data + bytes(pad)

    state = [0] * 25
    for w0, w1, w2, w3, w4, w5, w6, w7, w8 in struct.iter_unpack("<9Q", padded):
        state[0] ^= w0
        state[1] ^= w1
        state[2] ^= w2
        state[3] ^= w3
        state[4] ^= w4
        state[5] ^= w5
        state[6] ^= w6
        state[7] ^= w7
        state[8] ^= w8
        _keccak_f1600(state)

    return struct.pack("<8Q", *state[:8])


def _build_whirlpool_tables() -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Build ISO/IEC 10118-3 Whirlpool lookup tables and round constants."""
    e_box = (0x1, 0xB, 0x9, 0xC, 0xD, 0x6, 0xF, 0x3, 0xE, 0x8, 0x7, 0x4, 0xA, 0x2, 0x5, 0x0)
    e_inv = (0xF, 0x0, 0xD, 0x7, 0xB, 0xE, 0x5, 0xA, 0x9, 0x2, 0xC, 0x1, 0x3, 0x4, 0x8, 0x6)
    r_box = (0x7, 0xC, 0xB, 0xD, 0xE, 0x4, 0x9, 0xF, 0x6, 0x3, 0x8, 0xA, 0x2, 0x5, 0x1, 0x0)
    sbox = [0] * 256
    for u in range(256):
        x1 = e_box[u >> 4]
        x2 = e_inv[u & 0xF]
        ro = r_box[x1 ^ x2]
        sbox[u] = (e_box[x1 ^ ro] << 4) | e_inv[x2 ^ ro]

    def gf_mul(a: int, b: int) -> int:
        res = 0
        for _ in range(8):
            if b & 1:
                res ^= a
            hi = a & 0x80
            a = (a << 1) & 0xFF
            if hi:
                a ^= 0x1D
            b >>= 1
        return res

    circ = (1, 1, 4, 1, 8, 5, 2, 9)
    tables: list[list[int]] = [[0] * 256 for _ in range(8)]
    for x in range(256):
        sx = sbox[x]
        vals = [gf_mul(sx, c) for c in circ]
        for k in range(8):
            word = 0
            for j in range(8):
                word = (word << 8) | vals[(j - k) & 7]
            tables[k][x] = word

    rcs = []
    for r in range(1, 11):
        word = 0
        for j in range(8):
            word = (word << 8) | sbox[8 * (r - 1) + j]
        rcs.append(word)

    return tuple(tuple(t) for t in tables), tuple(rcs)


_WP_TABLES, _WP_RC = _build_whirlpool_tables()


def whirlpool_512(data: bytes) -> bytes:
    """Compute ISO/IEC 10118-3 Whirlpool 512-bit digest."""
    bitlen = len(data) * 8
    pad_len = (32 - (len(data) + 1) % 64) % 64
    padded = data + b"\x80" + (b"\x00" * pad_len) + bitlen.to_bytes(32, "big")

    h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = 0
    c0, c1, c2, c3, c4, c5, c6, c7 = _WP_TABLES
    for m0, m1, m2, m3, m4, m5, m6, m7 in struct.iter_unpack(">8Q", padded):
        k0, k1, k2, k3, k4, k5, k6, k7 = h0, h1, h2, h3, h4, h5, h6, h7
        s0, s1, s2, s3, s4, s5, s6, s7 = (
            m0 ^ k0, m1 ^ k1, m2 ^ k2, m3 ^ k3,
            m4 ^ k4, m5 ^ k5, m6 ^ k6, m7 ^ k7,
        )
        for rc in _WP_RC:
            nk0 = (
                c0[(k0 >> 56) & 255] ^ c1[(k7 >> 48) & 255] ^ c2[(k6 >> 40) & 255] ^ c3[(k5 >> 32) & 255]
                ^ c4[(k4 >> 24) & 255] ^ c5[(k3 >> 16) & 255] ^ c6[(k2 >> 8) & 255] ^ c7[k1 & 255] ^ rc
            )
            nk1 = (
                c0[(k1 >> 56) & 255] ^ c1[(k0 >> 48) & 255] ^ c2[(k7 >> 40) & 255] ^ c3[(k6 >> 32) & 255]
                ^ c4[(k5 >> 24) & 255] ^ c5[(k4 >> 16) & 255] ^ c6[(k3 >> 8) & 255] ^ c7[k2 & 255]
            )
            nk2 = (
                c0[(k2 >> 56) & 255] ^ c1[(k1 >> 48) & 255] ^ c2[(k0 >> 40) & 255] ^ c3[(k7 >> 32) & 255]
                ^ c4[(k6 >> 24) & 255] ^ c5[(k5 >> 16) & 255] ^ c6[(k4 >> 8) & 255] ^ c7[k3 & 255]
            )
            nk3 = (
                c0[(k3 >> 56) & 255] ^ c1[(k2 >> 48) & 255] ^ c2[(k1 >> 40) & 255] ^ c3[(k0 >> 32) & 255]
                ^ c4[(k7 >> 24) & 255] ^ c5[(k6 >> 16) & 255] ^ c6[(k5 >> 8) & 255] ^ c7[k4 & 255]
            )
            nk4 = (
                c0[(k4 >> 56) & 255] ^ c1[(k3 >> 48) & 255] ^ c2[(k2 >> 40) & 255] ^ c3[(k1 >> 32) & 255]
                ^ c4[(k0 >> 24) & 255] ^ c5[(k7 >> 16) & 255] ^ c6[(k6 >> 8) & 255] ^ c7[k5 & 255]
            )
            nk5 = (
                c0[(k5 >> 56) & 255] ^ c1[(k4 >> 48) & 255] ^ c2[(k3 >> 40) & 255] ^ c3[(k2 >> 32) & 255]
                ^ c4[(k1 >> 24) & 255] ^ c5[(k0 >> 16) & 255] ^ c6[(k7 >> 8) & 255] ^ c7[k6 & 255]
            )
            nk6 = (
                c0[(k6 >> 56) & 255] ^ c1[(k5 >> 48) & 255] ^ c2[(k4 >> 40) & 255] ^ c3[(k3 >> 32) & 255]
                ^ c4[(k2 >> 24) & 255] ^ c5[(k1 >> 16) & 255] ^ c6[(k0 >> 8) & 255] ^ c7[k7 & 255]
            )
            nk7 = (
                c0[(k7 >> 56) & 255] ^ c1[(k6 >> 48) & 255] ^ c2[(k5 >> 40) & 255] ^ c3[(k4 >> 32) & 255]
                ^ c4[(k3 >> 24) & 255] ^ c5[(k2 >> 16) & 255] ^ c6[(k1 >> 8) & 255] ^ c7[k0 & 255]
            )
            k0, k1, k2, k3, k4, k5, k6, k7 = nk0, nk1, nk2, nk3, nk4, nk5, nk6, nk7

            ns0 = (
                c0[(s0 >> 56) & 255] ^ c1[(s7 >> 48) & 255] ^ c2[(s6 >> 40) & 255] ^ c3[(s5 >> 32) & 255]
                ^ c4[(s4 >> 24) & 255] ^ c5[(s3 >> 16) & 255] ^ c6[(s2 >> 8) & 255] ^ c7[s1 & 255] ^ k0
            )
            ns1 = (
                c0[(s1 >> 56) & 255] ^ c1[(s0 >> 48) & 255] ^ c2[(s7 >> 40) & 255] ^ c3[(s6 >> 32) & 255]
                ^ c4[(s5 >> 24) & 255] ^ c5[(s4 >> 16) & 255] ^ c6[(s3 >> 8) & 255] ^ c7[s2 & 255] ^ k1
            )
            ns2 = (
                c0[(s2 >> 56) & 255] ^ c1[(s1 >> 48) & 255] ^ c2[(s0 >> 40) & 255] ^ c3[(s7 >> 32) & 255]
                ^ c4[(s6 >> 24) & 255] ^ c5[(s5 >> 16) & 255] ^ c6[(s4 >> 8) & 255] ^ c7[s3 & 255] ^ k2
            )
            ns3 = (
                c0[(s3 >> 56) & 255] ^ c1[(s2 >> 48) & 255] ^ c2[(s1 >> 40) & 255] ^ c3[(s0 >> 32) & 255]
                ^ c4[(s7 >> 24) & 255] ^ c5[(s6 >> 16) & 255] ^ c6[(s5 >> 8) & 255] ^ c7[s4 & 255] ^ k3
            )
            ns4 = (
                c0[(s4 >> 56) & 255] ^ c1[(s3 >> 48) & 255] ^ c2[(s2 >> 40) & 255] ^ c3[(s1 >> 32) & 255]
                ^ c4[(s0 >> 24) & 255] ^ c5[(s7 >> 16) & 255] ^ c6[(s6 >> 8) & 255] ^ c7[s5 & 255] ^ k4
            )
            ns5 = (
                c0[(s5 >> 56) & 255] ^ c1[(s4 >> 48) & 255] ^ c2[(s3 >> 40) & 255] ^ c3[(s2 >> 32) & 255]
                ^ c4[(s1 >> 24) & 255] ^ c5[(s0 >> 16) & 255] ^ c6[(s7 >> 8) & 255] ^ c7[s6 & 255] ^ k5
            )
            ns6 = (
                c0[(s6 >> 56) & 255] ^ c1[(s5 >> 48) & 255] ^ c2[(s4 >> 40) & 255] ^ c3[(s3 >> 32) & 255]
                ^ c4[(s2 >> 24) & 255] ^ c5[(s1 >> 16) & 255] ^ c6[(s0 >> 8) & 255] ^ c7[s7 & 255] ^ k6
            )
            ns7 = (
                c0[(s7 >> 56) & 255] ^ c1[(s6 >> 48) & 255] ^ c2[(s5 >> 40) & 255] ^ c3[(s4 >> 32) & 255]
                ^ c4[(s3 >> 24) & 255] ^ c5[(s2 >> 16) & 255] ^ c6[(s1 >> 8) & 255] ^ c7[s0 & 255] ^ k7
            )
            s0, s1, s2, s3, s4, s5, s6, s7 = ns0, ns1, ns2, ns3, ns4, ns5, ns6, ns7
        h0 ^= s0 ^ m0; h1 ^= s1 ^ m1; h2 ^= s2 ^ m2; h3 ^= s3 ^ m3
        h4 ^= s4 ^ m4; h5 ^= s5 ^ m5; h6 ^= s6 ^ m6; h7 ^= s7 ^ m7

    return struct.pack(">8Q", h0, h1, h2, h3, h4, h5, h6, h7)


def rc4_crypt(key: bytes, data: bytes, drop: int = 0) -> bytes:
    """Apply standard RC4 stream cipher with optional keystream drop count."""
    if not key:
        raise ValueError("RC4 key must not be empty")
    if drop < 0:
        raise ValueError("RC4 drop must be non-negative")

    klen = len(key)
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % klen]) & 0xFF
        s[i], s[j] = s[j], s[i]

    i = 0
    j = 0
    for _ in range(drop):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]

    out = bytearray(len(data))
    for idx, b in enumerate(data):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        out[idx] = b ^ s[(s[i] + s[j]) & 0xFF]
    return bytes(out)


def _spiral_indices(rows: int, cols: int, clockwise: bool = True) -> list[int]:
    """Generate spiral traversal indices over a rows x cols matrix."""
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    out: list[int] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                out.append(top * cols + c)
            top += 1
            for r in range(top, bottom + 1):
                out.append(r * cols + right)
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    out.append(bottom * cols + c)
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    out.append(r * cols + left)
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                out.append(r * cols + left)
            left += 1
            for c in range(left, right + 1):
                out.append(bottom * cols + c)
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    out.append(r * cols + right)
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    out.append(top * cols + c)
                top += 1
    return out


def _diagonal_indices(rows: int, cols: int, anti: bool = True) -> list[int]:
    """Generate diagonal traversal indices over a rows x cols matrix."""
    out: list[int] = []
    if anti:
        for s in range(rows + cols - 1):
            for r in range(max(0, s - cols + 1), min(rows, s + 1)):
                out.append(r * cols + (s - r))
    else:
        for d in range(-(cols - 1), rows):
            for r in range(max(0, d), min(rows, rows + d)):
                c = r - d
                if 0 <= c < cols:
                    out.append(r * cols + c)
    return out


def _hilbert_d2xy(n: int, d: int) -> tuple[int, int]:
    """Convert Hilbert curve index d in [0, n*n) to (x, y) coordinates."""
    x = 0
    y = 0
    t = d
    s = 1
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def _morton_indices_16x16(transpose: bool = False) -> list[int]:
    """Generate 16x16 Morton Z-order traversal indices."""
    out: list[int] = []
    for z in range(256):
        x = ((z & 1) | ((z >> 1) & 2) | ((z >> 2) & 4) | ((z >> 3) & 8))
        y = (((z >> 1) & 1) | ((z >> 2) & 2) | ((z >> 3) & 4) | ((z >> 4) & 8))
        if transpose:
            x, y = y, x
        out.append(y * 16 + x)
    return out


def _hilbert_indices_16x16(transpose: bool = False) -> list[int]:
    """Generate 16x16 order-4 Hilbert curve traversal indices."""
    out: list[int] = []
    for d in range(256):
        x, y = _hilbert_d2xy(16, d)
        if transpose:
            x, y = y, x
        out.append(y * 16 + x)
    return out


def _gather(raw: bytes, indices: Sequence[int]) -> bytes:
    return bytes(raw[i] for i in indices)


def grid_2d_readings(grid_256: Sequence[int]) -> dict[str, bytes]:
    """Generate >= 36 2D readings (flips, snakes, spirals, diagonals, Morton, Hilbert, strides, bit planes, base-60)."""
    if len(grid_256) != 256:
        raise ValueError(f"Expected 256 grid entries, got {len(grid_256)}")
    raw = bytes(int(v) & 0xFF for v in grid_256)

    readings: dict[str, bytes] = {}

    # 32x8 standard & flips
    readings["row_major_32x8"] = raw
    readings["row_major_32x8_rev"] = raw[::-1]
    col_32x8 = [r * 8 + c for c in range(8) for r in range(32)]
    readings["col_major_32x8"] = _gather(raw, col_32x8)
    readings["col_major_32x8_rev"] = readings["col_major_32x8"][::-1]
    readings["flip_h_32x8"] = _gather(raw, [r * 8 + (7 - c) for r in range(32) for c in range(8)])
    readings["flip_v_32x8"] = _gather(raw, [(31 - r) * 8 + c for r in range(32) for c in range(8)])
    readings["col_major_32x8_flip_h"] = _gather(raw, [r * 8 + c for c in range(7, -1, -1) for r in range(32)])
    readings["col_major_32x8_flip_v"] = _gather(raw, [r * 8 + c for c in range(8) for r in range(31, -1, -1)])

    # 32x8 snakes (boustrophedon)
    readings["snake_row_32x8"] = _gather(
        raw, [r * 8 + (c if r % 2 == 0 else 7 - c) for r in range(32) for c in range(8)]
    )
    readings["snake_row_32x8_alt"] = _gather(
        raw, [r * 8 + (7 - c if r % 2 == 0 else c) for r in range(32) for c in range(8)]
    )
    readings["snake_col_32x8"] = _gather(
        raw, [(r if c % 2 == 0 else 31 - r) * 8 + c for c in range(8) for r in range(32)]
    )
    readings["snake_col_32x8_alt"] = _gather(
        raw, [(31 - r if c % 2 == 0 else r) * 8 + c for c in range(8) for r in range(32)]
    )

    # 32x8 spirals & diagonals
    readings["spiral_cw_32x8"] = _gather(raw, _spiral_indices(32, 8, clockwise=True))
    readings["spiral_ccw_32x8"] = _gather(raw, _spiral_indices(32, 8, clockwise=False))
    readings["diag_anti_32x8"] = _gather(raw, _diagonal_indices(32, 8, anti=True))
    readings["diag_main_32x8"] = _gather(raw, _diagonal_indices(32, 8, anti=False))

    # 16x16 flips, rotations, snakes, spirals, diagonals
    readings["flip_h_16x16"] = _gather(raw, [r * 16 + (15 - c) for r in range(16) for c in range(16)])
    readings["flip_v_16x16"] = _gather(raw, [(15 - r) * 16 + c for r in range(16) for c in range(16)])
    readings["col_major_16x16"] = _gather(raw, [r * 16 + c for c in range(16) for r in range(16)])
    readings["col_major_16x16_rev"] = readings["col_major_16x16"][::-1]
    readings["rot90_16x16"] = _gather(raw, [(15 - r) * 16 + c for c in range(16) for r in range(16)])
    readings["rot270_16x16"] = _gather(raw, [r * 16 + (15 - c) for c in range(16) for r in range(16)])
    readings["snake_row_16x16"] = _gather(
        raw, [r * 16 + (c if r % 2 == 0 else 15 - c) for r in range(16) for c in range(16)]
    )
    readings["snake_col_16x16"] = _gather(
        raw, [(r if c % 2 == 0 else 15 - r) * 16 + c for c in range(16) for r in range(16)]
    )
    readings["spiral_cw_16x16"] = _gather(raw, _spiral_indices(16, 16, clockwise=True))
    readings["spiral_ccw_16x16"] = _gather(raw, _spiral_indices(16, 16, clockwise=False))
    readings["diag_anti_16x16"] = _gather(raw, _diagonal_indices(16, 16, anti=True))
    readings["diag_main_16x16"] = _gather(raw, _diagonal_indices(16, 16, anti=False))

    # 16x16 Morton & Hilbert space-filling curves
    readings["morton_z_16x16"] = _gather(raw, _morton_indices_16x16(transpose=False))
    readings["morton_n_16x16"] = _gather(raw, _morton_indices_16x16(transpose=True))
    readings["hilbert_16x16"] = _gather(raw, _hilbert_indices_16x16(transpose=False))
    readings["hilbert_t_16x16"] = _gather(raw, _hilbert_indices_16x16(transpose=True))

    # 8x32 alternative aspect ratio
    readings["col_major_8x32"] = _gather(raw, [r * 32 + c for c in range(32) for r in range(8)])
    readings["snake_row_8x32"] = _gather(
        raw, [r * 32 + (c if r % 2 == 0 else 31 - c) for r in range(8) for c in range(32)]
    )

    # Coprime strides mod 256
    for stride in (3, 5, 17, 31, 61, 127):
        readings[f"stride_{stride}"] = _gather(raw, [(stride * i) % 256 for i in range(256)])

    # Bit-plane readings (8 planes x 32 bytes each = 256 bytes)
    for order_name, bit_order in (("msb", range(7, -1, -1)), ("lsb", range(8))):
        packed = bytearray()
        for bit in bit_order:
            for base in range(0, 256, 8):
                val = 0
                for j in range(8):
                    val = (val << 1) | ((raw[base + j] >> bit) & 1)
                packed.append(val)
        readings[f"bit_planes_{order_name}_32x8"] = bytes(packed)

    readings["bit_reverse_bytes"] = bytes(int(f"{b:08b}"[::-1], 2) for b in raw)

    # Base-60 digit reorderings (for v = 60*q + r)
    readings["base60_swap_digits_mod256"] = bytes((60 * (b % 60) + (b // 60)) % 256 for b in raw)
    readings["base60_complement_mod256"] = bytes((60 * ((4 - (b // 60)) % 5) + (59 - (b % 60))) % 256 for b in raw)
    readings["base60_xor_digits_mod256"] = bytes(((b // 60) ^ (b % 60)) for b in raw)

    return readings


def _distinct_bytes(data: bytes) -> int:
    return len(set(data))


def _min_window_distinct(data: bytes, window: int = 256) -> int:
    if len(data) <= window:
        return len(set(data))
    return min(len(set(data[i:i + window])) for i in range(0, len(data) - window + 1, window))


def _printable_fraction(data: bytes) -> float:
    if not data:
        return 0.0
    printable = sum(1 for b in data if (32 <= b <= 126) or b in (9, 10, 13))
    return printable / len(data)


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return ent


def _detect_magic_or_stream(data: bytes) -> str | None:
    """Check known file signatures and valid compressed stream headers."""
    if data.startswith(b"%PDF-"):
        return "PDF"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"PK\x03\x04"):
        return "ZIP"
    if data.startswith(b"-----BEGIN PGP"):
        return "PGP_ASCII"
    if data.startswith(b"\x1f\x8b\x08"):
        try:
            gzip.decompress(data)
            return "GZIP_VALID"
        except Exception:
            pass
    if data.startswith(b"BZh"):
        try:
            bz2.decompress(data)
            return "BZ2_VALID"
        except Exception:
            pass
    if data.startswith(b"\xfd7zXZ\x00"):
        try:
            lzma.decompress(data)
            return "XZ_VALID"
        except Exception:
            pass
    if len(data) >= 16 and data[0] == 0x78 and data[1] in (0x01, 0x5E, 0x9C, 0xDA):
        try:
            zlib.decompress(data)
            return "ZLIB_VALID"
        except Exception:
            pass
    return None


def _load_outguess_artifacts() -> dict[str, bytes]:
    """Load OutGuess payloads, hint texts, page_00 hex, onion-2 hex, and shared prefix/suffix."""
    og_dir = common.UPSTREAM_DIR / "data" / "outguess"
    p17 = (og_dir / "page_17.bin").read_bytes()
    p21 = (og_dir / "page_21.bin").read_bytes()
    p43 = (og_dir / "page_43.bin").read_bytes()

    shared_head_len = 0
    for a, b, c in zip(p17, p21, p43):
        if a == b == c:
            shared_head_len += 1
        else:
            break

    shared_tail_len = 0
    for a, b, c in zip(reversed(p17), reversed(p21), reversed(p43)):
        if a == b == c:
            shared_tail_len += 1
        else:
            break

    p00_text = (og_dir / "page_00.txt").read_text(encoding="ascii")
    p00_body = p00_text.split("\n\n", 1)[1].split("-----BEGIN PGP SIGNATURE-----")[0]
    p00_bytes = bytes.fromhex(re.sub(r"\s", "", p00_body))

    people_md = (common.UPSTREAM_DIR / "reference" / "community" / "people_2014.md").read_text(encoding="utf-8")
    onion_found = re.findall(r"<!--Patience is a virtue-->\s*([0-9a-f]+)", people_md)
    onion2_bytes = bytes.fromhex(onion_found[0]) if onion_found else b""

    out: dict[str, bytes] = {
        "page_17.bin": p17,
        "page_21.bin": p21,
        "page_43.bin": p43,
        "outguess_shared_head_1417": p17[:1417],
        "outguess_shared_tail_1953": p17[-1953:],
        "outguess_p21_p43_head_2004": p21[:2004],
        "outguess_p21_p43_tail_2228": p21[-2228:],
        "page_17_middle": p17[1417:56199],
        "page_21_middle": p21[1417:56199],
        "page_43_middle": p43[1417:56199],
        "page_00.txt": (og_dir / "page_00.txt").read_bytes(),
        "page_00_hex": p00_bytes,
        "page_08.txt": (og_dir / "page_08.txt").read_bytes(),
        "wisdom_hint.txt": (og_dir / "wisdom_hint.txt").read_bytes(),
        "folly_hint.txt": (og_dir / "folly_hint.txt").read_bytes(),
        "folly_rev_hint.txt": (og_dir / "folly_rev_hint.txt").read_bytes(),
        "onion_2_hex": onion2_bytes,
        "_meta_shared_head_len": str(shared_head_len).encode("ascii"),
        "_meta_shared_tail_len": str(shared_tail_len).encode("ascii"),
    }
    return out


def _keccak_worker(item: tuple[str, bytes]) -> tuple[str, bytes]:
    name, data = item
    return name, keccak_512(data)


def _openssl_whirlpool_files(paths: Sequence[Path]) -> dict[str, bytes]:
    """Compute Whirlpool digests for disk files via OpenSSL 3.x legacy provider in batches."""
    results: dict[str, bytes] = {}
    if not paths:
        return results
    batch_size = 40
    for idx in range(0, len(paths), batch_size):
        chunk = [str(p) for p in paths[idx:idx + batch_size]]
        proc = subprocess.run(
            ["openssl", "dgst", "-provider", "legacy", "-provider", "default", "-whirlpool", *chunk],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in proc.stdout.splitlines():
            # Format: WHIRLPOOL(/path/to/file)= <128-hex>
            if ")=" in line:
                left, hex_digest = line.split(")=", 1)
                fpath = left.split("(", 1)[1]
                results[fpath] = bytes.fromhex(hex_digest.strip())
    return results


def _match_object_512_digests(
    name: str,
    digests: dict[str, bytes],
    target_hash: bytes,
) -> list[dict[str, str]]:
    """Check whether any 512-bit digest of an object equals the target hash."""
    return [
        {"object": name, "algorithm": algo, "target": "an_end_hash"}
        for algo, dig in digests.items()
        if dig == target_hash
    ]


def _build_grid_window_targets(
    readings: dict[str, bytes],
    reading_names: Sequence[str],
    an_end_hash: bytes,
) -> tuple[dict[bytes, str], dict[bytes, str], dict[bytes, str]]:
    """Build 32-, 20-, and 16-byte sliding window lookup tables across grid readings + AN END slices."""
    target_32: dict[bytes, str] = {
        an_end_hash[:32]: "an_end_hash[:32]",
        an_end_hash[32:]: "an_end_hash[32:]",
    }
    target_20: dict[bytes, str] = {an_end_hash[:20]: "an_end_hash[:20]"}
    target_16: dict[bytes, str] = {an_end_hash[:16]: "an_end_hash[:16]"}

    for rname in reading_names:
        g = readings[rname]
        for off in range(256 - 32 + 1):
            target_32.setdefault(g[off:off + 32], f"{rname}[{off}:{off + 32}]")
        for off in range(256 - 20 + 1):
            target_20.setdefault(g[off:off + 20], f"{rname}[{off}:{off + 20}]")
        for off in range(256 - 16 + 1):
            target_16.setdefault(g[off:off + 16], f"{rname}[{off}:{off + 16}]")
    return target_32, target_20, target_16


def _match_object_window_digests(
    name: str,
    data: bytes,
    target_32: dict[bytes, str],
    target_20: dict[bytes, str],
    target_16: dict[bytes, str],
) -> list[dict[str, Any]]:
    """Check SHA-256, SHA-1, and MD5 of an object against grid sliding windows and AN END slices."""
    hits: list[dict[str, Any]] = []
    d32 = hashlib.sha256(data).digest()
    if d32 in target_32:
        hits.append({"object": name, "algo": "sha256", "target": target_32[d32]})
    d20 = hashlib.sha1(data).digest()
    if d20 in target_20:
        hits.append({"object": name, "algo": "sha1", "target": target_20[d20]})
    d16 = hashlib.md5(data).digest()
    if d16 in target_16:
        hits.append({"object": name, "algo": "md5", "target": target_16[d16]})
    return hits


def _run_digest_census(
    ctx: dict[str, Any],
    readings: dict[str, bytes],
    artifacts: dict[str, bytes],
    quick: bool,
) -> dict[str, Any]:
    """Run 5-algorithm 512-bit digest census against AN END hash + sha256/sha1/md5 grid windows."""
    an_end_hash: bytes = ctx["an_end_hash"]
    corpus = ctx["corpus"]

    # Collect in-memory and disk objects to hash (ensure >= 200 objects in all modes)
    memory_objects: dict[str, bytes] = {}
    for k, v in artifacts.items():
        if not k.startswith("_meta_"):
            memory_objects[k] = v

    for rname, rbytes in readings.items():
        memory_objects[f"grid_{rname}_raw"] = rbytes
        memory_objects[f"grid_{rname}_hex"] = rbytes.hex().encode("ascii")

    # Solved LP1 & LP2 serialisations
    plain_runes = [r for w in ctx["plain_words"] for r in w]
    memory_objects["lp1_rune_bytes"] = bytes(plain_runes)
    from tools.lpcore import gematria as lp_gematria  # local import after common sets sys.path
    lp1_latin = " ".join(lp_gematria.indices_to_latin(w) for w in ctx["plain_words"])
    memory_objects["lp1_runeglish_upper"] = lp1_latin.encode("utf-8")
    memory_objects["lp1_runeglish_lower"] = lp1_latin.lower().encode("utf-8")
    memory_objects["lp1_runeglish_nospace"] = lp1_latin.replace(" ", "").encode("utf-8")
    memory_objects["lp2_all_rune_bytes"] = bytes(ctx["lp2_all_runes"])
    for seg, runes in ctx["lp2_segments"].items():
        memory_objects[f"lp2_seg_{seg}_rune_bytes"] = bytes(runes)
        memory_objects[f"lp2_seg_{seg}_latin"] = lp_gematria.indices_to_latin(runes).encode("utf-8")

    # Disk text/canonical/corpus/page files
    disk_files: list[Path] = []
    for folder in (
        common.UPSTREAM_DIR / "data" / "canonical",
        common.UPSTREAM_DIR / "data" / "corpora",
    ):
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.name != "wordlist.txt":
                    disk_files.append(p)

    pages_dir = common.UPSTREAM_DIR / "pages"
    for pdir in sorted(pages_dir.glob("page_*")):
        for fname in ("runes.txt", "README.md"):
            fp = pdir / fname
            if fp.is_file():
                memory_objects[f"{pdir.name}/{fname}"] = fp.read_bytes()

    scan_jpgs = sorted(pages_dir.glob("page_*/images/*.jpg"))
    if quick:
        # In quick mode hash a representative subset of scan JPEGs + all small objects (>240 objects total)
        scan_jpgs = scan_jpgs[::10]
    disk_files.extend(scan_jpgs)

    for fp in disk_files:
        rel = str(fp.relative_to(common.UPSTREAM_DIR))
        memory_objects[rel] = fp.read_bytes()

    # Fast C-backed hashes for all objects + OpenSSL batch for large (>8KB) Whirlpool
    small_items: list[tuple[str, bytes]] = []
    large_items: list[tuple[str, bytes]] = []
    for name, data in memory_objects.items():
        if len(data) > 8192:
            large_items.append((name, data))
        else:
            small_items.append((name, data))

    large_names = {name for name, _ in large_items}
    large_path_map: dict[str, Path] = {}
    for fp in disk_files:
        rel = str(fp.relative_to(common.UPSTREAM_DIR))
        if rel in large_names:
            large_path_map[rel] = fp

    # Compute Whirlpool on disk files with OpenSSL batch; in-memory large blobs via pure Python or OpenSSL stdin
    wp_disk = _openssl_whirlpool_files(list(large_path_map.values()))

    keccak_results: dict[str, bytes] = {}
    for name, data in small_items:
        keccak_results[name] = keccak_512(data)
    if large_items:
        workers = min(4, os.cpu_count() or 2)
        try:
            mp_ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                for name, digest in pool.map(_keccak_worker, large_items):
                    keccak_results[name] = digest
        except (OSError, RuntimeError, ValueError):
            for name, digest in map(_keccak_worker, large_items):
                keccak_results[name] = digest

    # Build grid sliding windows (32/20/16 B) across 4 basic readings (quick) or all readings (full)
    target_readings = (
        ("row_major_32x8", "row_major_32x8_rev", "col_major_32x8", "col_major_32x8_rev")
        if quick
        else tuple(readings.keys())
    )
    target_32, target_20, target_16 = _build_grid_window_targets(readings, target_readings, an_end_hash)

    matches: list[dict[str, str]] = []
    window_matches: list[dict[str, Any]] = []
    object_window_trials = 0
    for name, data in memory_objects.items():
        if name in large_path_map:
            wp_digest = wp_disk[str(large_path_map[name])]
        else:
            wp_digest = whirlpool_512(data)

        digests = {
            "sha512": hashlib.sha512(data).digest(),
            "sha3_512": hashlib.sha3_512(data).digest(),
            "keccak_512": keccak_results[name],
            "blake2b_512": hashlib.blake2b(data, digest_size=64).digest(),
            "whirlpool": wp_digest,
        }
        matches.extend(_match_object_512_digests(name, digests, an_end_hash))
        window_matches.extend(_match_object_window_digests(name, data, target_32, target_20, target_16))
        object_window_trials += 3

    # Self-referential check: SHA-256 / SHA-1 / MD5 of every grid slice against grid windows & AN END slices
    slice_readings = (
        ("row_major_32x8", "row_major_32x8_rev", "col_major_32x8", "col_major_32x8_rev")
        if quick
        else ("row_major_32x8", "row_major_32x8_rev", "col_major_32x8", "col_major_32x8_rev", "hilbert_16x16", "morton_z_16x16")
    )
    grid_slice_trials = 0
    for rname in slice_readings:
        g = readings[rname]
        for i in range(256):
            for j in range(i + 1, 257):
                win = g[i:j]
                d32 = hashlib.sha256(win).digest()
                d20 = hashlib.sha1(win).digest()
                d16 = hashlib.md5(win).digest()
                grid_slice_trials += 3
                if d32 in target_32:
                    window_matches.append({"reading": rname, "i": i, "j": j, "algo": "sha256", "target": target_32[d32]})
                if d20 in target_20:
                    window_matches.append({"reading": rname, "i": i, "j": j, "algo": "sha1", "target": target_20[d20]})
                if d16 in target_16:
                    window_matches.append({"reading": rname, "i": i, "j": j, "algo": "md5", "target": target_16[d16]})

    window_trials = object_window_trials + grid_slice_trials
    return {
        "algorithms": list(CENSUS_ALGOS),
        "window_algorithms": list(WINDOW_ALGOS),
        "objects_hashed": len(memory_objects),
        "total_512bit_digests": len(memory_objects) * len(CENSUS_ALGOS),
        "scan_jpgs_hashed": len(scan_jpgs),
        "an_end_hash_hex": an_end_hash.hex(),
        "exact_matches": matches,
        "object_window_trials": object_window_trials,
        "grid_slice_trials": grid_slice_trials,
        "grid_window_trials": window_trials,
        "grid_window_matches": window_matches,
    }


def _evaluate_bytes_candidate(data: bytes) -> dict[str, Any]:
    """Evaluate decrypted candidate bytes using Stage Y distinctness, printable fraction, entropy, and magic."""
    d_head = _distinct_bytes(data[:256])
    d_min = _min_window_distinct(data, 256)
    p_frac = _printable_fraction(data)
    ent = _shannon_entropy(data)
    magic = _detect_magic_or_stream(data)
    is_hit = (d_min <= STAGE_Y_DISTINCT_THRESHOLD) or (p_frac >= 0.85) or (magic is not None)
    return {
        "distinct_head256": d_head,
        "distinct_min256": d_min,
        "printable_fraction": round(p_frac, 4),
        "entropy": round(ent, 4),
        "magic": magic,
        "is_hit": is_hit,
    }


def _run_rc4_suite(
    readings: dict[str, bytes],
    artifacts: dict[str, bytes],
    quick: bool,
) -> dict[str, Any]:
    """Test RC4 with 2D grid keys across drop counts on OutGuess shared head and payloads."""
    shared_head = artifacts["outguess_shared_head_1417"]
    payloads = {
        "page_17_mid_512": artifacts["page_17_middle"][:512],
        "page_21_mid_512": artifacts["page_21_middle"][:512],
        "page_43_mid_512": artifacts["page_43_middle"][:512],
        "outguess_shared_tail_1953": artifacts["outguess_shared_tail_1953"],
    }
    drops = RC4_DROP_COUNTS if not quick else (0, 256, 768, 3072)

    shared_trials = 0
    payload_trials = 0
    min_distinct = 256
    best_trial: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []

    for rname, rkey in readings.items():
        for drop in drops:
            dec = rc4_crypt(rkey, shared_head, drop=drop)
            ev = _evaluate_bytes_candidate(dec)
            shared_trials += 1
            if ev["distinct_min256"] < min_distinct:
                min_distinct = ev["distinct_min256"]
                best_trial = {"reading": rname, "drop": drop, "target": "shared_head_1417", **ev}
            if ev["is_hit"]:
                hits.append({"cipher": "RC4", "reading": rname, "drop": drop, "target": "shared_head_1417", **ev})

    top_readings = ("row_major_32x8", "row_major_32x8_rev", "col_major_32x8", "col_major_32x8_rev", "hilbert_16x16")
    for rname in top_readings:
        rkey = readings[rname]
        for drop in drops:
            for pname, pdata in payloads.items():
                dec = rc4_crypt(rkey, pdata, drop=drop)
                ev = _evaluate_bytes_candidate(dec)
                payload_trials += 1
                if ev["distinct_min256"] < min_distinct:
                    min_distinct = ev["distinct_min256"]
                    best_trial = {"reading": rname, "drop": drop, "target": pname, **ev}
                if ev["is_hit"]:
                    hits.append({"cipher": "RC4", "reading": rname, "drop": drop, "target": pname, **ev})

    return {
        "rc4_shared_head_trials": shared_trials,
        "rc4_payload_trials": payload_trials,
        "min_distinct_bytes": min_distinct,
        "best_trial": best_trial,
        "hits": hits,
    }


def _decrypt_modern(cipher_name: str, key32: bytes, iv16: bytes, ct: bytes) -> bytes:
    """Decrypt ct with AES-256 modes or ChaCha20."""
    if cipher_name == "AES-256-CTR":
        cipher = Cipher(algorithms.AES(key32), modes.CTR(iv16))
    elif cipher_name == "AES-256-CBC":
        usable = len(ct) - (len(ct) % 16)
        ct = ct[:usable]
        cipher = Cipher(algorithms.AES(key32), modes.CBC(iv16))
    elif cipher_name == "AES-256-ECB":
        usable = len(ct) - (len(ct) % 16)
        ct = ct[:usable]
        cipher = Cipher(algorithms.AES(key32), modes.ECB())
    elif cipher_name == "AES-256-CFB":
        cipher = Cipher(algorithms.AES(key32), modes.CFB(iv16))
    elif cipher_name == "ChaCha20":
        cipher = Cipher(algorithms.ChaCha20(key32, iv16), mode=None)
    else:
        raise ValueError(f"Unknown cipher {cipher_name!r}")
    dec = cipher.decryptor()
    return dec.update(ct) + dec.finalize()


def _run_modern_ciphers_suite(
    ctx: dict[str, Any],
    readings: dict[str, bytes],
    artifacts: dict[str, bytes],
) -> dict[str, Any]:
    """Test AES-256, ChaCha20, and RC4 across LP1/hash/grid-derived keys on OutGuess and grid."""
    an_end = ctx["an_end_hash"]
    grid_raw = readings["row_major_32x8"]
    grid_col = readings["col_major_32x8"]

    # Build deterministic 32-byte key candidates
    seeds: dict[str, bytes] = {
        "an_end_first32": an_end[:32],
        "an_end_last32": an_end[32:],
        "grid_R_first32": grid_raw[:32],
        "grid_C_first32": grid_col[:32],
        "sha256_grid_R": hashlib.sha256(grid_raw).digest(),
        "sha256_grid_C": hashlib.sha256(grid_col).digest(),
        "keccak_grid_R_32": keccak_512(grid_raw)[:32],
        "whirlpool_grid_R_32": whirlpool_512(grid_raw)[:32],
        "sha256_an_end": hashlib.sha256(an_end).digest(),
        "sha256_DIVINITY": hashlib.sha256(b"DIVINITY").digest(),
        "sha256_CIRCUMFERENCE": hashlib.sha256(b"CIRCUMFERENCE").digest(),
        "sha256_FIRFUMFERENFE": hashlib.sha256(b"FIRFUMFERENFE").digest(),
        "sha256_INSTAR": hashlib.sha256(b"INSTAR").digest(),
        "sha256_3301": hashlib.sha256(b"3301").digest(),
        "sha256_wisdom_hint": hashlib.sha256(artifacts["wisdom_hint.txt"]).digest(),
        "sha256_page00_hex": hashlib.sha256(artifacts["page_00_hex"]).digest(),
    }

    targets: dict[str, bytes] = {
        "shared_head_1417": artifacts["outguess_shared_head_1417"],
        "page_17_mid_512": artifacts["page_17_middle"][:512],
        "grid_R_256": grid_raw,
    }
    ivs: dict[str, bytes] = {
        "zero16": bytes(16),
        "an_end16": an_end[:16],
    }

    trials = 0
    min_distinct = 256
    best_trial: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []

    for tname, ct in targets.items():
        for kname, key32 in seeds.items():
            for cname in ("AES-256-CTR", "AES-256-CBC", "AES-256-ECB", "ChaCha20"):
                iv_list = [("zero16", ivs["zero16"])] if cname == "AES-256-ECB" else list(ivs.items())
                for iv_name, iv16 in iv_list:
                    pt = _decrypt_modern(cname, key32, iv16, ct)
                    ev = _evaluate_bytes_candidate(pt)
                    trials += 1
                    if ev["distinct_min256"] < min_distinct:
                        min_distinct = ev["distinct_min256"]
                        best_trial = {"cipher": cname, "key": kname, "iv": iv_name, "target": tname, **ev}
                    if ev["is_hit"]:
                        hits.append({"cipher": cname, "key": kname, "iv": iv_name, "target": tname, **ev})
        # RC4 with 32-byte hash keys and full 64-byte an_end key
        rc4_keys: list[tuple[str, bytes]] = list(seeds.items()) + [("an_end_full64", an_end)]
        for kname, rc4_key in rc4_keys:
            for drop in (0, 256):
                pt = rc4_crypt(rc4_key, ct, drop=drop)
                ev = _evaluate_bytes_candidate(pt)
                trials += 1
                if ev["distinct_min256"] < min_distinct:
                    min_distinct = ev["distinct_min256"]
                    best_trial = {"cipher": "RC4", "key": kname, "drop": drop, "target": tname, **ev}
                if ev["is_hit"]:
                    hits.append({"cipher": "RC4", "key": kname, "drop": drop, "target": tname, **ev})

    return {
        "modern_cipher_trials": trials,
        "min_distinct_bytes": min_distinct,
        "best_trial": best_trial,
        "hits": hits,
    }


def _viterbi_decode_runes(
    cipher: Sequence[int],
    long_key: Sequence[int],
    q: Sequence[float],
    start: int,
    mode: str = "sub",
) -> list[int]:
    """Decode cipher runes from start offset along long_key using anti-doublet Viterbi alignment."""
    from tools.lpcore import detect, gematria as lp_gematria

    log_r = [math.log(x) for x in detect.emission_ratios(q, detect.EPS)]
    t_probs = (math.log(detect.RHO), math.log(1.0 - 2.0 * detect.RHO), math.log(detect.RHO))
    klen = len(long_key)
    n_mod = lp_gematria.N

    dp: dict[int, float] = {start: 0.0}
    back: list[dict[int, int]] = []
    for i, c in enumerate(cipher):
        if i > 0:
            ndp: dict[int, float] = {}
            bp: dict[int, int] = {}
            for idx, sc in dp.items():
                for step, lp in enumerate(t_probs):
                    ni = min(idx + step, klen - 1)
                    cand = sc + lp
                    if ni not in ndp or cand > ndp[ni]:
                        ndp[ni] = cand
                        bp[ni] = idx
            dp = ndp
            back.append(bp)
        new_dp: dict[int, float] = {}
        for idx, sc in dp.items():
            k = long_key[idx]
            p = (c - k) % n_mod if mode == "sub" else ((c + k) % n_mod if mode == "add" else (k - c) % n_mod)
            new_dp[idx] = sc + log_r[p]
        mx = max(new_dp.values())
        dp = {idx: sc for idx, sc in new_dp.items() if sc >= mx - 25.0}

    cur = max(dp, key=dp.__getitem__)
    path = [cur]
    for bp in reversed(back):
        cur = bp[cur]
        path.append(cur)
    path.reverse()

    out: list[int] = []
    for c, idx in zip(cipher, path):
        k = long_key[idx]
        out.append((c - k) % n_mod if mode == "sub" else ((c + k) % n_mod if mode == "add" else (k - c) % n_mod))
    return out


def _verify_lp2_hit(
    reading_name: str,
    target_name: str,
    cipher: Sequence[int],
    long_key: Sequence[int],
    key_256: Sequence[int],
    q: Sequence[float],
    wordlist: set[str],
    mode: str,
    score: float,
    word_lengths: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """Locate best phase offset and verify decoded Runeglish against wordlist without tautology."""
    from tools.lpcore import fastdetect, gematria as lp_gematria

    if score < THRESHOLD_LOG_LR:
        return None
    probe = cipher[: min(400, len(cipher))]
    best_start = max(
        range(256),
        key=lambda s: fastdetect.log_lr(probe, long_key, q, mode=mode, starts=(s,)),
    )
    prefix = cipher[:200]
    if word_lengths:
        decoded_runes = _viterbi_decode_runes(prefix, long_key, q, best_start, mode=mode)
        words_latin: list[str] = []
        pos = 0
        for wlen in word_lengths:
            if pos + wlen > len(decoded_runes):
                break
            words_latin.append(lp_gematria.indices_to_latin(decoded_runes[pos : pos + wlen]))
            pos += wlen
        preview = " ".join(words_latin) if words_latin else lp_gematria.indices_to_latin(decoded_runes)
        wscore = common.score_english_words(preview, wordlist)
        coverage = float(wscore["match_fraction"])
        verified = coverage >= 0.25 and float(wscore["char_fraction"]) >= 0.25
    else:
        shifted_key = list(key_256[best_start:]) + list(key_256[:best_start])
        preview = common.decode_preview(prefix, shifted_key, mode=mode)
        wscore = common.score_english_words(preview, wordlist)
        coverage = max(float(wscore["match_fraction"]), float(wscore.get("unspaced_char_fraction", 0.0)))
        verified = (wscore["word_count"] > 1 and wscore["match_fraction"] >= 0.25) or (
            wscore.get("unspaced_char_fraction", 0.0) >= 0.60
        )

    if not verified:
        return None
    return {
        "reading": reading_name,
        "mode": mode,
        "target": target_name,
        "best_start": best_start,
        "log_lr": round(score, 4),
        "coverage": round(coverage, 4),
        "preview": preview[:120],
        "word_score": wscore,
    }


def _run_lp2_keystream_suite(
    ctx: dict[str, Any],
    readings: dict[str, bytes],
    quick: bool,
) -> dict[str, Any]:
    """Test all 2D grid readings mod 29 as cyclic/offset LP2 keystreams via fastdetect.log_lr."""
    from tools.lpcore import fastdetect, gematria as lp_gematria

    q = ctx["q"]
    lp2_all = ctx["lp2_all_runes"]
    seg15 = ctx["lp2_segments"][15]
    wordlist = ctx["wordlist"]
    corpus_words = ctx["corpus"].rune_words()
    lp2_word_lengths = [len(w.runes) for w in corpus_words if w.segment in common.ALL_LP2_SEGMENTS]
    seg15_word_lengths = [len(w.runes) for w in corpus_words if w.segment == 15]

    trials = 0
    best_log_lr = float("-inf")
    best_meta: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []

    reading_items = list(readings.items()) if not quick else list(readings.items())[:16]
    modes_list = ("sub", "beaufort", "add")

    for rname, rbytes in reading_items:
        key_256 = [b % lp_gematria.N for b in rbytes]
        # Repeat cyclically across LP2 length for fastdetect
        reps = (len(lp2_all) // 256) + 2
        long_key = (key_256 * reps)[: len(lp2_all) + 256]
        for mode in modes_list:
            for target_name, cipher, wlens in (
                ("lp2_all", lp2_all, lp2_word_lengths),
                ("seg_15", seg15, seg15_word_lengths),
            ):
                score = fastdetect.log_lr(cipher, long_key, q, mode=mode, starts=range(256))
                trials += 1
                if score > best_log_lr:
                    best_log_lr = score
                    best_meta = {"reading": rname, "mode": mode, "target": target_name, "log_lr": round(score, 4)}
                verified = _verify_lp2_hit(
                    rname, target_name, cipher, long_key, key_256, q, wordlist, mode, score, word_lengths=wlens
                )
                if verified is not None:
                    hits.append(verified)

    return {
        "trials": trials,
        "best_log_lr": round(best_log_lr, 4),
        "best_candidate": best_meta,
        "hits": hits,
    }


def _run_controls(ctx: dict[str, Any], readings: dict[str, bytes], artifacts: dict[str, bytes]) -> dict[str, Any]:
    """Run planted positive controls and synthetic null controls across all Stage AS detectors."""
    from tools.lpcore import fastdetect, gematria as lp_gematria, keys as lp_keys

    # 1. Cryptographic vector positive controls
    k_empty = keccak_512(b"").hex() == (
        "0eab42de4c3ceb9235fc91acffe746b29c29a8c366b7c60e4e67c466f36a4304"
        "c00fa9caf9d87976ba469bcbe06713b435f091ef2769fb160cdab33d3670680e"
    )
    k_abc = keccak_512(b"abc").hex() == (
        "18587dc2ea106b9a1563e32b3312421ca164c7f1f07bc922a9c83d77cea3a1e5"
        "d0c69910739025372dc14ac9642629379540c17e2a65b19d77aa511a9d00bb96"
    )
    k_ne_sha3 = keccak_512(b"abc") != hashlib.sha3_512(b"abc").digest()
    wp_empty = whirlpool_512(b"").hex() == (
        "19fa61d75522a4669b44e39c1d2e1726c530232130d407f89afee0964997f7a7"
        "3e83be698b288febcf88e3e03c4f0757ea8964e59b63d93708b138cc42a66eb3"
    )
    rc4_vec = rc4_crypt(bytes.fromhex("0102030405"), bytes(16), drop=0).hex() == "b2396305f03dc027ccc3524a0a1118a8"

    # 2. Planted RC4 / AES-256-CTR / ChaCha20 English decryption positive control (1,417 bytes)
    self_rel_path = common.UPSTREAM_DIR / "data" / "corpora" / "self_reliance.txt"
    sample_en = self_rel_path.read_bytes()[:1417]
    grid_key = readings["row_major_32x8"]
    key32 = hashlib.sha256(grid_key).digest()
    iv16 = bytes(16)

    ct_rc4 = rc4_crypt(grid_key, sample_en, drop=256)
    pt_rc4 = rc4_crypt(grid_key, ct_rc4, drop=256)
    ev_rc4 = _evaluate_bytes_candidate(pt_rc4)

    enc_aes = Cipher(algorithms.AES(key32), modes.CTR(iv16)).encryptor()
    ct_aes = enc_aes.update(sample_en) + enc_aes.finalize()
    pt_aes = _decrypt_modern("AES-256-CTR", key32, iv16, ct_aes)
    ev_aes = _evaluate_bytes_candidate(pt_aes)

    enc_cc = Cipher(algorithms.ChaCha20(key32, iv16), mode=None).encryptor()
    ct_cc = enc_cc.update(sample_en) + enc_cc.finalize()
    pt_cc = _decrypt_modern("ChaCha20", key32, iv16, ct_cc)
    ev_cc = _evaluate_bytes_candidate(pt_cc)

    # 3. Planted LP2 keystream positive control (anti-doublet keep=0.19 with 256-byte grid key mod 29, non-zero phase)
    plain_400 = [r for w in ctx["plain_words"] for r in w][:400]
    plain_word_lengths = [len(w) for w in ctx["plain_words"]]
    grid_mod29 = [b % lp_gematria.N for b in grid_key]
    long_grid_key = (grid_mod29 * 4)[:1024]
    planted_phase = 37
    planted_cipher = lp_keys.encrypt_dodging(
        plain_400, long_grid_key[planted_phase:], keep=0.19, seed=3301, rekey="next"
    )
    pos_log_lr = fastdetect.log_lr(planted_cipher, long_grid_key, ctx["q"], mode="sub", starts=range(256))
    planted_verified = _verify_lp2_hit(
        "planted_grid",
        "planted_plain_400",
        planted_cipher,
        long_grid_key,
        grid_mod29,
        ctx["q"],
        ctx["wordlist"],
        "sub",
        pos_log_lr,
        word_lengths=plain_word_lengths,
    )

    # 4. Planted digest census positive controls (512-bit exact match + 256/160/128-bit grid window matches)
    planted_probe = b"cicada_planted_census_probe_3301"
    probe_digests = {
        "sha512": hashlib.sha512(planted_probe).digest(),
        "sha3_512": hashlib.sha3_512(planted_probe).digest(),
        "keccak_512": keccak_512(planted_probe),
        "blake2b_512": hashlib.blake2b(planted_probe, digest_size=64).digest(),
        "whirlpool": whirlpool_512(planted_probe),
    }
    census_512_ok = all(
        len(_match_object_512_digests("planted_probe", {algo: dig}, dig)) == 1
        for algo, dig in probe_digests.items()
    )
    syn_grid = bytearray(256)
    syn_grid[17:49] = hashlib.sha256(planted_probe).digest()
    syn_grid[64:84] = hashlib.sha1(planted_probe).digest()
    syn_grid[128:144] = hashlib.md5(planted_probe).digest()
    syn_t32, syn_t20, syn_t16 = _build_grid_window_targets({"syn": bytes(syn_grid)}, ("syn",), ctx["an_end_hash"])
    syn_window_hits = _match_object_window_digests("planted_probe", planted_probe, syn_t32, syn_t20, syn_t16)
    census_window_ok = {h["algo"] for h in syn_window_hits} == {"sha256", "sha1", "md5"}

    positive_passed = all([
        k_empty,
        k_abc,
        k_ne_sha3,
        wp_empty,
        rc4_vec,
        pt_rc4 == sample_en and ev_rc4["distinct_min256"] <= STAGE_Y_DISTINCT_THRESHOLD and ev_rc4["is_hit"],
        pt_aes == sample_en and ev_aes["distinct_min256"] <= STAGE_Y_DISTINCT_THRESHOLD and ev_aes["is_hit"],
        pt_cc == sample_en and ev_cc["distinct_min256"] <= STAGE_Y_DISTINCT_THRESHOLD and ev_cc["is_hit"],
        pos_log_lr >= THRESHOLD_LOG_LR,
        planted_verified is not None and planted_verified["best_start"] == planted_phase,
        census_512_ok,
        census_window_ok,
    ])

    # 5. Synthetic null controls
    rng = random.Random(3301)
    an_end = ctx["an_end_hash"]
    real_t32, real_t20, real_t16 = _build_grid_window_targets(readings, tuple(readings.keys()), an_end)
    null_hash_hits = 0
    null_window_hits = 0
    for idx in range(5):
        blk = rng.randbytes(256)
        blk_digests = {
            "sha512": hashlib.sha512(blk).digest(),
            "sha3_512": hashlib.sha3_512(blk).digest(),
            "keccak_512": keccak_512(blk),
            "blake2b_512": hashlib.blake2b(blk, digest_size=64).digest(),
            "whirlpool": whirlpool_512(blk),
        }
        null_hash_hits += len(_match_object_512_digests(f"null_{idx}", blk_digests, an_end))
        null_window_hits += len(_match_object_window_digests(f"null_{idx}", blk, real_t32, real_t20, real_t16))

    null_distincts: list[int] = []
    null_byte_hits = 0
    for seed_i in range(5):
        rnd_ct = random.Random(100 + seed_i).randbytes(1417)
        ev_n = _evaluate_bytes_candidate(rc4_crypt(grid_key, rnd_ct, drop=256))
        null_distincts.append(ev_n["distinct_min256"])
        if ev_n["is_hit"]:
            null_byte_hits += 1

    null_log_lrs: list[float] = []
    for seed_i in range(5):
        rand_key = lp_keys.random_key(1024, seed=900 + seed_i)
        null_cipher = lp_keys.encrypt_dodging(plain_400, rand_key, keep=0.19, seed=700 + seed_i, rekey="next")
        llr = fastdetect.log_lr(null_cipher, long_grid_key, ctx["q"], mode="sub", starts=range(256))
        null_log_lrs.append(llr)

    # Also verify that random gibberish fails _verify_lp2_hit even if score is forced >= threshold
    gibberish = [random.Random(3301 + i).randrange(29) for i in range(400)]
    gibberish_verified = _verify_lp2_hit(
        "null_gibberish",
        "gibberish",
        gibberish,
        long_grid_key,
        grid_mod29,
        ctx["q"],
        ctx["wordlist"],
        "sub",
        THRESHOLD_LOG_LR + 5.0,
        word_lengths=plain_word_lengths,
    )
    gibberish_unspaced_verified = _verify_lp2_hit(
        "null_gibberish_unspaced",
        "gibberish",
        gibberish,
        long_grid_key,
        grid_mod29,
        ctx["q"],
        ctx["wordlist"],
        "sub",
        THRESHOLD_LOG_LR + 5.0,
    )

    negative_passed = (
        null_hash_hits == 0
        and null_window_hits == 0
        and null_byte_hits == 0
        and gibberish_verified is None
        and gibberish_unspaced_verified is None
        and all(d > STAGE_Y_DISTINCT_THRESHOLD for d in null_distincts)
        and all(llr < THRESHOLD_LOG_LR for llr in null_log_lrs)
    )

    return {
        "valid": bool(positive_passed and negative_passed),
        "positive_passed": bool(positive_passed),
        "negative_passed": bool(negative_passed),
        "details": {
            "vectors_ok": bool(k_empty and k_abc and k_ne_sha3 and wp_empty and rc4_vec),
            "planted_rc4_distinct": ev_rc4["distinct_min256"],
            "planted_aes_distinct": ev_aes["distinct_min256"],
            "planted_chacha_distinct": ev_cc["distinct_min256"],
            "planted_lp2_log_lr": round(pos_log_lr, 4),
            "planted_lp2_phase": planted_verified["best_start"] if planted_verified else None,
            "planted_lp2_coverage": planted_verified["coverage"] if planted_verified else None,
            "census_512_ok": census_512_ok,
            "census_window_ok": census_window_ok,
            "null_hash_hits": null_hash_hits,
            "null_window_hits": null_window_hits,
            "null_byte_hits": null_byte_hits,
            "gibberish_rejected": gibberish_verified is None,
            "null_distincts": null_distincts,
            "null_log_lrs": [round(x, 4) for x in null_log_lrs],
        },
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute Stage AS digest census and 2D grid cryptanalysis suite, writing JSON report."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()
    artifacts = _load_outguess_artifacts()
    readings = grid_2d_readings(ctx["grid_bytes"])

    perms = [v for v in readings.values() if len(v) == 256 and sorted(v) == sorted(ctx["grid_bytes"])]
    identity_readings = grid_2d_readings(list(range(256)))
    distinct_perms = len({v for v in identity_readings.values() if sorted(v) == list(range(256))})

    controls = _run_controls(ctx, readings, artifacts)
    digest_census = _run_digest_census(ctx, readings, artifacts, quick=quick)
    rc4_res = _run_rc4_suite(readings, artifacts, quick=quick)
    modern_res = _run_modern_ciphers_suite(ctx, readings, artifacts)
    lp2_res = _run_lp2_keystream_suite(ctx, readings, quick=quick)

    all_hits: list[dict[str, Any]] = []
    all_hits.extend(digest_census["exact_matches"])
    all_hits.extend(digest_census["grid_window_matches"])
    all_hits.extend(rc4_res["hits"])
    all_hits.extend(modern_res["hits"])
    all_hits.extend(lp2_res["hits"])

    total_trials = (
        digest_census["total_512bit_digests"]
        + digest_census["grid_window_trials"]
        + rc4_res["rc4_shared_head_trials"]
        + rc4_res["rc4_payload_trials"]
        + modern_res["modern_cipher_trials"]
        + lp2_res["trials"]
    )

    elapsed = round(time.perf_counter() - t0, 3)
    status = "HIT" if all_hits else "COMPLETED"
    if not controls["valid"]:
        status = "FAILED"

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": controls,
        "trials": int(total_trials),
        "best_score": float(lp2_res["best_log_lr"]),
        "threshold": float(THRESHOLD_LOG_LR),
        "hits": all_hits,
        "findings": {
            "quick_mode": quick,
            "digest_census": digest_census,
            "grid_2d": {
                "reading_count": len(readings),
                "reading_names": list(readings.keys()),
                "distinct_permutations": distinct_perms,
                "grid_permutation_count": len(perms),
                "rc4_shared_head_trials": rc4_res["rc4_shared_head_trials"],
                "rc4_payload_trials": rc4_res["rc4_payload_trials"],
                "rc4_min_distinct_bytes": rc4_res["min_distinct_bytes"],
                "rc4_best_trial": rc4_res["best_trial"],
                "modern_cipher_trials": modern_res["modern_cipher_trials"],
                "modern_min_distinct_bytes": modern_res["min_distinct_bytes"],
                "modern_best_trial": modern_res["best_trial"],
                "lp2_keystream_trials": lp2_res["trials"],
                "lp2_best_log_lr": lp2_res["best_log_lr"],
                "lp2_best_candidate": lp2_res["best_candidate"],
            },
            "outguess_shared_structure": {
                "shared_head_len": int(artifacts["_meta_shared_head_len"].decode("ascii")),
                "shared_tail_len": int(artifacts["_meta_shared_tail_len"].decode("ascii")),
            },
        },
        "elapsed_sec": elapsed,
    }

    common.write_report(STAGE_ID, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage AS digest census and 2D grid cryptanalysis suite.")
    parser.add_argument("--quick", action="store_true", help="Run reduced scan/window subset for fast verification.")
    args = parser.parse_args(argv)
    rep = run(quick=args.quick)
    print(
        f"[{rep['stage']}] status={rep['status']} controls_valid={rep['controls']['valid']} "
        f"objects={rep['findings']['digest_census']['objects_hashed']} "
        f"readings={rep['findings']['grid_2d']['reading_count']} "
        f"rc4_head={rep['findings']['grid_2d']['rc4_shared_head_trials']} "
        f"modern={rep['findings']['grid_2d']['modern_cipher_trials']} "
        f"trials={rep['trials']} hits={len(rep['hits'])} elapsed={rep['elapsed_sec']}s"
    )
    return 0 if rep["controls"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
