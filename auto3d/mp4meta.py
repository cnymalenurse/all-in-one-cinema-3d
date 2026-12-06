# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🥽 Stereo 3D flag inside MP4 files ('st3d' box, Spherical Video V2 specification).

MKV files get Matroska's StereoMode tag from FFmpeg. MP4 has no FFmpeg option for it, so this adds the
standard 'st3d' box to the video track's sample entry: players that read it (YouTube 3D, VR players on
Quest / Vision Pro, VLC) then know the file is side-by-side / over-under without relying on the file name.

The file is rewritten to a temporary copy and replaced only when everything went right; any problem leaves
the original untouched. Chunk offsets (stco/co64) are corrected when the moov box sits before the media data
(fast start)."""
import os
import struct

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}
VIDEO_ENTRIES = {b"avc1", b"avc3", b"hvc1", b"hev1", b"av01", b"vp09", b"mp4v"}
MODES = {"mono": 0, "top_bottom": 1, "left_right": 2}
ST3D_SIZE = 13


def _boxes(buf, start, end):
    """Yield (type, box_start, header_size, box_end) for the boxes in buf[start:end]."""
    p = start
    while p + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[p:p + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[p + 8:p + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - p
        if size < hdr or p + size > end:
            raise ValueError(f"broken box {typ!r} at {p}")
        yield typ, p, hdr, p + size
        p += size


def _handler(buf, trak_s, trak_e):
    for typ, s, h, e in _boxes(buf, trak_s + 8, trak_e):
        if typ == b"mdia":
            for t2, s2, h2, e2 in _boxes(buf, s + h, e):
                if t2 == b"hdlr":
                    return bytes(buf[s2 + h2 + 8:s2 + h2 + 12])
    return b""


def _grow(buf, box_start, delta):
    """Add delta to the size field of the box at box_start (32- or 64-bit size)."""
    size = struct.unpack(">I", buf[box_start:box_start + 4])[0]
    if size == 1:
        big = struct.unpack(">Q", buf[box_start + 8:box_start + 16])[0]
        buf[box_start + 8:box_start + 16] = struct.pack(">Q", big + delta)
    else:
        buf[box_start:box_start + 4] = struct.pack(">I", size + delta)


def has_st3d(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
        return _find_entry(bytearray(data)) is not None and b"st3d" in data
    except Exception:
        return False


def _child(buf, parent_start, want, skip=0):
    """Start of the first child box `want` inside the box at parent_start (skip = extra header bytes)."""
    size = struct.unpack(">I", buf[parent_start:parent_start + 4])[0]
    hdr = 16 if size == 1 else 8
    end = parent_start + (struct.unpack(">Q", buf[parent_start + 8:parent_start + 16])[0] if size == 1 else size)
    for t, s, h, e in _boxes(buf, parent_start + hdr + skip, end):
        if t == want:
            return s
    return None


def _find_entry(buf):
    """-> ([moov, trak, mdia, minf, stbl, stsd] box starts, (sample entry start, header, end)) or None."""
    for typ, s, h, e in _boxes(buf, 0, len(buf)):
        if typ != b"moov":
            continue
        for t1, s1, h1, e1 in _boxes(buf, s + h, e):
            if t1 != b"trak" or _handler(buf, s1, e1) != b"vide":
                continue
            chain = [s, s1]
            for want in (b"mdia", b"minf", b"stbl", b"stsd"):
                nxt = _child(buf, chain[-1], want)
                if nxt is None:
                    return None
                chain.append(nxt)
            stsd = chain[-1]
            st_size = struct.unpack(">I", buf[stsd:stsd + 4])[0]
            for t3, s3, h3, e3 in _boxes(buf, stsd + 16, stsd + st_size):     # 8 header + 4 vf + 4 count
                if t3 in VIDEO_ENTRIES:
                    return chain, (s3, h3, e3)
            return None
    return None


def inject_st3d(path, mode="left_right", log=print):
    """Add (or replace) the stereo flag in an MP4. Returns True when the file now carries it."""
    if mode not in MODES:
        raise ValueError(mode)
    try:
        with open(path, "rb") as f:
            buf = bytearray(f.read())
        found = _find_entry(buf)
        if found is None:
            log("  🥽 3D flag: no video track found in the MP4 - file name tag only.")
            return False
        chain, (es, eh, ee) = found
        children = es + eh + 78                         # VisualSampleEntry fields are 78 bytes
        for t, s, h, e in _boxes(buf, children, ee):
            if t == b"st3d":                            # already there: just set the mode
                buf[s + h + 4] = MODES[mode]
                _write(path, buf)
                return True
        box = struct.pack(">I4sIB", ST3D_SIZE, b"st3d", 0, MODES[mode])
        moov_start = chain[0]
        buf[ee:ee] = box
        for start in chain + [es]:                      # moov, trak, mdia, minf, stbl, stsd, sample entry
            _grow(buf, start, ST3D_SIZE)
        _shift_offsets(buf, moov_start, ee, ST3D_SIZE)
        _write(path, buf)
        return True
    except Exception as e:      # noqa  never damage the file: the original stays as it was
        log(f"  🥽 3D flag could not be added to the MP4 ({type(e).__name__}) - file name tag only.")
        return False


def _shift_offsets(buf, moov_start, insert_at, delta):
    """Media data AFTER the inserted bytes moved by delta: fix every chunk offset that points there."""
    moov_size = struct.unpack(">I", buf[moov_start:moov_start + 4])[0]
    moov_end = moov_start + moov_size
    if not any(t == b"mdat" and s > moov_start for t, s, h, e in _boxes(buf, 0, len(buf))):
        return                                          # media data before moov: nothing moved

    def walk(start, end):
        for t, s, h, e in _boxes(buf, start, end):
            if t in CONTAINERS:
                walk(s + h, e)
            elif t in (b"stco", b"co64"):
                n = struct.unpack(">I", buf[s + h + 4:s + h + 8])[0]
                p = s + h + 8
                for _ in range(n):
                    if t == b"stco":
                        v = struct.unpack(">I", buf[p:p + 4])[0]
                        if v >= insert_at:
                            buf[p:p + 4] = struct.pack(">I", v + delta)
                        p += 4
                    else:
                        v = struct.unpack(">Q", buf[p:p + 8])[0]
                        if v >= insert_at:
                            buf[p:p + 8] = struct.pack(">Q", v + delta)
                        p += 8
    walk(moov_start + 8, moov_end)


def _write(path, buf):
    tmp = path + ".st3d.tmp"
    with open(tmp, "wb") as f:
        f.write(buf)
    os.replace(tmp, path)
