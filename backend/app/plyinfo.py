"""PLY header sniffing (no heavy parsing): decides what the browser viewer can show for an artifact."""
import re

TYPES = {"float": 4, "float32": 4, "double": 8, "float64": 8, "uchar": 1, "uint8": 1, "char": 1, "int8": 1, "short": 2, "int16": 2,
         "ushort": 2, "uint16": 2, "int": 4, "int32": 4, "uint": 4, "uint32": 4}


def parse_header(data: bytes):
    """-> dict(format, vertex_count, props[(name,type)], kind, stride, header_bytes) or None when it is not a usable PLY.
    kind: 'gaussian_splat' (3DGS: f_dc_*, opacity, scale_*), 'point_cloud' (x,y,z[,red,green,blue]) or None."""
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0 or end > 65536:
        return None
    nl = data.find(b"\n", end)
    head = data[:nl].decode("ascii", "replace").splitlines()
    fmt, n, props, in_vertex = None, 0, [], False
    for ln in head:
        t = ln.split()
        if t[:1] == ["format"]:
            fmt = t[1]
        elif t[:2] == ["element", "vertex"]:
            n, in_vertex = int(t[2]), True
        elif t[:1] == ["element"]:
            in_vertex = False
        elif t[:1] == ["property"] and in_vertex and len(t) == 3 and t[1] in TYPES:
            props.append((t[2], t[1]))
    names = {p for p, _ in props}
    kind = None
    if {"x", "y", "z"} <= names:
        kind = "gaussian_splat" if {"f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0"} <= names else "point_cloud"
    if not fmt or not n or not kind:
        return None
    return dict(format=fmt, vertex_count=n, props=props, kind=kind, stride=sum(TYPES[t] for _, t in props), header_bytes=nl + 1)
