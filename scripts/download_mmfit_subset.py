"""Download only synchronized MM-Fit pose, wrist IMU, and labels for selected sessions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

URL = "https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip"
SIZE = 1_742_309_258
TAIL_SIZE = 65_546
SESSIONS = ("w00", "w19")
KINDS = ("sw_l_acc.npy", "sw_l_gyr.npy", "pose_2d.npy", "labels.csv")


def range_bytes(start, end):
    with tempfile.NamedTemporaryFile() as f:
        subprocess.run(["curl", "-sSL", "--fail", "--connect-timeout", "10",
                        "--max-time", "1200",
                        "-r", f"{start}-{end}", "-o", f.name, URL], check=True)
        return Path(f.name).read_bytes()


def zip_entries():
    tail = range_bytes(SIZE - TAIL_SIZE, SIZE - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("Remote ZIP directory was not found")
    _, _, _, _, count, cd_size, cd_offset, _ = struct.unpack_from("<4s4H2LH", tail, eocd)
    central = range_bytes(cd_offset, cd_offset + cd_size - 1)
    entries, pos = {}, 0
    for _ in range(count):
        fields = struct.unpack_from("<4s6H3L5H2L", central, pos)
        sig, _, _, _, method, _, _, _, compressed, _, n, x, c, _, _, _, offset = fields
        if sig != b"PK\x01\x02":
            raise ValueError("Malformed ZIP central directory")
        name = central[pos + 46:pos + 46 + n].decode()
        entries[name] = (method, compressed, offset)
        pos += 46 + n + x + c
    return entries


def download_entry(name, metadata, output):
    method, compressed, offset = metadata
    header = range_bytes(offset, offset + 29)
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    data_start = offset + 30 + name_len + extra_len
    payload = range_bytes(data_start, data_start + compressed - 1)
    if method == 8:
        payload = zlib.decompress(payload, -15)
    elif method != 0:
        raise ValueError(f"Unsupported ZIP method {method}: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    print(f"{name}: {len(payload):,} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw/mmfit_subset")
    parser.add_argument("--sessions", nargs="+", default=SESSIONS,
                        help="MM-Fit workout IDs, for example w01 w02 w03")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    entries = zip_entries()
    out = Path(args.out)
    tasks = []
    for raw_session in args.sessions:
        session = raw_session if raw_session.startswith("w") else f"w{raw_session}"
        for suffix in KINDS:
            name = f"mm-fit/{session}/{session}_{suffix}"
            if name not in entries:
                raise FileNotFoundError(name)
            tasks.append((name, entries[name], out / session / name.rsplit("/", 1)[-1]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(lambda task: download_entry(*task), tasks):
            pass


if __name__ == "__main__":
    main()
