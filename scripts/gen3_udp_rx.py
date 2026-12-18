#!/usr/bin/env python3
"""Host-side multi-stream UDP receiver and recorder for Gen3 100GbE firmware.

Listens on the four Gen3 UDP ports (default 50000..50003) for packets emitted
by ``eth_100g_udp`` on the RFSoC 4x2 QSFP28 link:

* 50000: Triggered photon events (stream_type = 0, 128-bit v3 records)
* 50001: 16-pixel arbitrary-bin full-rate ROI IQ (stream_type = 1)
* 50002: Labeled postage stamps (stream_type = 2)
* 50003: Bulk captures (stream_type = 3) and line-rate patgen (0xFF)

Throughput notes:
* Standard UDP sockets with a large ``SO_RCVBUF`` (e.g. 64 MiB after setting
  ``sysctl -w net.core.rmem_max=134217728`` and MTU 9000 on the NIC) sustain
  continuous science streams (photons + 16-pixel ROI IQ @ 64-128 MB/s +
  postage stamps) with zero drops.
* For full-rate multi-ten-Gbps ADC/RAWIQ burst captures (33-90 Gbps), use an
  AF_XDP or DPDK receiver with the same 64-byte Beat-0 wire header defined in
  ``mkidgen3.drivers.eth100g``.
"""
from __future__ import annotations

import argparse
import bisect
import json
import logging
import selectors
import signal
import socket
import struct
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mkidgen3.drivers.eth100g import (
    DEFAULT_PORTS,
    STREAM_CAPTURE,
    STREAM_IQ_ROI,
    STREAM_PATGEN,
    STREAM_PHOTON,
    STREAM_POSTAGE,
    decode_capture_packet,
    decode_photon_packet,
    decode_postage_packet,
    decode_roi_iq_packet,
    parse_gen3_header,
)

_logger = logging.getLogger("gen3_udp_rx")

STREAM_NAMES = {
    STREAM_PHOTON: "photon",
    STREAM_IQ_ROI: "roi_iq",
    STREAM_POSTAGE: "postage",
    STREAM_CAPTURE: "capture",
    STREAM_PATGEN: "patgen",
}

_U64_MASK = (1 << 64) - 1
_U64_HALF = 1 << 63
_MAX_TRACKED_GAPS = 4096
_MAX_OPEN_CAPTURES = 64
_MAX_COMPLETED_CAPS = 4096

# Binary index structs:
# ROI IQ:  seq_num, frame_offset, pps_secs, pps_ns, pps_subns, cycle, flags
_ROI_IDX_STRUCT = struct.Struct("<QQIIBQB")
# Photon:  seq_num, rec_offset, pps_secs, pps_ns, pps_subns, first_cycle, flags, live_cycle
_PHOTON_IDX_STRUCT = struct.Struct("<QQIIBQBQ")
# Capture: seq_num (u64), beat_offset (u64), payload_bytes (u16), flags (u8)
_CAP_IDX_STRUCT = struct.Struct("<QQHB")


def _mod64_delta(a: int, b: int) -> int:
    """Signed 64-bit modular difference (a - b) in [-2^63, 2^63 - 1]."""
    d = (a - b) & _U64_MASK
    return d - (1 << 64) if d >= _U64_HALF else d


def _ip_tag(src_ip: str) -> str:
    """Filesystem-safe sender IP identifier preventing multi-sender filename collisions."""
    return "".join(c if c.isalnum() else "_" for c in src_ip)


class _IntervalSet:
    """Compact sorted set of disjoint half-open beat ranges ``[start, end)``.

    Sequential captures require O(1) memory (a single interval) regardless of
    duration, while still detecting overlaps and returning the exact unwritten
    sub-intervals so duplicate packets never overwrite already-recorded bytes.
    """

    def __init__(self) -> None:
        self._ranges: List[Tuple[int, int]] = []
        self.total: int = 0

    def add_and_diff(self, start: int, end: int) -> Tuple[List[Tuple[int, int]], bool]:
        """Insert ``[start, end)``; return ``(new_subranges, had_overlap)``."""
        if end <= start:
            return [], False
        # Find first existing interval with existing_end >= start
        starts = [r[0] for r in self._ranges]
        idx = max(0, bisect.bisect_left(starts, start) - 1)
        new_parts: List[Tuple[int, int]] = []
        cur = start
        had_overlap = False
        merge_lo = None
        merge_hi = None

        i = idx
        while i < len(self._ranges) and self._ranges[i][0] <= end:
            rs, re = self._ranges[i]
            if re < start:
                i += 1
                continue
            if merge_lo is None:
                merge_lo = i
            merge_hi = i
            if rs < end and re > start:
                had_overlap = True
            if rs > cur:
                new_parts.append((cur, min(rs, end)))
            if re > cur:
                cur = re
            i += 1
        if cur < end:
            new_parts.append((cur, end))

        for ns, ne in new_parts:
            self.total += ne - ns

        if merge_lo is None:
            ins = bisect.bisect_left(starts, start)
            self._ranges.insert(ins, (start, end))
        else:
            ns = min(start, self._ranges[merge_lo][0])
            ne = max(end, self._ranges[merge_hi][1])
            self._ranges[merge_lo : merge_hi + 1] = [(ns, ne)]

        return new_parts, had_overlap


@dataclass
class StreamStats:
    packets: int = 0
    bytes_total: int = 0
    payload_bytes: int = 0
    confirmed_gaps: int = 0
    out_of_order: int = 0
    duplicates: int = 0
    hw_drops: int = 0
    high_seq: Optional[int] = None
    first_rx_t: Optional[float] = None
    last_rx_t: Optional[float] = None
    _missing: set[int] = field(default_factory=set)
    _missing_q: deque[int] = field(default_factory=deque)
    _seen_recent: set[int] = field(default_factory=set)
    _seen_q: deque[int] = field(default_factory=deque)

    @property
    def seq_gaps(self) -> int:
        """Total missing sequence numbers (confirmed + currently outstanding)."""
        return self.confirmed_gaps + len(self._missing)

    def _remember_seen(self, seq: int) -> bool:
        if seq in self._seen_recent:
            return False
        self._seen_recent.add(seq)
        self._seen_q.append(seq)
        if len(self._seen_q) > _MAX_TRACKED_GAPS:
            old = self._seen_q.popleft()
            self._seen_recent.discard(old)
        return True

    def record_seq(self, seq: int) -> None:
        seq &= _U64_MASK
        if self.high_seq is None:
            self.high_seq = seq
            self._remember_seen(seq)
            return

        expected = (self.high_seq + 1) & _U64_MASK
        delta = _mod64_delta(seq, expected)
        if delta == 0:
            self.high_seq = seq
            self._remember_seen(seq)
            return

        if delta > 0:
            if delta <= _MAX_TRACKED_GAPS:
                for step in range(delta):
                    m = (expected + step) & _U64_MASK
                    self._missing.add(m)
                    self._missing_q.append(m)
                while len(self._missing_q) > _MAX_TRACKED_GAPS:
                    evicted = self._missing_q.popleft()
                    if evicted in self._missing:
                        self._missing.remove(evicted)
                        self.confirmed_gaps += 1
            else:
                self.confirmed_gaps += delta
            self.high_seq = seq
            self._remember_seen(seq)
            return

        if seq in self._missing:
            self._missing.remove(seq)
            self.out_of_order += 1
            self._remember_seen(seq)
        elif seq == self.high_seq or seq in self._seen_recent:
            self.duplicates += 1
        else:
            self.out_of_order += 1
            self._remember_seen(seq)


@dataclass
class _CaptureState:
    stem: str
    intervals: _IntervalSet = field(default_factory=_IntervalSet)
    seg_stats: StreamStats = field(default_factory=StreamStats)


class Gen3UDPReceiver:
    """Multi-port non-blocking UDP receiver and optional binary disk recorder."""

    def __init__(
        self,
        bind_ip: str = "0.0.0.0",
        ports: Sequence[int] = DEFAULT_PORTS,
        outdir: Optional[Path] = None,
        rcvbuf_bytes: int = 64 * 1024 * 1024,
        max_pkt_bytes: int = 9216,
        overwrite: bool = False,
        max_per_socket: int = 256,
    ) -> None:
        self.bind_ip = bind_ip
        self.ports = tuple(int(p) for p in ports)
        self.outdir = Path(outdir) if outdir is not None else None
        self.rcvbuf_bytes = int(rcvbuf_bytes)
        self.max_pkt_bytes = int(max_pkt_bytes)
        self.overwrite = bool(overwrite)
        self.max_per_socket = max(1, int(max_per_socket))

        self.sel = selectors.DefaultSelector()
        self.sockets: list[socket.socket] = []
        self.bound_ports: list[int] = []
        # Keyed by (src_ip, feedline_id, stream_type)
        self.stats: Dict[Tuple[str, int, int], StreamStats] = {}
        self.bad_packets: int = 0

        self._rx_buf = bytearray(self.max_pkt_bytes)
        self._rx_view = memoryview(self._rx_buf)
        self._files: Dict[str, object] = {}
        self._meta: Dict[str, dict] = {}
        self._seg_stats: Dict[str, StreamStats] = {}
        self._item_counts: Dict[str, int] = {}
        # Active ROI segment per (src_ip, fl): (seg_idx, tap, slots_tuple, stem)
        # Keying by (src_ip, fl) ensures LOIQ -> DDCIQ -> LOIQ starts a new segment
        # instead of merging distinct epochs into the old LOIQ file.
        self._roi_seg: Dict[Tuple[str, int], Tuple[int, str, tuple, str]] = {}
        # Bounded capture epoch counter & monotonic eviction floor so reusing an
        # evicted capture_id can never collide with or truncate an earlier file.
        self._cap_next_idx: "OrderedDict[Tuple[str, int, int, int], int]" = OrderedDict()
        self._cap_evict_floor: int = 0
        self._active_caps: "OrderedDict[tuple, _CaptureState]" = OrderedDict()
        self._completed_caps: "OrderedDict[tuple, str]" = OrderedDict()
        self.max_capture_bytes: int = 1 << 40  # 1 TiB safety cap against corrupt seeks

        if self.outdir is not None:
            self.outdir.mkdir(parents=True, exist_ok=True)
            if not self.overwrite and any(self.outdir.iterdir()):
                raise FileExistsError(
                    f"Output directory {self.outdir} is not empty; pass --overwrite or use a fresh directory"
                )

        self._open_sockets()

    def _open_sockets(self) -> None:
        warned_buf = False
        for port in self.ports:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.rcvbuf_bytes)
            actual = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            if actual < self.rcvbuf_bytes and not warned_buf:
                warned_buf = True
                _logger.warning(
                    "Kernel capped SO_RCVBUF to %d B (requested %d B). "
                    "For high-rate capture run: sudo sysctl -w net.core.rmem_max=134217728",
                    actual,
                    self.rcvbuf_bytes,
                )
            sock.bind((self.bind_ip, port))
            sock.setblocking(False)
            self.sockets.append(sock)
            self.bound_ports.append(sock.getsockname()[1])
            self.sel.register(sock, selectors.EVENT_READ)

    def _open_bin(self, key: str, filename: str, mode: str = "wb"):
        fh = self._files.get(key)
        if fh is None:
            assert self.outdir is not None
            fh = open(self.outdir / filename, mode)
            self._files[key] = fh
        return fh

    def _open_text(self, key: str, filename: str):
        fh = self._files.get(key)
        if fh is None:
            assert self.outdir is not None
            fh = open(self.outdir / filename, "w", encoding="utf-8")
            self._files[key] = fh
        return fh

    def _flush_meta(self, stem: str) -> None:
        meta = self._meta.get(stem)
        if meta is None or self.outdir is None:
            return
        seg = self._seg_stats.get(stem)
        out = dict(meta)
        if seg is not None:
            out["seq_gaps"] = seg.seq_gaps
            out["out_of_order"] = seg.out_of_order
            out["duplicates"] = seg.duplicates
        with open(self.outdir / f"{stem}.json", "w", encoding="utf-8") as mf:
            json.dump(out, mf, indent=2)

    def _close_stem(self, stem: str) -> None:
        for suffix in (".bin", ".idx", ".jsonl"):
            fh = self._files.pop(stem + suffix, None)
            if fh is not None:
                fh.close()
        self._flush_meta(stem)
        self._seg_stats.pop(stem, None)
        self._meta.pop(stem, None)
        self._item_counts.pop(stem, None)

    def _decode_and_validate(self, view: memoryview):
        hdr = parse_gen3_header(view)
        if hdr.stream_type == STREAM_IQ_ROI:
            return hdr, decode_roi_iq_packet(view)
        if hdr.stream_type == STREAM_PHOTON:
            return hdr, decode_photon_packet(view)
        if hdr.stream_type == STREAM_POSTAGE:
            return hdr, decode_postage_packet(view)
        if hdr.stream_type == STREAM_CAPTURE:
            return hdr, decode_capture_packet(view)
        if hdr.stream_type == STREAM_PATGEN:
            if hdr.payload_bytes == 0 or hdr.payload_bytes > 128 * 64 or (hdr.payload_bytes % 64) != 0:
                raise ValueError(
                    f"Invalid patgen payload_bytes={hdr.payload_bytes} (must be 64..8192, multiple of 64)"
                )
            return hdr, {"header": hdr}
        raise ValueError(f"Unknown Gen3 stream_type 0x{hdr.stream_type:02x}")

    def handle_datagram(self, view: memoryview, now: float, src_ip: str = "0.0.0.0") -> None:
        try:
            hdr, pkt = self._decode_and_validate(view)
        except ValueError:
            self.bad_packets += 1
            return

        skey = (src_ip, hdr.feedline_id, hdr.stream_type)
        st = self.stats.setdefault(skey, StreamStats())
        if st.first_rx_t is None:
            st.first_rx_t = now
        st.last_rx_t = now
        st.packets += 1
        st.bytes_total += len(view)
        st.payload_bytes += hdr.payload_bytes
        st.record_seq(hdr.seq_num)

        if hdr.stream_type in (STREAM_IQ_ROI, STREAM_CAPTURE) and (hdr.flags & 0x2):
            st.hw_drops += 1

        if self.outdir is None:
            return

        fl = hdr.feedline_id
        ip_id = _ip_tag(src_ip)
        if hdr.stream_type == STREAM_IQ_ROI:
            tap = pkt["tap"]
            slots_t = tuple(pkt["slots"])
            rkey = (src_ip, fl)
            prev = self._roi_seg.get(rkey)
            if prev is None:
                seg_idx = 0
                stem = f"roi_iq_{ip_id}_fl{fl}_{tap}_cfg{seg_idx}"
                self._roi_seg[rkey] = (seg_idx, tap, slots_t, stem)
            elif prev[1] != tap or prev[2] != slots_t:
                self._close_stem(prev[3])
                seg_idx = prev[0] + 1
                stem = f"roi_iq_{ip_id}_fl{fl}_{tap}_cfg{seg_idx}"
                self._roi_seg[rkey] = (seg_idx, tap, slots_t, stem)
            else:
                stem = prev[3]

            seg = self._seg_stats.setdefault(stem, StreamStats())
            seg.record_seq(hdr.seq_num)
            bin_f = self._open_bin(stem + ".bin", stem + ".bin")
            idx_f = self._open_bin(stem + ".idx", stem + ".idx")
            frame_off = self._item_counts.get(stem, 0)
            n_frames = pkt["iq_i16"].shape[0]
            bin_f.write(pkt["iq_i16"].tobytes())
            idx_f.write(
                _ROI_IDX_STRUCT.pack(
                    hdr.seq_num,
                    frame_off,
                    hdr.pps_secs,
                    hdr.pps_ns,
                    hdr.pps_subns,
                    hdr.cycle,
                    hdr.flags,
                )
            )
            self._item_counts[stem] = frame_off + n_frames
            meta = self._meta.setdefault(
                stem,
                {
                    "stream": "roi_iq",
                    "src_ip": src_ip,
                    "feedline_id": fl,
                    "tap": tap,
                    "slots": [list(s) for s in pkt["slots"]],
                    "dtype": "<i2",
                    "frame_shape": [16, 2],
                    "first_pps": [hdr.pps_secs, hdr.pps_ns, hdr.pps_subns],
                    "first_cycle": hdr.cycle,
                    "total_frames": 0,
                    "packets": 0,
                    "hw_drop_packets": 0,
                },
            )
            meta["total_frames"] = self._item_counts[stem]
            meta["packets"] += 1
            if pkt["dropped"]:
                meta["hw_drop_packets"] += 1

        elif hdr.stream_type == STREAM_PHOTON:
            stem = f"photons_{ip_id}_fl{fl}"
            seg = self._seg_stats.setdefault(stem, StreamStats())
            seg.record_seq(hdr.seq_num)
            bin_f = self._open_bin(stem + ".bin", stem + ".bin")
            idx_f = self._open_bin(stem + ".idx", stem + ".idx")
            rec_off = self._item_counts.get(stem, 0)
            n_rec = pkt["raw_records_u64"].shape[0]
            bin_f.write(pkt["raw_records_u64"].tobytes())
            idx_f.write(
                _PHOTON_IDX_STRUCT.pack(
                    hdr.seq_num,
                    rec_off,
                    hdr.pps_secs,
                    hdr.pps_ns,
                    hdr.pps_subns,
                    hdr.cycle,
                    hdr.flags,
                    pkt["live_cycle"],
                )
            )
            self._item_counts[stem] = rec_off + n_rec
            meta = self._meta.setdefault(
                stem,
                {
                    "stream": "photon",
                    "src_ip": src_ip,
                    "feedline_id": fl,
                    "record_version": pkt["record_version"],
                    "record_bytes": 16,
                    "total_records": 0,
                    "packets": 0,
                },
            )
            meta["total_records"] = self._item_counts[stem]
            meta["packets"] += 1

        elif hdr.stream_type == STREAM_POSTAGE:
            stem = f"postage_{ip_id}_fl{fl}"
            seg = self._seg_stats.setdefault(stem, StreamStats())
            seg.record_seq(hdr.seq_num)
            bin_f = self._open_bin(stem + ".bin", stem + ".bin")
            j_f = self._open_text(stem + ".jsonl", stem + ".jsonl")
            byte_off = self._item_counts.get(stem, 0)
            raw = pkt["iq_i16"].tobytes()
            bin_f.write(raw)
            self._item_counts[stem] = byte_off + len(raw)
            rec = {
                "seq_num": hdr.seq_num,
                "src_ip": src_ip,
                "byte_offset": byte_off,
                "n_samples": int(pkt["iq_i16"].shape[0]),
                "bin": pkt["bin"],
                "read": pkt["read"],
                "leadin": pkt["leadin"],
                "length": pkt["length"],
                "trig_cycle24": pkt["trig_cycle24"],
                "pps": [hdr.pps_secs, hdr.pps_ns, hdr.pps_subns],
                "live_cycle": hdr.cycle,
            }
            j_f.write(json.dumps(rec) + "\n")

        elif hdr.stream_type == STREAM_CAPTURE:
            beat_off = pkt["beat_offset"]
            pay = pkt["payload"]
            n_beats = len(pay) // 64
            if (beat_off + n_beats) * 64 > self.max_capture_bytes:
                self.bad_packets += 1
                return

            ep_sig = (hdr.pps_secs, hdr.pps_ns, hdr.pps_subns, hdr.cycle)
            base_key = (src_ip, fl, pkt["capture_id"], pkt["tap_id"])
            full_key = (src_ip, fl, pkt["capture_id"], pkt["tap_id"], ep_sig)

            # Ignore late duplicates arriving after this capture epoch completed and closed
            if full_key in self._completed_caps:
                self._completed_caps.move_to_end(full_key)
                return

            cstate = self._active_caps.get(full_key)
            if cstate is None:
                # Bound open incomplete capture descriptors so orphaned epochs cannot leak FDs
                while len(self._active_caps) >= _MAX_OPEN_CAPTURES:
                    _old_key, old_state = self._active_caps.popitem(last=False)
                    self._close_stem(old_state.stem)
                ep_idx = self._cap_next_idx.get(base_key, self._cap_evict_floor)
                self._cap_next_idx[base_key] = ep_idx + 1
                self._cap_next_idx.move_to_end(base_key)
                while len(self._cap_next_idx) > 4096:
                    _ev_key, ev_next = self._cap_next_idx.popitem(last=False)
                    if ev_next > self._cap_evict_floor:
                        self._cap_evict_floor = ev_next
                stem = f"capture_{ip_id}_fl{fl}_id{pkt['capture_id']}_tap{pkt['tap_id']}_ep{ep_idx}"
                cstate = _CaptureState(stem=stem)
                self._active_caps[full_key] = cstate
                self._seg_stats[stem] = cstate.seg_stats
            else:
                self._active_caps.move_to_end(full_key)
                stem = cstate.stem

            cstate.seg_stats.record_seq(hdr.seq_num)
            # Open with "wb" on first open (truncates any stale --overwrite suffix) and
            # keep open until completion; Python "wb" supports random seek().
            bin_f = self._open_bin(stem + ".bin", stem + ".bin", mode="wb")
            idx_f = self._open_bin(stem + ".idx", stem + ".idx", mode="wb")

            new_parts, overlap = cstate.intervals.add_and_diff(beat_off, beat_off + n_beats)
            for ns, ne in new_parts:
                bin_f.seek(ns * 64)
                rel_lo = (ns - beat_off) * 64
                rel_hi = (ne - beat_off) * 64
                bin_f.write(pay[rel_lo:rel_hi])
            # Record index entry for non-duplicate data or closing FINAL marker
            if new_parts or pkt["final"]:
                idx_f.write(_CAP_IDX_STRUCT.pack(hdr.seq_num, beat_off, len(pay), hdr.flags))

            meta = self._meta.setdefault(
                stem,
                {
                    "stream": "capture",
                    "src_ip": src_ip,
                    "feedline_id": fl,
                    "capture_id": pkt["capture_id"],
                    "tap_id": pkt["tap_id"],
                    "start_pps": [hdr.pps_secs, hdr.pps_ns, hdr.pps_subns],
                    "start_cycle": hdr.cycle,
                    "unique_beats": 0,
                    "max_end_beat": 0,
                    "total_bytes": 0,
                    "packets": 0,
                    "overlap_packets": 0,
                    "dropped": False,
                    "final_seen": False,
                    "transport_complete": False,
                    "contiguous": False,
                    "complete": False,
                },
            )
            meta["unique_beats"] = cstate.intervals.total
            meta["max_end_beat"] = max(meta["max_end_beat"], beat_off + n_beats)
            meta["total_bytes"] = meta["max_end_beat"] * 64
            meta["packets"] += 1
            if overlap:
                meta["overlap_packets"] += 1
            meta["dropped"] = meta["dropped"] or pkt["dropped"]
            meta["final_seen"] = meta["final_seen"] or pkt["final"]
            meta["transport_complete"] = (
                meta["final_seen"] and (meta["unique_beats"] == meta["max_end_beat"])
            )
            # Only a capture with zero transport loss AND zero hardware ring
            # drops is contiguous/complete for sample reconstruction (M3).
            meta["contiguous"] = bool(meta["transport_complete"] and not meta["dropped"])
            meta["complete"] = meta["contiguous"]
            if meta["transport_complete"]:
                self._active_caps.pop(full_key, None)
                self._completed_caps[full_key] = stem
                while len(self._completed_caps) > _MAX_COMPLETED_CAPS:
                    self._completed_caps.popitem(last=False)
                self._close_stem(stem)

    def poll_once(self, timeout: float = 0.05) -> int:
        """Drain queued datagrams across all sockets (bounded per socket to avoid starvation)."""
        received = 0
        events = self.sel.select(timeout=timeout)
        for key, _ in events:
            sock: socket.socket = key.fileobj  # type: ignore[assignment]
            for _ in range(self.max_per_socket):
                try:
                    nbytes, _ancdata, msg_flags, addr = sock.recvmsg_into([self._rx_buf])
                except BlockingIOError:
                    break
                if nbytes <= 0:
                    break
                if msg_flags & socket.MSG_TRUNC:
                    self.bad_packets += 1
                    continue
                now = time.monotonic()
                src_ip = addr[0] if addr else "0.0.0.0"
                self.handle_datagram(self._rx_view[:nbytes], now, src_ip=src_ip)
                received += 1
        return received

    def close(self) -> None:
        for sock in self.sockets:
            try:
                self.sel.unregister(sock)
            except Exception:
                pass
            sock.close()
        self.sockets.clear()
        self.sel.close()
        for fh in self._files.values():
            fh.close()
        self._files.clear()
        if self.outdir is not None:
            for stem in list(self._meta.keys()):
                self._flush_meta(stem)

    def stats_for_stream(self, stream_type: int) -> StreamStats:
        """Aggregate stats for a given stream_type across senders/feedlines."""
        agg = StreamStats()
        for (_ip, _fl, st_id), s in self.stats.items():
            if st_id != stream_type:
                continue
            agg.packets += s.packets
            agg.bytes_total += s.bytes_total
            agg.payload_bytes += s.payload_bytes
            agg.confirmed_gaps += s.seq_gaps
            agg.out_of_order += s.out_of_order
            agg.duplicates += s.duplicates
            agg.hw_drops += s.hw_drops
        return agg

    def format_summary(self) -> str:
        lines = []
        for (src_ip, fl, st_id) in sorted(self.stats):
            s = self.stats[(src_ip, fl, st_id)]
            name = STREAM_NAMES.get(st_id, f"0x{st_id:02x}")
            dt = max(1e-6, (s.last_rx_t or 0.0) - (s.first_rx_t or 0.0))
            mbps = (s.bytes_total * 8.0) / (dt * 1e6) if s.packets > 1 else 0.0
            lines.append(
                f"  {src_ip} fl{fl} {name:8s}: pkts={s.packets:10d}  bytes={s.bytes_total:12d}  "
                f"rate={mbps:8.2f} Mbps  gaps={s.seq_gaps}  ooo={s.out_of_order}  "
                f"dup={s.duplicates}  hw_drops={s.hw_drops}"
            )
        if self.bad_packets:
            lines.append(f"  bad_pkts: {self.bad_packets}")
        return "\n".join(lines) if lines else "  (no packets received)"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="0.0.0.0", help="Local bind IPv4 address")
    parser.add_argument(
        "--ports",
        default=",".join(str(p) for p in DEFAULT_PORTS),
        help="Comma-separated UDP ports to listen on (default: 50000,50001,50002,50003)",
    )
    parser.add_argument("--outdir", type=Path, default=None, help="Directory to record streams to disk")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty --outdir")
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = until Ctrl-C)")
    parser.add_argument("--report-interval", type=float, default=1.0, help="Status print period in seconds")
    parser.add_argument("--rcvbuf-mb", type=int, default=64, help="Requested socket SO_RCVBUF in MiB")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
    rx = Gen3UDPReceiver(
        bind_ip=args.bind,
        ports=ports,
        outdir=args.outdir,
        rcvbuf_bytes=args.rcvbuf_mb * 1024 * 1024,
        overwrite=args.overwrite,
    )

    stop = False

    def _on_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    _logger.info("Listening on %s ports %s (outdir=%s)", args.bind, rx.bound_ports, args.outdir)
    t_start = time.monotonic()
    t_next = t_start + args.report_interval
    try:
        while not stop:
            rx.poll_once(timeout=0.05)
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break
            if now >= t_next:
                print(f"[{now - t_start:7.1f}s]\n{rx.format_summary()}", flush=True)
                t_next = now + args.report_interval
    finally:
        rx.close()
    print(f"Final summary:\n{rx.format_summary()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
