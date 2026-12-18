"""Unit and loopback tests for the 100GbE QSFP28 drivers, decoders, and recorder."""
from __future__ import annotations

import json
import socket
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from mkidgen3.drivers.eth100g import (
    CMAC100G,
    Eth100GHierarchy,
    Eth100GUDP,
    EthCapturePkt,
    EthPhotonPkt,
    EthPostagePkt,
    GEN3_MAGIC,
    IQROISelect,
    STREAM_CAPTURE,
    STREAM_IQ_ROI,
    STREAM_PHOTON,
    STREAM_POSTAGE,
    _read64_atomic,
    decode_capture_packet,
    decode_photon_packet,
    decode_postage_packet,
    decode_roi_iq_packet,
    ip_to_u32,
    mac_to_u48,
    parse_gen3_header,
    u32_to_ip,
    u48_to_mac,
)
from mkidgen3.drivers.triggerv2 import TriggerSubsystemV2, ValvePosition, unpack_photons_v3

# Ensure scripts/ is importable for loopback testing gen3_udp_rx.py
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import gen3_udp_rx  # noqa: E402


class FakeMMIOIP:
    """Mixin implementing pynq DefaultIP read/write over an in-memory register dict."""

    def __init__(self, initial: dict[int, int] | None = None, on_read=None, on_write=None):
        self.regs: dict[int, int] = dict(initial or {})
        self.writes: list[tuple[int, int]] = []
        self._on_read = on_read
        self._on_write = on_write

    def read(self, offset: int) -> int:
        if self._on_read is not None:
            return self._on_read(offset)
        return self.regs.get(offset, 0)

    def write(self, offset: int, value: int) -> None:
        val = int(value) & 0xFFFF_FFFF
        self.writes.append((offset, val))
        self.regs[offset] = val
        if self._on_write is not None:
            self._on_write(offset, val)


def _bind_fake(cls, initial=None, on_read=None, on_write=None):
    obj = object.__new__(cls)
    FakeMMIOIP.__init__(obj, initial=initial, on_read=on_read, on_write=on_write)
    obj.read = FakeMMIOIP.read.__get__(obj, cls)
    obj.write = FakeMMIOIP.write.__get__(obj, cls)
    return obj


def _pack_common_hdr(
    stream_type: int,
    feedline_id: int,
    flags: int,
    payload_bytes: int,
    seq_num: int,
    pps_secs: int,
    pps_ns: int,
    pps_subns: int,
    cycle: int,
    meta32: bytes,
    version: int = 1,
) -> bytes:
    assert len(meta32) == 32
    cyc_word = (pps_subns & 0xFF) | ((cycle & ((1 << 44) - 1)) << 20)
    return struct.pack(
        "<HBBBBHQIIQ",
        GEN3_MAGIC,
        version,
        stream_type,
        feedline_id,
        flags,
        payload_bytes,
        seq_num,
        pps_secs,
        pps_ns,
        cyc_word,
    ) + meta32


# ---------------------------------------------------------------------------
# Wire header & stream decoder tests (bit-exact against Verilog RTL)
# ---------------------------------------------------------------------------


def test_network_helpers():
    assert ip_to_u32("10.10.10.10") == 0x0A0A0A0A
    assert u32_to_ip(0x0A0A0A01) == "10.10.10.1"
    assert mac_to_u48("02:0a:47:45:4e:33") == 0x020A47454E33
    assert u48_to_mac(0x020A47454E33) == "02:0a:47:45:4e:33"
    with pytest.raises(ValueError):
        mac_to_u48("02:0a:47")


def test_decode_roi_iq_packet_matches_verilog_layout():
    bins = [0, 7, 15, 255, 1024, 2047]
    slot_words = [(0x8000 | b) if i < len(bins) else 0 for i, b in enumerate(bins + [0] * (16 - len(bins)))]
    meta = struct.pack("<16H", *slot_words)
    n_frames = 4
    iq = np.arange(n_frames * 16 * 2, dtype="<i2").reshape(n_frames, 16, 2) - 50
    hdr = _pack_common_hdr(
        stream_type=STREAM_IQ_ROI,
        feedline_id=3,
        flags=0x03,
        payload_bytes=n_frames * 64,
        seq_num=0x1_0000_0005,
        pps_secs=1734500000,
        pps_ns=123456789,
        pps_subns=0xAB,
        cycle=0x1234_5678_9AB,
        meta32=meta,
    )
    pkt = decode_roi_iq_packet(hdr + iq.tobytes())
    assert pkt["header"].feedline_id == 3
    assert pkt["header"].seq_num == 0x1_0000_0005
    assert pkt["header"].pps_secs == 1734500000
    assert pkt["header"].pps_ns == 123456789
    assert pkt["header"].pps_subns == 0xAB
    assert pkt["header"].cycle == 0x1234_5678_9AB
    assert pkt["tap"] == "ddciq"
    assert pkt["dropped"] is True
    assert pkt["slots"][:6] == [(True, b) for b in bins]
    assert pkt["slots"][6:] == [(False, 0)] * 10
    np.testing.assert_array_equal(pkt["iq_i16"], iq)


def test_decode_photon_packet_roundtrips_with_unpack_photons_v3():
    recs = []
    for ph, bl, cyc, ch, rd, dt, pu in [
        (-1234, 42, 0x12345, 7, 1, -12, True),
        (5678, -99, 0x12346, 2047, 2, 33, False),
        (-1, 0, 0xABCDE, 512, 3, 0, False),
    ]:
        word128 = (
            (ph & 0xFFFF)
            | ((bl & 0xFFFF) << 16)
            | ((cyc & ((1 << 44) - 1)) << 32)
            | ((ch & 0x7FF) << 76)
            | ((rd & 0x3) << 87)
            | ((dt & 0xFF) << 113)
            | ((1 if pu else 0) << 121)
        )
        recs.append((word128 & 0xFFFF_FFFF_FFFF_FFFF, (word128 >> 64) & 0xFFFF_FFFF_FFFF_FFFF))
    raw_u64 = np.array(recs, dtype="<u8")
    live_cyc = 0x555_6667_7889
    meta = bytearray(32)
    struct.pack_into("<BBH", meta, 0, 0, 3, len(recs))
    meta[9:15] = live_cyc.to_bytes(6, "little")
    hdr = _pack_common_hdr(
        stream_type=STREAM_PHOTON,
        feedline_id=1,
        flags=0x01,
        payload_bytes=len(recs) * 16,
        seq_num=77,
        pps_secs=100,
        pps_ns=200,
        pps_subns=5,
        cycle=0x12345,
        meta32=bytes(meta),
    )
    pkt = decode_photon_packet(hdr + raw_u64.tobytes())
    assert pkt["record_version"] == 3
    assert pkt["flushed"] is True
    assert pkt["live_cycle"] == live_cyc
    unpacked = unpack_photons_v3(pkt["raw_records_u64"])
    assert list(unpacked["phase"]) == [-1234, 5678, -1]
    assert list(unpacked["baseline"]) == [42, -99, 0]
    assert list(unpacked["id"]) == [7, 2047, 512]
    assert list(unpacked["dt"]) == [-12, 33, 0]
    assert list(unpacked["pileup"]) == [True, False, False]


def test_decode_postage_packet_partial_length():
    samp_cnt = 20
    iq = np.stack([np.arange(samp_cnt, dtype="<i2"), -np.arange(samp_cnt, dtype="<i2")], axis=1)
    trig_cyc24 = 0xABCDEF
    meta = bytearray(32)
    struct.pack_into("<HBBB", meta, 0, 1337, 2, 64, 128)
    meta[5:8] = trig_cyc24.to_bytes(3, "little")
    struct.pack_into("<H", meta, 8, samp_cnt)

    hdr = _pack_common_hdr(
        stream_type=STREAM_POSTAGE,
        feedline_id=2,
        flags=0,
        payload_bytes=samp_cnt * 4,
        seq_num=9,
        pps_secs=55,
        pps_ns=66,
        pps_subns=7,
        cycle=0x99999,
        meta32=bytes(meta),
    )
    pkt = decode_postage_packet(hdr + iq.tobytes())
    assert pkt["bin"] == 1337
    assert pkt["read"] == 2
    assert pkt["leadin"] == 64
    assert pkt["length"] == 128
    assert pkt["trig_cycle24"] == trig_cyc24
    np.testing.assert_array_equal(pkt["iq_i16"], iq)


def test_decode_capture_packet():
    meta = struct.pack("<II", 0xCAFEBABE, 256) + bytes(24)
    payload = bytes(range(128))
    hdr = _pack_common_hdr(
        stream_type=STREAM_CAPTURE,
        feedline_id=4,
        flags=(5 << 4) | 0x3,
        payload_bytes=len(payload),
        seq_num=12,
        pps_secs=1,
        pps_ns=2,
        pps_subns=3,
        cycle=4,
        meta32=meta,
    )
    pkt = decode_capture_packet(hdr + payload)
    assert pkt["capture_id"] == 0xCAFEBABE
    assert pkt["beat_offset"] == 256
    assert pkt["tap_id"] == 5
    assert pkt["dropped"] is True
    assert pkt["final"] is True
    assert pkt["payload"] == payload


def test_decoders_reject_truncated_and_malformed_packets():
    with pytest.raises(ValueError, match="short"):
        parse_gen3_header(b"\x00" * 63)
    with pytest.raises(ValueError, match="magic"):
        parse_gen3_header(b"\x00" * 64)
    # Bad version
    bad_ver = _pack_common_hdr(STREAM_CAPTURE, 0, 0, 0, 0, 0, 0, 0, 0, bytes(32), version=2)
    with pytest.raises(ValueError, match="version"):
        parse_gen3_header(bad_ver)
    # Truncated capture (declares 64 B payload, only 32 B present)
    trunc_cap = _pack_common_hdr(STREAM_CAPTURE, 0, 1, 64, 0, 0, 0, 0, 0, bytes(32)) + b"\x00" * 32
    with pytest.raises(ValueError, match="mismatch"):
        decode_capture_packet(trunc_cap)
    # Misaligned ROI payload (70 bytes not multiple of 64)
    bad_roi = _pack_common_hdr(STREAM_IQ_ROI, 0, 0, 70, 0, 0, 0, 0, 0, bytes(32)) + b"\x00" * 70
    with pytest.raises(ValueError, match="multiple of 64"):
        decode_roi_iq_packet(bad_roi)
    # Photon rec_cnt disagrees with payload_bytes
    ph_meta = bytearray(32)
    struct.pack_into("<BBH", ph_meta, 0, 0, 3, 5)
    bad_ph = _pack_common_hdr(STREAM_PHOTON, 0, 0, 32, 0, 0, 0, 0, 0, bytes(ph_meta)) + b"\x00" * 32
    with pytest.raises(ValueError, match="disagrees"):
        decode_photon_packet(bad_ph)
    # Postage samp_cnt disagrees with payload_bytes
    ps_meta = bytearray(32)
    struct.pack_into("<H", ps_meta, 8, 10)
    bad_ps = _pack_common_hdr(STREAM_POSTAGE, 0, 0, 16, 0, 0, 0, 0, 0, bytes(ps_meta)) + b"\x00" * 16
    with pytest.raises(ValueError, match="disagrees"):
        decode_postage_packet(bad_ps)


# ---------------------------------------------------------------------------
# Driver CSR unit tests
# ---------------------------------------------------------------------------


def test_cmac_bring_up_fault_rejection_and_stats(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    rx_reads = [0x0, 0x3, 0x0, 0x3, 0x0, 0x3]

    def on_read(addr):
        if addr == CMAC100G.STAT_RX_STATUS:
            return rx_reads.pop(0) if rx_reads else 0x3
        if addr == CMAC100G.STAT_RX_BLOCK_LOCK:
            return 0xFFFFF
        return cmac.regs.get(addr, 0)

    cmac = _bind_fake(
        CMAC100G,
        initial={
            CMAC100G.STAT_TX_GOOD_PKTS_LO: 0x0000_000A,
            CMAC100G.STAT_TX_GOOD_PKTS_LO + 4: 0x0001,
            CMAC100G.STAT_RX_RSFEC_CORR_LO: 42,
        },
        on_read=on_read,
    )
    assert cmac.bring_up(rs_fec=True, loopback=False, timeout=1.0) is True
    assert (CMAC100G.RSFEC_CONF_ENABLE, 0x3) in cmac.writes
    assert (CMAC100G.RSFEC_CONF_IND_CORR, 0x7) in cmac.writes
    assert (CMAC100G.GT_RESET_REG, 0x1) in cmac.writes
    assert (CMAC100G.RESET_REG, 0xC000_0000) in cmac.writes
    assert (CMAC100G.CONF_TX_REG1, 0x10) in cmac.writes
    assert cmac.writes[-1] == (CMAC100G.CONF_TX_REG1, 0x1)

    st = cmac.stats()
    assert (CMAC100G.TICK_REG, 0x1) in cmac.writes
    assert st["tx_good_packets"] == (1 << 32) + 10
    assert st["rx_rsfec_corrected_cw"] == 42

    # Remote fault (0x23) and local fault (0x43) must NOT report link_up
    for fault_val in (0x23, 0x43):
        bad = _bind_fake(
            CMAC100G,
            initial={CMAC100G.STAT_RX_STATUS: fault_val, CMAC100G.STAT_RX_BLOCK_LOCK: 0xFFFFF},
        )
        assert bad.link_up is False
    # Timeout leaves TX disabled (0x0), not enabled
    dead = _bind_fake(CMAC100G, initial={CMAC100G.STAT_RX_STATUS: 0x0, CMAC100G.STAT_RX_BLOCK_LOCK: 0x0})
    assert dead.bring_up(timeout=0.0, poll_interval=0.0) is False
    assert dead.writes[-1] == (CMAC100G.CONF_TX_REG1, 0x0)


def test_eth_100g_udp_configure_fresh_arp_and_patgen(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    rep_reads = [1, 1, 2]  # first poll sees stale count 1, second sees fresh reply count 2

    def on_read(addr):
        if addr == Eth100GUDP.REG_RX_ARP_REP:
            return rep_reads.pop(0) if rep_reads else 2
        return udp.regs.get(addr, 0)

    udp = _bind_fake(
        Eth100GUDP,
        initial={
            Eth100GUDP.REG_STATUS: 0x4,  # arp_learned=1, tx_rst=0, rx_rst=0, cfg_busy=0
            Eth100GUDP.REG_LEARNED_MAC_LO: 0x33445566,
            Eth100GUDP.REG_LEARNED_MAC_HI: 0x1122,
            Eth100GUDP.REG_VERSION: 0x47330100,
        },
        on_read=on_read,
    )
    udp.qsfp_enable(resetl=True, lpmode=False, modsell=False)
    assert udp.regs[Eth100GUDP.REG_QSFP_CTRL] == 0x1

    # Explicit dst_mac disables auto_arp_mac by default
    udp.configure(local_ip="10.10.10.10", dst_ip="10.10.10.1", dst_mac="aa:bb:cc:dd:ee:ff", feedline_id=5)
    assert not (udp.regs[Eth100GUDP.REG_CTRL] & (1 << 3))

    # Without dst_mac, auto_arp_mac is enabled
    udp.configure(local_ip="10.10.10.10", dst_ip="10.10.10.1", feedline_id=5)
    assert udp.regs[Eth100GUDP.REG_CTRL] & (1 << 3)
    assert udp.regs[Eth100GUDP.REG_LOCAL_IP] == 0x0A0A0A0A
    assert udp.regs[Eth100GUDP.REG_DST_IP] == 0x0A0A0A01
    assert udp.regs[Eth100GUDP.REG_UDP_SRC_PORT] == (50000 | (5 << 16))
    assert udp.regs[Eth100GUDP.REG_CTRL] & (1 << 8)

    mac = udp.resolve_arp(timeout=0.5, retries=2)
    assert mac == "11:22:33:44:55:66"

    udp.start_patgen(payload_beats=64, gap_cycles=10, limit=1000)
    assert udp.regs[Eth100GUDP.REG_PATGEN_CFG] == (64 | (10 << 16))
    assert udp.regs[Eth100GUDP.REG_PATGEN_LIMIT] == 1000
    assert udp.regs[Eth100GUDP.REG_CTRL] & (1 << 4)
    udp.stop_patgen()
    assert not (udp.regs[Eth100GUDP.REG_CTRL] & (1 << 4))

    with pytest.raises(ValueError, match="payload_beats"):
        udp.start_patgen(payload_beats=1024)
    with pytest.raises(ValueError, match="limit"):
        udp.start_patgen(payload_beats=64, limit=1 << 32)


def test_iq_roi_select_quiesce_and_atomic_read64(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    status_seq = [0x1, 0x1, 0x0]  # active for two polls, then quiescent

    def on_read(addr):
        if addr == IQROISelect.REG_STATUS:
            return status_seq.pop(0) if status_seq else 0x0
        return roi.regs.get(addr, 0)

    roi = _bind_fake(IQROISelect, on_read=on_read)
    selected = roi.configure([10, 500, 2047], tap="ddciq", frames_per_pkt=64, feedline_id=2)
    assert selected == [10, 500, 2047]
    assert status_seq == []  # verified it polled until inactive
    assert roi.slots[:3] == [(True, 10), (True, 500), (True, 2047)]
    assert roi.slots[3:] == [(False, 0)] * 13
    assert roi.regs[IQROISelect.REG_CTRL] == (1 | (1 << 1) | (2 << 8) | (64 << 16))

    # Rollover-safe 64-bit read retries when hi increments mid-read
    reads = [1, 0xFFFF_FFFF, 2, 2, 0x0000_0001, 2]

    class RollIP:
        def read(self, _addr):
            return reads.pop(0)

    assert _read64_atomic(RollIP(), 0x10, 0x14) == (2 << 32) | 1

    with pytest.raises(ValueError, match="16"):
        roi.configure(range(17))
    with pytest.raises(ValueError, match="range"):
        roi.configure([2048])
    with pytest.raises(ValueError, match="tap"):
        roi.configure([0], tap="rawiq")


def test_packetizer_drivers_and_hierarchy(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    ph = _bind_fake(EthPhotonPkt, initial={EthPhotonPkt.REG_STATUS: (12 << 1) | 1, EthPhotonPkt.REG_PKT_COUNT: 9})
    ph.configure(enable=True, feedline_id=1, max_beats=64, flush_us=100.0)
    assert ph.regs[EthPhotonPkt.REG_FLUSH_CYCLES] == int(round(100.0 * 322.265625))
    assert ph.stats()["staged_recs"] == 12

    ps = _bind_fake(EthPostagePkt, initial={EthPostagePkt.REG_PKT_COUNT: 4})
    ps.configure(enable=True, feedline_id=2)
    assert ps.regs[EthPostagePkt.REG_CTRL] == (1 | (2 << 8))
    assert ps.stats()["pkt_count"] == 4

    # Mock EthCapturePkt advancing accept_gen / done_gen on CTRL.arm=1 (like RTL)
    cap_gen = [0]

    def cap_on_write(addr, val):
        if addr == EthCapturePkt.REG_CTRL and (val & 0x1):
            cap_gen[0] = (cap_gen[0] + 1) & 0xF
            cap.regs[EthCapturePkt.REG_STATUS] = 0x0006 | (cap_gen[0] << 8) | (cap_gen[0] << 12)

    cap = _bind_fake(EthCapturePkt, initial={EthCapturePkt.REG_STATUS: 0x0006}, on_write=cap_on_write)
    cap.arm_finite(target_beats=4096, capture_id=7, tap_id=5, beats_per_pkt=128, feedline_id=3)
    assert cap.regs[EthCapturePkt.REG_TARGET_BEATS] == 4096
    assert cap.regs[EthCapturePkt.REG_CAPTURE_ID] == 7
    st = cap.wait_done(timeout=0.5)
    assert st["wr_done"] and st["tx_done"] and not st["armed"] and st["done_gen"] == 1

    # Unchanged static STATUS 0x0006 (accept_gen never incremented) MUST fail ARM verification
    stale_cap = _bind_fake(EthCapturePkt, initial={EthCapturePkt.REG_STATUS: 0x0006})
    with pytest.raises(RuntimeError, match="accept_gen"):
        stale_cap.arm_finite(target_beats=64)

    with pytest.raises(ValueError, match="target_beats"):
        cap.arm_finite(target_beats=0)
    # Refuse re-arming while armed OR while TX is still draining after STOP (STATUS=0x2)
    busy_cap = _bind_fake(EthCapturePkt, initial={EthCapturePkt.REG_STATUS: 0x0001})
    with pytest.raises(RuntimeError, match="busy"):
        busy_cap.arm_finite(target_beats=64)
    draining_cap = _bind_fake(EthCapturePkt, initial={EthCapturePkt.REG_STATUS: 0x0002})
    with pytest.raises(RuntimeError, match="busy"):
        draining_cap.arm_finite(target_beats=64)

    # Persistent remote fault in CMAC stage 2 must disable TX (CONF_TX_REG1=0)
    cmac_rf = _bind_fake(
        CMAC100G,
        initial={
            CMAC100G.STAT_RX_STATUS: 0x23,  # aligned + status + remote_fault
            CMAC100G.STAT_RX_BLOCK_LOCK: 0xFFFFF,
        },
    )
    assert cmac_rf.bring_up(timeout=0.05, poll_interval=0.01) is False
    assert cmac_rf.regs[CMAC100G.CONF_TX_REG1] == 0x0

    # H15: Warm bring_up() MUST disable UDP TX & packetizers BEFORE calling cmac.bring_up()
    events = []
    udp_w = _bind_fake(
        Eth100GUDP,
        initial={Eth100GUDP.REG_CTRL: 0x1, Eth100GUDP.REG_STATUS: 0x0},
        on_write=lambda a, v: events.append(("udp_ctrl", v)) if a == Eth100GUDP.REG_CTRL else None,
    )
    ph_w = _bind_fake(
        EthPhotonPkt,
        on_write=lambda a, v: events.append(("ph_en", v & 1)) if a == EthPhotonPkt.REG_CTRL else None,
    )
    ps_w = _bind_fake(
        EthPostagePkt,
        on_write=lambda a, v: events.append(("ps_en", v & 1)) if a == EthPostagePkt.REG_CTRL else None,
    )

    class _FakeCMAC:
        def bring_up(self, **kwargs):
            events.append(("cmac_bring_up", True))
            return True

        def rx_status(self):
            return {"status": True, "aligned": True}

    hier = object.__new__(Eth100GHierarchy)
    hier.eth_100g_udp_0 = udp_w
    hier.cmac_usplus_0 = _FakeCMAC()
    hier.eth_photon_pkt_0 = ph_w
    hier.eth_postage_pkt_0 = ps_w
    res = hier.bring_up(
        local_ip="10.10.10.10", dst_ip="10.10.10.2", dst_mac="aa:bb:cc:dd:ee:ff",
        resolve_arp=False,
    )
    assert res["tx_enabled"] is True
    cmac_idx = next(i for i, e in enumerate(events) if e[0] == "cmac_bring_up")
    pre_cmac = events[:cmac_idx]
    assert any(e[0] == "udp_ctrl" and (e[1] & 1) == 0 and (e[1] & 0x100) for e in pre_cmac)
    assert ("ph_en", 0) in pre_cmac and ("ps_en", 0) in pre_cmac

    # H15b: Warm bring_up to destination B with dst_mac=None, resolve_arp=False MUST reset
    # fallback DST MAC to broadcast (never keep A's unicast MAC) and MUST NOT enable TX without learned MAC!
    res_b = hier.bring_up(
        local_ip="10.10.10.10", dst_ip="10.10.10.3", dst_mac=None, resolve_arp=False,
    )
    assert res_b["tx_enabled"] is False
    assert udp_w.regs[Eth100GUDP.REG_DST_MAC_LO] == 0xFFFF_FFFF
    assert udp_w.regs[Eth100GUDP.REG_DST_MAC_HI] == 0xFFFF
    assert (udp_w.regs[Eth100GUDP.REG_CTRL] & 1) == 0

    assert Eth100GHierarchy.checkhierarchy({"ip": {"cmac_usplus_0": {}, "eth_100g_udp_0": {}}})
    assert not Eth100GHierarchy.checkhierarchy({"ip": {"cmac_usplus_0": {}}})


def test_triggerv2_100g_mode_postage_lifecycle(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    # Match real Amaranth RTL: CSR `cmd_counts` updates immediately on write while
    # internal `hw_counts` stays active until flush completes (`flushed` starts 0 -> H13).
    cmd_counts = [0, 0, 0, 0]
    hw_counts = [0, 0, 0, 0]
    flushed_mask = [0]
    force_no_flush = [False]
    pending_w0 = [0]

    def on_read(addr):
        if addr == 0x18:
            w0 = 0
            for i, c in enumerate(cmd_counts):
                w0 |= (c & 0x7) << (3 * i)
            return w0
        if addr == 0x1C:
            return (flushed_mask[0] & 0xF) << 12
        return trig.regs.get(addr, 0)

    def on_write(addr, val):
        if addr == 0x18:
            pending_w0[0] = val
        elif addr == 0x1C:
            # Multi-word amaranth-soc commit on word 1
            for lane in range(4):
                new_c = (pending_w0[0] >> (3 * lane)) & 0x7
                cmd_counts[lane] = new_c
                old_hw = hw_counts[lane]
                if old_hw == 0 and new_c > 0:
                    hw_counts[lane] = new_c
                    flushed_mask[0] &= ~(1 << lane)
                elif old_hw != 0 and new_c == 0:
                    if not force_no_flush[0]:
                        hw_counts[lane] = 0
                        flushed_mask[0] |= (1 << lane)

    trig = _bind_fake(TriggerSubsystemV2, on_read=on_read, on_write=on_write)
    trig._is_eth_100g = True
    trig._init_state()
    assert trig.is_eth_100g is True
    assert trig.trigger_dma is None
    assert trig.postage_dma is None

    with pytest.raises(RuntimeError, match="trigger_subsystem_100g"):
        trig.capture_photons()
    with pytest.raises(RuntimeError, match="trigger_subsystem_100g"):
        trig.capture_postage([0])

    # H13: Fresh board (flushed==0, counts==0) with stray bin 4 postage=True MUST
    # reconcile cleanly without timing out waiting for never-started engines!
    trig.configure_channel(0, threshold=-750, holdoff=33, postage=False, enabled=False)
    trig.configure_channel(4, threshold=-600, holdoff=15, postage=True, enabled=True)
    lanes = trig.enable_postage_100g([0, 2], threshold=-500, holdoff=20)
    assert lanes == {0: [0, 2]}
    assert trig._en_shadow[0] is np.bool_(True)
    assert trig._postage_shadow[4] is np.bool_(False)  # stray bin 4 cleared (H4)
    assert trig._en_shadow[4] is np.bool_(True)        # stray bin 4 trigger preserved

    # Direct configure_channel() MUST NOT mutate postage while 100GbE postage is active (H4)
    with pytest.raises(RuntimeError, match="postage is active"):
        trig.configure_channel(4, threshold=-600, holdoff=15, postage=True, enabled=True)

    # Bulk configure() changing postage membership MUST fail atomically BEFORE touching bin 0
    thr_before = int(trig._thr_shadow[0])
    with pytest.raises(RuntimeError, match="postage is active"):
        trig.configure(np.full(2048, -123), np.full(2048, 7), postage_channels=[0, 2, 100])
    assert int(trig._thr_shadow[0]) == thr_before

    # Partial disable of bin 0 restores original threshold, holdoff, AND enabled=False (M6)
    trig.disable_postage_100g([0])
    assert trig._en_shadow[0] is np.bool_(False)
    assert int(trig._thr_shadow[0]) == -750
    assert int(trig._hold_shadow[0]) == 33
    assert list(trig._postage_100g_active.keys()) == [2]
    assert trig._postage_100g_lanes == {0}

    # Flush timeout on a genuinely running lane must raise RuntimeError — AND a
    # second retry while still unflushed (CSR count now reads 0!) MUST ALSO raise,
    # AND re-enabling after a rebound/timed-out flush with NO active/stray selection
    # MUST ALSO refuse to proceed until flushed (H13)!
    force_no_flush[0] = True
    with pytest.raises(RuntimeError, match="did not flush"):
        trig.disable_postage_100g(timeout=0.01)
    assert cmd_counts[0] == 0  # CSR already reads 0 while internal engine is still flushing
    with pytest.raises(RuntimeError, match="did not flush"):
        trig.disable_postage_100g(timeout=0.01)
    # Simulate rebound/cleared _postage_100g_active with pending flush still unresolved
    saved_active = dict(trig._postage_100g_active)
    trig._postage_100g_active = {}
    with pytest.raises(RuntimeError, match="did not flush"):
        trig.enable_postage_100g([2], threshold=-500, holdoff=20)
    trig._postage_100g_active = saved_active
    force_no_flush[0] = False
    trig.disable_postage_100g()
    assert trig._postage_100g_active == {}
    # Freshly configured bin 2 MUST return to reset default enabled=False, thr=0, hold=0 (M6)
    assert trig._en_shadow[2] is np.bool_(False)
    assert int(trig._thr_shadow[2]) == 0
    assert int(trig._hold_shadow[2]) == 0
    assert trig._shadow_valid[2] is np.bool_(False)

    # 5 bins on one lane must be rejected
    with pytest.raises(ValueError, match="per lane"):
        trig.enable_postage_100g([0, 2, 4, 6, 8], threshold=-500, holdoff=20)

    # Legacy overlay must reject enable_postage_100g
    legacy = _bind_fake(TriggerSubsystemV2)
    legacy._is_eth_100g = False
    legacy._init_state()
    with pytest.raises(RuntimeError, match="trigger_subsystem_100g"):
        legacy.enable_postage_100g([0], threshold=-500, holdoff=20)


def test_capture_hierarchy_noddr_eth100g_and_loiq(board, monkeypatch):
    from capturefakes import make_capture

    module = board.module("mkidgen3.drivers.capture")
    filter_loiq = module.FilterIQ(None)
    capture, fakes = make_capture(board, monkeypatch, ddr4_0=None, filter_loiq_0=filter_loiq)
    assert capture.has_pl_ddr is False
    assert capture.has_eth_100g is True
    assert capture.SOURCE_MAP["loiq"] == 5
    assert capture.IQ_MAP["loiq"] == 2
    assert capture.filter_iq["loiq"] is filter_loiq

    # Legacy PL-DDR window address (0x5_0000_0000) and unaligned address (0x1000_0008) MUST be rejected
    with pytest.raises(RuntimeError, match="PS HP0"):
        capture._check_arm(0x5_0000_0000, 4096, 4096)
    with pytest.raises(RuntimeError, match="64-byte aligned"):
        capture._check_arm(0x1000_0008, 64, 64)
    # Valid 64-byte-aligned PS HP0 low DDR address is accepted
    capture._check_arm(0x1000_0000, 4096, 4096)
    # Bulk PS-DDR captures (including looping_capture) are blocked cleanly on NODDR/ETH_100G
    with pytest.raises(module.CaptureNotSupported):
        capture.capture_iq(16, tap_location="loiq")
    with pytest.raises(module.CaptureNotSupported):
        capture.capture_adc(64)
    with pytest.raises(module.CaptureNotSupported):
        capture.capture_phase_pairs(16)
    with pytest.raises(module.CaptureNotSupported):
        capture.looping_capture("adc", 4096, [], lambda _b: None)

    # Active 100GbE capture must block switch rerouting AND keep_channels (H7)
    busy_cap = _bind_fake(EthCapturePkt, initial={EthCapturePkt.REG_STATUS: 0x0001})
    capture.attach_eth_capture(busy_cap)
    with pytest.raises(RuntimeError, match="100GbE capture is active"):
        capture.select_100g_tap("loiq")
    with pytest.raises(RuntimeError, match="100GbE capture is active"):
        capture._select_source("iqsweep")
    with pytest.raises(RuntimeError, match="100GbE capture is active"):
        capture.keep_channels("loiq", [0, 1])

    # H3: EthCapturePkt rejects datapath-in-reset, arm_rejected, aborted, and gen mismatch
    busy_cap.regs[EthCapturePkt.REG_STATUS] = 0x0016  # dp_in_reset=1
    with pytest.raises(RuntimeError, match="reset"):
        busy_cap.arm_finite(16)
    busy_cap.regs[EthCapturePkt.REG_STATUS] = 0x0026  # arm_rejected=1
    with pytest.raises(RuntimeError, match="rejected"):
        busy_cap.wait_done(timeout=0.05)
    busy_cap.regs[EthCapturePkt.REG_STATUS] = 0x0046  # aborted=1
    with pytest.raises(RuntimeError, match="aborted"):
        busy_cap.wait_done(timeout=0.05)
    busy_cap.regs[EthCapturePkt.REG_STATUS] = 0x0106  # accept_gen=1, done_gen=0
    with pytest.raises(RuntimeError, match="done_gen != accept_gen"):
        busy_cap.wait_done(timeout=0.05)

    # Once idle, active axis2mm DMA MUST block select_100g_tap and keep_channels (H7)
    busy_cap.regs[EthCapturePkt.REG_STATUS] = 0x0006
    fakes.axis2mm.reg0 = 1 << 31  # r_busy -> axis2mm.ready == False
    with pytest.raises(RuntimeError, match="axis2mm"):
        capture.select_100g_tap("loiq")
    with pytest.raises(RuntimeError, match="axis2mm"):
        capture.keep_channels("loiq", [0, 1])
    fakes.axis2mm.reg0 = 0

    # M5: Auto-resolve disabled axi_gpio_tapgate via active overlay without manual attach_tapgate
    class _FakeTapGate:
        def __init__(self, val=0):
            self.val = val
        def read(self, offset):
            return self.val
        def write(self, offset, val):
            self.val = val

    class _FakeOverlay:
        def __init__(self, tg_obj):
            self.axi_gpio_tapgate = tg_obj

    class _FakeDevice:
        def __init__(self, ol_obj):
            self.active_bitstream = ol_obj

    tg = _FakeTapGate(0)
    capture._tapgate = None
    capture.device = _FakeDevice(_FakeOverlay(tg))
    # loiq is ungated -> succeeds with gate=0 and does not modify gate
    tap_id = capture.select_100g_tap("loiq", enable_tapgate=False)
    assert tap_id == 5 and tg.val == 0
    # adc is gated -> auto-resolved via active_bitstream; rejected when enable_tapgate=False, enabled when True
    with pytest.raises(RuntimeError, match="tap gate"):
        capture.select_100g_tap("adc", enable_tapgate=False)
    assert capture.select_100g_tap("adc", enable_tapgate=True) == 0
    assert tg.val == 1

    tap_id = capture.select_100g_tap("loiq")
    assert tap_id == 5
    assert len(filter_loiq.keep) == 256
    assert fakes.switch.routes[-1] == 5

    capture.select_100g_tap("loiq", groups=[0, 1])
    assert filter_loiq.keep == [0, 1]

    # H14: Arm with explicit eth_capture when _eth_capture was unbound; subsequent
    # keep_channels() MUST remember that driver and block while it is armed!
    capture._eth_capture = None
    gen_box = [0]

    def _arm_write(addr, val):
        if addr == EthCapturePkt.REG_CTRL and (val & 1):
            gen_box[0] = (gen_box[0] + 1) & 0xF
            explicit_cap.regs[EthCapturePkt.REG_STATUS] = 0x0001 | (gen_box[0] << 8)

    explicit_cap = _bind_fake(EthCapturePkt, initial={EthCapturePkt.REG_STATUS: 0x0006}, on_write=_arm_write)
    assert capture.arm_100g_capture("loiq", target_beats=16, capture_id=7, eth_capture=explicit_cap) == 5
    with pytest.raises(RuntimeError, match="100GbE capture is active"):
        capture.keep_channels("loiq", [0, 1])


# ---------------------------------------------------------------------------
# Sequence tracker & end-to-end UDP loopback receiver tests
# ---------------------------------------------------------------------------


def test_stream_stats_reordering_duplicates_and_wraparound():
    # Out-of-order 0, 2, 1, 3 -> 0 gaps, 1 out-of-order
    s1 = gen3_udp_rx.StreamStats()
    for seq in (0, 2, 1, 3):
        s1.record_seq(seq)
    assert s1.seq_gaps == 0 and s1.out_of_order == 1 and s1.duplicates == 0

    # Wraparound 2^64-2 -> 0 skips 2^64-1 (1 gap, 0 ooo)
    s2 = gen3_udp_rx.StreamStats()
    s2.record_seq((1 << 64) - 2)
    s2.record_seq(0)
    assert s2.seq_gaps == 1 and s2.out_of_order == 0

    # Duplicate at 2^64-1 -> 0 gaps, 1 duplicate
    s3 = gen3_udp_rx.StreamStats()
    s3.record_seq((1 << 64) - 1)
    s3.record_seq((1 << 64) - 1)
    assert s3.seq_gaps == 0 and s3.duplicates == 1


def test_udp_receiver_loopback_all_streams_and_edge_cases(tmp_path):
    rx = gen3_udp_rx.Gen3UDPReceiver(bind_ip="127.0.0.1", ports=(0, 0, 0, 0), outdir=tmp_path, rcvbuf_bytes=1 << 20)
    p_ph, p_roi, p_ps, p_cap = rx.bound_ports

    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # 1. Two ROI IQ packets with a deliberate sequence gap, PLUS a 3rd packet changing slots -> rotates to cfg1
        bins0 = [3, 19, 1000]
        sw0 = [(0x8000 | b) if i < len(bins0) else 0 for i, b in enumerate(bins0 + [0] * 13)]
        roi_meta0 = struct.pack("<16H", *sw0)
        bins1 = [5, 42]
        sw1 = [(0x8000 | b) if i < len(bins1) else 0 for i, b in enumerate(bins1 + [0] * 14)]
        roi_meta1 = struct.pack("<16H", *sw1)

        iq0 = np.full((2, 16, 2), 11, dtype="<i2")
        iq1 = np.full((2, 16, 2), -22, dtype="<i2")
        iq2 = np.full((1, 16, 2), 33, dtype="<i2")
        for seq, arr, meta in [(0, iq0, roi_meta0), (2, iq1, roi_meta0), (3, iq2, roi_meta1)]:
            pkt = _pack_common_hdr(STREAM_IQ_ROI, 0, 0x0, arr.nbytes, seq, 10, 20, 3, 100 + seq, meta) + arr.tobytes()
            tx.sendto(pkt, ("127.0.0.1", p_roi))

        # 2. One photon packet with live_cycle preserved in index
        ph_u64 = np.array([[0x0001_0002_0003_0004, 0x0], [0x0005_0006_0007_0008, 0x0]], dtype="<u8")
        ph_meta = bytearray(32)
        struct.pack_into("<BBH", ph_meta, 0, 0, 3, 2)
        ph_meta[9:15] = (0x777_8889).to_bytes(6, "little")
        pkt_ph = _pack_common_hdr(STREAM_PHOTON, 0, 0, 32, 0, 10, 30, 0, 50, bytes(ph_meta)) + ph_u64.tobytes()
        tx.sendto(pkt_ph, ("127.0.0.1", p_ph))

        # 3. One labeled postage stamp (8 samples)
        ps_iq = np.arange(16, dtype="<i2").reshape(8, 2)
        ps_meta = bytearray(32)
        struct.pack_into("<HBBB", ps_meta, 0, 42, 1, 64, 128)
        ps_meta[5:8] = (0x123456).to_bytes(3, "little")
        struct.pack_into("<H", ps_meta, 8, 8)
        pkt_ps = _pack_common_hdr(STREAM_POSTAGE, 0, 0, 32, 0, 10, 40, 0, 60, bytes(ps_meta)) + ps_iq.tobytes()
        tx.sendto(pkt_ps, ("127.0.0.1", p_ps))

        # 4. Out-of-order capture packets (beat 1 arrives BEFORE beat 0) + truncated bad packet
        cap_b0 = b"\x11" * 64
        cap_b1 = b"\x22" * 64
        pkt_cap1 = _pack_common_hdr(STREAM_CAPTURE, 0, (5 << 4) | 0x1, 64, 1, 10, 50, 0, 70, struct.pack("<II", 99, 1) + bytes(24)) + cap_b1
        pkt_cap0 = _pack_common_hdr(STREAM_CAPTURE, 0, (5 << 4) | 0x0, 64, 0, 10, 50, 0, 70, struct.pack("<II", 99, 0) + bytes(24)) + cap_b0
        bad_trunc = _pack_common_hdr(STREAM_CAPTURE, 0, (5 << 4) | 0x1, 64, 2, 10, 50, 0, 70, struct.pack("<II", 99, 2) + bytes(24)) + b"\xFF" * 32
        tx.sendto(pkt_cap1, ("127.0.0.1", p_cap))
        tx.sendto(pkt_cap0, ("127.0.0.1", p_cap))
        tx.sendto(bad_trunc, ("127.0.0.1", p_cap))

        got = 0
        for _ in range(25):
            got += rx.poll_once(timeout=0.05)
            if got >= 8:
                break
        assert got == 8
    finally:
        tx.close()
        rx.close()

    assert rx.bad_packets == 1
    assert rx.stats_for_stream(STREAM_IQ_ROI).packets == 3
    assert rx.stats_for_stream(STREAM_IQ_ROI).seq_gaps == 1
    assert rx.stats_for_stream(STREAM_CAPTURE).packets == 2
    assert rx.stats_for_stream(STREAM_CAPTURE).seq_gaps == 0

    # Verify ROI segment rotation: cfg0 has 4 frames with bins0, cfg1 has 1 frame with bins1
    m0 = json.loads((tmp_path / "roi_iq_127_0_0_1_fl0_loiq_cfg0.json").read_text())
    m1 = json.loads((tmp_path / "roi_iq_127_0_0_1_fl0_loiq_cfg1.json").read_text())
    assert m0["total_frames"] == 4 and m0["slots"][:3] == [[True, 3], [True, 19], [True, 1000]]
    assert m1["total_frames"] == 1 and m1["slots"][:2] == [[True, 5], [True, 42]]
    reloaded0 = np.fromfile(tmp_path / "roi_iq_127_0_0_1_fl0_loiq_cfg0.bin", dtype="<i2").reshape(4, 16, 2)
    np.testing.assert_array_equal(reloaded0[:2], iq0)
    np.testing.assert_array_equal(reloaded0[2:], iq1)
    reloaded1 = np.fromfile(tmp_path / "roi_iq_127_0_0_1_fl0_loiq_cfg1.bin", dtype="<i2").reshape(1, 16, 2)
    np.testing.assert_array_equal(reloaded1, iq2)

    # Verify photon index preserved live_cycle
    idx_bytes = (tmp_path / "photons_127_0_0_1_fl0.idx").read_bytes()
    unpacked_idx = gen3_udp_rx._PHOTON_IDX_STRUCT.unpack(idx_bytes)
    assert unpacked_idx[7] == 0x777_8889

    # Verify out-of-order capture reconstructed in exact beat_offset order [cap_b0, cap_b1]
    cap_meta_disk = json.loads((tmp_path / "capture_127_0_0_1_fl0_id99_tap5_ep0.json").read_text())
    assert cap_meta_disk["transport_complete"] is True
    assert cap_meta_disk["contiguous"] is True
    assert cap_meta_disk["complete"] is True and cap_meta_disk["total_bytes"] == 128

    # M3 + L4: Hardware-overrun capture MUST have transport_complete=True, dropped=True,
    # contiguous=False, complete=False, AND closed captures must release _meta/_seg_stats.
    rx_mem = gen3_udp_rx.Gen3UDPReceiver(bind_ip="127.0.0.1", ports=(), outdir=tmp_path, overwrite=True)
    try:
        for cid in range(100, 125):
            cap_meta = bytearray(32)
            struct.pack_into("<IQ", cap_meta, 0, cid, 0)
            flags = (5 << 4) | 0x03  # tap=5, dropped=1, final=1
            pkt = _pack_common_hdr(STREAM_CAPTURE, 0, flags, 64, cid, 20, cid, 0, cid, bytes(cap_meta)) + (b"\xAA" * 64)
            rx_mem.handle_datagram(memoryview(pkt), float(cid), src_ip="127.0.0.1")
        assert len(rx_mem._meta) == 0
        assert len(rx_mem._seg_stats) == 0
        assert len(rx_mem._active_caps) == 0
        ov_disk = json.loads((tmp_path / "capture_127_0_0_1_fl0_id100_tap5_ep0.json").read_text())
        assert ov_disk["dropped"] is True
        assert ov_disk["transport_complete"] is True
        assert ov_disk["contiguous"] is False
        assert ov_disk["complete"] is False
    finally:
        rx_mem.close()
    assert (tmp_path / "capture_127_0_0_1_fl0_id99_tap5_ep0.bin").read_bytes() == cap_b0 + cap_b1

    # Verify non-empty outdir refuses silent clobber without overwrite=True
    with pytest.raises(FileExistsError):
        gen3_udp_rx.Gen3UDPReceiver(bind_ip="127.0.0.1", ports=(0,), outdir=tmp_path, overwrite=False)


def test_receiver_multi_sender_interleaved_duplicate_final_and_zero_final(tmp_path):
    """Regression suite for C4, H4, H5, H10, and M1."""
    # H5: decode_capture_packet accepts 0-byte FINAL, rejects 0-byte non-FINAL and >128 beats
    zero_final = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x1, 0, 10, 1, 2, 0, 3, struct.pack("<IQ", 7, 1 << 33) + bytes(20))
    dec = decode_capture_packet(zero_final)
    assert dec["final"] is True and dec["payload"] == b"" and dec["beat_offset"] == (1 << 33)

    zero_nonfinal = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x0, 0, 10, 1, 2, 0, 3, struct.pack("<IQ", 7, 0) + bytes(20))
    with pytest.raises(ValueError, match="Zero-length"):
        decode_capture_packet(zero_nonfinal)

    oversized = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x1, 129 * 64, 10, 1, 2, 0, 3, struct.pack("<IQ", 7, 0) + bytes(20)) + bytes(129 * 64)
    with pytest.raises(ValueError, match="<= 8192"):
        decode_capture_packet(oversized)

    rx = gen3_udp_rx.Gen3UDPReceiver(bind_ip="127.0.0.1", ports=(0,), outdir=tmp_path)
    try:
        # C4: Two senders with identical feedline, capture_id, tap_id -> separate files
        p_a = _pack_common_hdr(STREAM_CAPTURE, 0, (1 << 4) | 0x1, 64, 0, 100, 1, 0, 10, struct.pack("<IQ", 5, 0) + bytes(20)) + (b"\xAA" * 64)
        p_b = _pack_common_hdr(STREAM_CAPTURE, 0, (1 << 4) | 0x1, 64, 0, 100, 1, 0, 10, struct.pack("<IQ", 5, 0) + bytes(20)) + (b"\xBB" * 64)
        rx.handle_datagram(memoryview(p_a), 1.0, src_ip="10.0.0.1")
        rx.handle_datagram(memoryview(p_b), 1.1, src_ip="10.0.0.2")

        # H10: Duplicate FINAL after completion must NOT truncate .idx or overwrite .bin
        idx_before = (tmp_path / "capture_10_0_0_1_fl0_id5_tap1_ep0.idx").read_bytes()
        dup_a = _pack_common_hdr(STREAM_CAPTURE, 0, (1 << 4) | 0x1, 64, 0, 100, 1, 0, 10, struct.pack("<IQ", 5, 0) + bytes(20)) + (b"\xCC" * 64)
        rx.handle_datagram(memoryview(dup_a), 1.2, src_ip="10.0.0.1")
        assert (tmp_path / "capture_10_0_0_1_fl0_id5_tap1_ep0.idx").read_bytes() == idx_before
        assert (tmp_path / "capture_10_0_0_1_fl0_id5_tap1_ep0.bin").read_bytes() == b"\xAA" * 64
        assert (tmp_path / "capture_10_0_0_2_fl0_id5_tap1_ep0.bin").read_bytes() == b"\xBB" * 64

        # H10 + H5: Interleaved epochs A0, B0, A1(zero-byte FINAL), B1(FINAL) -> two complete files
        a0 = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x0, 64, 0, 200, 1, 0, 1, struct.pack("<IQ", 8, 0) + bytes(20)) + (b"\x11" * 64)
        b0 = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x0, 64, 0, 200, 2, 0, 2, struct.pack("<IQ", 8, 0) + bytes(20)) + (b"\x22" * 64)
        a1 = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x1, 0,  1, 200, 1, 0, 1, struct.pack("<IQ", 8, 1) + bytes(20))
        b1 = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x1, 64, 1, 200, 2, 0, 2, struct.pack("<IQ", 8, 1) + bytes(20)) + (b"\x33" * 64)
        for p in (a0, b0, a1, b1):
            rx.handle_datagram(memoryview(p), 2.0, src_ip="10.0.0.9")
    finally:
        rx.close()

    ma = json.loads((tmp_path / "capture_10_0_0_9_fl0_id8_tap2_ep0.json").read_text())
    mb = json.loads((tmp_path / "capture_10_0_0_9_fl0_id8_tap2_ep1.json").read_text())
    assert ma["complete"] is True and ma["total_bytes"] == 64
    assert mb["complete"] is True and mb["total_bytes"] == 128
    assert (tmp_path / "capture_10_0_0_9_fl0_id8_tap2_ep0.bin").read_bytes() == b"\x11" * 64
    assert (tmp_path / "capture_10_0_0_9_fl0_id8_tap2_ep1.bin").read_bytes() == (b"\x22" * 64) + (b"\x33" * 64)

    # Offset overflow (1 << 60 > 48-bit RTL counter) must be rejected cleanly without crashing seek()
    bad_off = _pack_common_hdr(STREAM_CAPTURE, 0, (2 << 4) | 0x1, 64, 0, 1, 1, 0, 1, struct.pack("<IQ", 9, 1 << 60) + bytes(20)) + bytes(64)
    with pytest.raises(ValueError, match="48-bit"):
        decode_capture_packet(bad_off)

    # ROI tap switch LOIQ -> DDCIQ -> LOIQ with identical slots MUST create 3 separate segments
    # with 0 false sequence gaps, AND release _item_counts on closed segments.
    roi_dir = tmp_path / "roi_epochs"
    rx_roi = gen3_udp_rx.Gen3UDPReceiver(bind_ip="127.0.0.1", ports=(), outdir=roi_dir)
    try:
        rx_roi.handle_datagram(memoryview(bad_off), 1.0, src_ip="10.0.0.5")
        assert rx_roi.bad_packets == 1

        sw = [(0x8000 | 7)] + [0] * 15
        meta = struct.pack("<16H", *sw)
        iq = np.ones((1, 16, 2), dtype="<i2")
        for seq, flags in [(0, 0x0), (1, 0x1), (2, 0x0)]:  # LOIQ -> DDCIQ -> LOIQ
            p = _pack_common_hdr(STREAM_IQ_ROI, 0, flags, iq.nbytes, seq, 10, seq, 0, seq, meta) + iq.tobytes()
            rx_roi.handle_datagram(memoryview(p), float(seq), src_ip="10.0.0.5")
        assert len(rx_roi._item_counts) == 1  # previous 2 segments closed & popped
    finally:
        rx_roi.close()

    e0 = json.loads((roi_dir / "roi_iq_10_0_0_5_fl0_loiq_cfg0.json").read_text())
    e1 = json.loads((roi_dir / "roi_iq_10_0_0_5_fl0_ddciq_cfg1.json").read_text())
    e2 = json.loads((roi_dir / "roi_iq_10_0_0_5_fl0_loiq_cfg2.json").read_text())
    assert e0["packets"] == 1 and e0["seq_gaps"] == 0
    assert e1["packets"] == 1 and e1["seq_gaps"] == 0
    assert e2["packets"] == 1 and e2["seq_gaps"] == 0

    # Eviction floor check: after 4,097 distinct capture IDs, reusing cid=0 MUST NOT
    # overwrite or truncate capture_..._id0_tap1_ep0.bin!
    ev_dir = tmp_path / "cap_evict"
    rx_ev = gen3_udp_rx.Gen3UDPReceiver(bind_ip="127.0.0.1", ports=(), outdir=ev_dir)
    try:
        # Write cid=0 with 0x41, then saturate _cap_next_idx past 4,096 entries (use tiny dummy entries)
        p0 = _pack_common_hdr(STREAM_CAPTURE, 0, (1 << 4) | 0x1, 64, 0, 1, 0, 0, 0, struct.pack("<IQ", 0, 0) + bytes(20)) + (b"\x41" * 64)
        rx_ev.handle_datagram(memoryview(p0), 1.0, src_ip="10.0.0.8")
        for cid in range(1, 4098):
            rx_ev._cap_next_idx[("10.0.0.8", 0, cid, 1)] = 1
        # Next capture on cid=0 triggers eviction of cid=0 -> _cap_evict_floor >= 1 -> writes ep1, preserving ep0!
        p_ev = _pack_common_hdr(STREAM_CAPTURE, 0, (1 << 4) | 0x1, 64, 1, 2, 0, 0, 0, struct.pack("<IQ", 9999, 0) + bytes(20)) + (b"\x43" * 64)
        rx_ev.handle_datagram(memoryview(p_ev), 2.0, src_ip="10.0.0.8")
        p0_new = _pack_common_hdr(STREAM_CAPTURE, 0, (1 << 4) | 0x1, 64, 2, 3, 0, 0, 0, struct.pack("<IQ", 0, 0) + bytes(20)) + (b"\x42" * 64)
        rx_ev.handle_datagram(memoryview(p0_new), 3.0, src_ip="10.0.0.8")
    finally:
        rx_ev.close()
    assert (ev_dir / "capture_10_0_0_8_fl0_id0_tap1_ep0.bin").read_bytes() == b"\x41" * 64
    assert (ev_dir / "capture_10_0_0_8_fl0_id0_tap1_ep1.bin").read_bytes() == b"\x42" * 64
