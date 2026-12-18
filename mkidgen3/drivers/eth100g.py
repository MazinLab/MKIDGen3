"""Drivers for the 100GbE QSFP28 transport stack and 16-pixel ROI IQ streamer.

Binds automatically to the Vivado 2026.1 IP and RTL module references on the
``qsfp-100gbe`` branch (both standalone ``qsfp_100g_test`` and integrated
``gen3_top`` with ``ETH_100G=1``):

* ``CMAC100G``         -> ``xilinx.com:ip:cmac_usplus:3.1`` (IEEE 802.3bj RS-FEC)
* ``Eth100GUDP``       -> ``xilinx.com:module_ref:eth_100g_udp:1.0``
* ``IQROISelect``      -> ``xilinx.com:module_ref:iq_roi_select:1.0``
* ``EthPhotonPkt``     -> ``xilinx.com:module_ref:eth_photon_pkt:1.0``
* ``EthPostagePkt``    -> ``xilinx.com:module_ref:eth_postage_pkt:1.0``
* ``EthCapturePkt``    -> ``xilinx.com:module_ref:eth_capture_pkt:1.0``
* ``Eth100GHierarchy`` -> ``eth_100g`` BD hierarchy wrapper

Also provides the Gen3 64-byte UDP application header parser and stream
decoders shared with host-side receivers.
"""
from __future__ import annotations

import ipaddress
import logging
import struct
import time
import weakref
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

try:
    from pynq import DefaultHierarchy, DefaultIP
    _PYNQ = True
except Exception:  # pragma: no cover - allows off-board import and testing
    DefaultIP = object
    DefaultHierarchy = object
    _PYNQ = False

_logger = logging.getLogger(__name__)

# Weak registry of bound EthCapturePkt instances (keyed by device id) so
# CaptureHierarchy can refuse to switch the shared capture switch while a
# 100GbE bulk capture is active.
_BOUND_ETH_CAPTURE: dict[int, "weakref.ref[EthCapturePkt]"] = {}


def get_bound_eth_capture(device=None) -> Optional["EthCapturePkt"]:
    """Return the active bound EthCapturePkt for ``device`` (or default), if alive."""
    ref = _BOUND_ETH_CAPTURE.get(id(device))
    if ref is None and device is not None:
        ref = _BOUND_ETH_CAPTURE.get(id(None))
    return ref() if ref is not None else None

# ---------------------------------------------------------------------------
# Gen3 100GbE UDP wire format (64-byte Beat 0 application header)
# ---------------------------------------------------------------------------

GEN3_MAGIC = 0x4733  # "3G" little-endian
GEN3_VERSION = 1
GEN3_HDR_BYTES = 64

STREAM_PHOTON = 0
STREAM_IQ_ROI = 1
STREAM_POSTAGE = 2
STREAM_CAPTURE = 3
STREAM_PATGEN = 0xFF

DEFAULT_PORTS = (50000, 50001, 50002, 50003)

# First 32 bytes: <HBBBBHQII8s  (last 8 bytes = subns[7:0], rsvd[11:0], cycle[43:0])
_HDR_COMMON = struct.Struct("<HBBBBHQIIQ")


@dataclass(frozen=True)
class Gen3PacketHeader:
    magic: int
    version: int
    stream_type: int
    feedline_id: int
    flags: int
    payload_bytes: int
    seq_num: int
    pps_secs: int
    pps_ns: int
    pps_subns: int
    cycle: int
    meta_raw: bytes


def parse_gen3_header(buf: bytes | memoryview) -> Gen3PacketHeader:
    """Decode the 64-byte Gen3 common UDP application header."""
    if len(buf) < GEN3_HDR_BYTES:
        raise ValueError(f"Packet too short ({len(buf)} bytes, need >= 64)")
    (
        magic,
        version,
        stream_type,
        feedline_id,
        flags,
        payload_bytes,
        seq_num,
        pps_secs,
        pps_ns,
        cyc_word,
    ) = _HDR_COMMON.unpack_from(buf, 0)
    if magic != GEN3_MAGIC:
        raise ValueError(f"Bad Gen3 magic 0x{magic:04x} (expected 0x{GEN3_MAGIC:04x})")
    if version != GEN3_VERSION:
        raise ValueError(f"Unsupported Gen3 header version {version} (expected {GEN3_VERSION})")
    expected_len = GEN3_HDR_BYTES + payload_bytes
    if len(buf) != expected_len:
        raise ValueError(
            f"Datagram length mismatch: got {len(buf)} bytes, header declares "
            f"{payload_bytes} payload bytes ({expected_len} total)"
        )
    pps_subns = cyc_word & 0xFF
    cycle = (cyc_word >> 20) & ((1 << 44) - 1)
    return Gen3PacketHeader(
        magic=magic,
        version=version,
        stream_type=stream_type,
        feedline_id=feedline_id,
        flags=flags,
        payload_bytes=payload_bytes,
        seq_num=seq_num,
        pps_secs=pps_secs,
        pps_ns=pps_ns,
        pps_subns=pps_subns,
        cycle=cycle,
        meta_raw=bytes(buf[32:64]),
    )


def decode_roi_iq_packet(buf: bytes | memoryview) -> dict:
    """Decode a stream_type=1 16-pixel ROI IQ packet into header, slot config,
    and int16 array of shape (n_frames, 16, 2) = [I, Q]."""
    hdr = parse_gen3_header(buf)
    if hdr.stream_type != STREAM_IQ_ROI:
        raise ValueError(f"Expected stream_type={STREAM_IQ_ROI}, got {hdr.stream_type}")
    if hdr.payload_bytes == 0 or (hdr.payload_bytes % 64) != 0:
        raise ValueError(f"Invalid ROI IQ payload_bytes={hdr.payload_bytes} (must be positive multiple of 64)")
    n_frames = hdr.payload_bytes // 64
    if n_frames > 128:
        raise ValueError(f"ROI IQ frame count {n_frames} exceeds max 128")
    slot_words = struct.unpack("<16H", hdr.meta_raw)
    slots = [(bool(w & 0x8000), w & 0x7FF) for w in slot_words]
    pay = memoryview(buf)[GEN3_HDR_BYTES : GEN3_HDR_BYTES + hdr.payload_bytes]
    iq_i16 = np.frombuffer(pay, dtype="<i2").reshape(n_frames, 16, 2)
    return {
        "header": hdr,
        "tap": "ddciq" if (hdr.flags & 0x1) else "loiq",
        "dropped": bool(hdr.flags & 0x2),
        "slots": slots,
        "iq_i16": iq_i16,
    }


def decode_postage_packet(buf: bytes | memoryview) -> dict:
    """Decode a stream_type=2 labeled postage stamp UDP packet."""
    hdr = parse_gen3_header(buf)
    if hdr.stream_type != STREAM_POSTAGE:
        raise ValueError(f"Expected stream_type={STREAM_POSTAGE}, got {hdr.stream_type}")
    bin_id, read_tag, leadin, length = struct.unpack_from("<HBBB", hdr.meta_raw, 0)
    c0, c1, c2 = struct.unpack_from("<BBB", hdr.meta_raw, 5)
    trig_cyc24 = c0 | (c1 << 8) | (c2 << 16)
    (samp_cnt,) = struct.unpack_from("<H", hdr.meta_raw, 8)
    if samp_cnt == 0 or samp_cnt > 256:
        raise ValueError(f"Invalid postage sample count {samp_cnt} (expected 1..256)")
    if hdr.payload_bytes != samp_cnt * 4:
        raise ValueError(
            f"Postage payload_bytes={hdr.payload_bytes} disagrees with samp_cnt={samp_cnt} ({samp_cnt * 4} B)"
        )
    pay = memoryview(buf)[GEN3_HDR_BYTES : GEN3_HDR_BYTES + hdr.payload_bytes]
    iq_i16 = np.frombuffer(pay, dtype="<i2").reshape(samp_cnt, 2)
    return {
        "header": hdr,
        "bin": bin_id,
        "read": read_tag,
        "leadin": leadin,
        "length": length,
        "trig_cycle24": trig_cyc24,
        "iq_i16": iq_i16,
    }


def decode_photon_packet(buf: bytes | memoryview) -> dict:
    """Decode a stream_type=0 triggered photon UDP packet.

    Returns raw little-endian ``uint64`` pairs of shape ``(n_records, 2)``
    ready for ``mkidgen3.drivers.triggerv2.unpack_photons``.
    """
    hdr = parse_gen3_header(buf)
    if hdr.stream_type != STREAM_PHOTON:
        raise ValueError(f"Expected stream_type={STREAM_PHOTON}, got {hdr.stream_type}")
    _, rec_ver, rec_cnt = struct.unpack_from("<BBH", hdr.meta_raw, 0)
    if rec_ver != 3:
        raise ValueError(f"Unsupported photon record_version={rec_ver} (expected 3)")
    if rec_cnt == 0 or rec_cnt > 512:
        raise ValueError(f"Invalid photon record count {rec_cnt} (expected 1..512)")
    if hdr.payload_bytes != rec_cnt * 16:
        raise ValueError(
            f"Photon payload_bytes={hdr.payload_bytes} disagrees with rec_cnt={rec_cnt} ({rec_cnt * 16} B)"
        )
    # live_cycle[43:0] starts at byte offset 32 + 9 = 41 (bit 72 of meta_raw)
    live_cyc = int.from_bytes(hdr.meta_raw[9:15], "little") & ((1 << 44) - 1)
    pay = memoryview(buf)[GEN3_HDR_BYTES : GEN3_HDR_BYTES + hdr.payload_bytes]
    raw_u64 = np.frombuffer(pay, dtype="<u8").reshape(rec_cnt, 2)
    return {
        "header": hdr,
        "record_version": rec_ver,
        "flushed": bool(hdr.flags & 0x1),
        "live_cycle": live_cyc,
        "raw_records_u64": raw_u64,
    }


def decode_capture_packet(buf: bytes | memoryview) -> dict:
    """Decode a stream_type=3 bulk capture UDP packet.

    Accepts 64-byte-aligned payloads up to the RTL maximum of 128 beats
    (8,192 B), plus 0-byte closing headers when ``FLAG_FINAL`` (bit 0) is set.
    Reads the full 64-bit ``beat_offset`` from bytes 36..43 (backwards
    compatible with 32-bit offsets whose upper bytes are zero).
    """
    hdr = parse_gen3_header(buf)
    if hdr.stream_type != STREAM_CAPTURE:
        raise ValueError(f"Expected stream_type={STREAM_CAPTURE}, got {hdr.stream_type}")
    is_final = bool(hdr.flags & 0x1)
    if hdr.payload_bytes > 128 * 64 or (hdr.payload_bytes % 64) != 0:
        raise ValueError(
            f"Invalid capture payload_bytes={hdr.payload_bytes} (must be multiple of 64, <= 8192)"
        )
    if hdr.payload_bytes == 0 and not is_final:
        raise ValueError("Zero-length capture packet is only valid with FLAG_FINAL set")
    capture_id, beat_offset = struct.unpack_from("<IQ", hdr.meta_raw, 0)
    if beat_offset >= (1 << 48):
        raise ValueError(
            f"Invalid capture beat_offset={beat_offset:#x} (exceeds 48-bit RTL counter width)"
        )
    pay = bytes(buf[GEN3_HDR_BYTES : GEN3_HDR_BYTES + hdr.payload_bytes])
    return {
        "header": hdr,
        "capture_id": capture_id,
        "beat_offset": beat_offset,
        "tap_id": (hdr.flags >> 4) & 0xF,
        "dropped": bool(hdr.flags & 0x2),
        "final": is_final,
        "payload": pay,
    }


# ---------------------------------------------------------------------------
# Network address helpers
# ---------------------------------------------------------------------------

def ip_to_u32(ip: str | int) -> int:
    if isinstance(ip, int):
        return ip & 0xFFFF_FFFF
    return int(ipaddress.IPv4Address(ip))


def u32_to_ip(val: int) -> str:
    return str(ipaddress.IPv4Address(val & 0xFFFF_FFFF))


def mac_to_u48(mac: str | int) -> int:
    if isinstance(mac, int):
        return mac & 0xFFFF_FFFF_FFFF
    parts = mac.replace("-", ":").split(":")
    if len(parts) != 6:
        raise ValueError(f"Invalid MAC address: {mac!r}")
    val = 0
    for p in parts:
        val = (val << 8) | int(p, 16)
    return val


def u48_to_mac(val: int) -> str:
    return ":".join(f"{(val >> (8 * i)) & 0xFF:02x}" for i in range(5, -1, -1))


# ---------------------------------------------------------------------------
# AMD cmac_usplus:3.1 driver (PG203 offsets verified against Vivado 2026.1)
# ---------------------------------------------------------------------------

class CMAC100G(DefaultIP):
    """AXI-Lite driver for AMD UltraScale+ 100G CMAC with IEEE 802.3bj RS-FEC."""

    bindto = ["xilinx.com:ip:cmac_usplus:3.1"]

    GT_RESET_REG = 0x0000
    RESET_REG = 0x0004
    CONF_TX_REG1 = 0x000C
    CONF_RX_REG1 = 0x0014
    GT_LOOPBACK_REG = 0x0090
    STAT_TX_STATUS = 0x0200
    STAT_RX_STATUS = 0x0204
    STAT_RX_BLOCK_LOCK = 0x020C
    TICK_REG = 0x02B0
    STAT_TX_TOTAL_PKTS_LO = 0x0500
    STAT_TX_GOOD_PKTS_LO = 0x0508
    STAT_TX_GOOD_BYTES_LO = 0x0518
    STAT_RX_TOTAL_PKTS_LO = 0x0608
    STAT_RX_GOOD_PKTS_LO = 0x0610
    STAT_RX_GOOD_BYTES_LO = 0x0620
    STAT_RX_BAD_FCS_LO = 0x06C0
    RSFEC_CONF_IND_CORR = 0x1000
    STAT_RX_RSFEC_CORR_LO = 0x1008
    STAT_RX_RSFEC_UNCORR_LO = 0x1010
    RSFEC_CONF_ENABLE = 0x107C

    def _read48(self, lo_addr: int) -> int:
        lo = self.read(lo_addr) & 0xFFFF_FFFF
        hi = self.read(lo_addr + 4) & 0xFFFF
        return lo | (hi << 32)

    def bring_up(
        self,
        rs_fec: bool = True,
        loopback: bool = False,
        timeout: float = 5.0,
        poll_interval: float = 0.05,
    ) -> bool:
        """Initialize CMAC + RS-FEC and wait for RX lane alignment.

        Follows the PG203 bring-up sequence: enable RS-FEC (Clause 91) before
        releasing RX/TX, assert ``ctl_tx_send_rfi`` (0x10) + ``ctl_rx_enable``,
        wait for ``stat_rx_aligned`` (bit 1 of 0x0204), then switch TX to
        normal data mode (``ctl_tx_enable = 1``).
        """
        # Disable TX/RX while changing FEC/loopback mode
        self.write(self.CONF_TX_REG1, 0x0)
        self.write(self.CONF_RX_REG1, 0x0)

        if rs_fec:
            self.write(self.RSFEC_CONF_ENABLE, 0x3)  # TX + RX RS-FEC on
            self.write(self.RSFEC_CONF_IND_CORR, 0x7)  # indication + correction on
        else:
            self.write(self.RSFEC_CONF_ENABLE, 0x0)
            self.write(self.RSFEC_CONF_IND_CORR, 0x0)

        self.write(self.GT_LOOPBACK_REG, 0x1 if loopback else 0x0)

        # Pulse GT_RESET_REG so GTY RX PMA/PCS cleanly enters/exits loopback,
        # then reset CMAC TX/RX cores (bits 31 and 30) and release.
        self.write(self.GT_RESET_REG, 0x1)
        time.sleep(0.01)
        self.write(self.GT_RESET_REG, 0x0)
        time.sleep(0.02)
        self.write(self.RESET_REG, 0xC000_0000)
        time.sleep(0.01)
        self.write(self.RESET_REG, 0x0000_0000)
        time.sleep(0.02)

        # Enable RX and transmit Remote Fault Indication until RX aligns cleanly.
        # Sleep briefly and perform a throwaway status read so RX reset default
        # register values cannot pass as live alignment.
        self.write(self.CONF_RX_REG1, 0x1)
        self.write(self.CONF_TX_REG1, 0x10)  # ctl_tx_send_rfi = 1
        time.sleep(0.02)
        self.rx_status()

        deadline = time.monotonic() + timeout
        aligned = False
        while True:
            st = self.rx_status()
            if (
                st["status"]
                and st["aligned"]
                and not st["hi_ber"]
                and not st["local_fault"]
                and (st["block_lock_mask"] == 0xFFFFF)
            ):
                aligned = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_interval)

        if not aligned:
            # Leave TX disabled rather than transmitting onto a faulted/unaligned link
            self.write(self.CONF_TX_REG1, 0x0)
            return False

        # Switch TX from RFI to normal transmit and confirm peer clears remote fault
        self.write(self.CONF_TX_REG1, 0x1)
        while time.monotonic() < deadline:
            st = self.rx_status()
            if self._status_healthy(st):
                return True
            time.sleep(poll_interval)
        if self._status_healthy(self.rx_status()):
            return True
        # Second-stage failure (e.g. persistent remote fault): disable TX cleanly
        self.write(self.CONF_TX_REG1, 0x0)
        return False

    @staticmethod
    def _status_healthy(st: dict) -> bool:
        return (
            st["status"]
            and st["aligned"]
            and not st["hi_ber"]
            and not st["local_fault"]
            and not st["remote_fault"]
            and (st["block_lock_mask"] == 0xFFFFF)
        )

    def rx_status(self) -> dict:
        """Read live CMAC RX status (double-reads clear-on-read latched bits)."""
        self.read(self.STAT_RX_STATUS)
        v = self.read(self.STAT_RX_STATUS)
        self.read(self.STAT_RX_BLOCK_LOCK)
        bl = self.read(self.STAT_RX_BLOCK_LOCK) & 0xFFFFF
        return {
            "raw": v,
            "status": bool(v & 0x1),
            "aligned": bool(v & 0x2),
            "misaligned": bool(v & 0x4),
            "aligned_err": bool(v & 0x8),
            "hi_ber": bool(v & 0x10),
            "remote_fault": bool(v & 0x20),
            "local_fault": bool(v & 0x40),
            "block_lock_mask": bl,
        }

    @property
    def link_up(self) -> bool:
        return self._status_healthy(self.rx_status())

    def stats(self) -> dict:
        """Latch and read CMAC 48-bit TX/RX/RS-FEC hardware counters."""
        self.write(self.TICK_REG, 0x1)
        return {
            "tx_total_packets": self._read48(self.STAT_TX_TOTAL_PKTS_LO),
            "tx_good_packets": self._read48(self.STAT_TX_GOOD_PKTS_LO),
            "tx_good_bytes": self._read48(self.STAT_TX_GOOD_BYTES_LO),
            "rx_total_packets": self._read48(self.STAT_RX_TOTAL_PKTS_LO),
            "rx_good_packets": self._read48(self.STAT_RX_GOOD_PKTS_LO),
            "rx_good_bytes": self._read48(self.STAT_RX_GOOD_BYTES_LO),
            "rx_bad_fcs": self._read48(self.STAT_RX_BAD_FCS_LO),
            "rx_rsfec_corrected_cw": self._read48(self.STAT_RX_RSFEC_CORR_LO),
            "rx_rsfec_uncorrected_cw": self._read48(self.STAT_RX_RSFEC_UNCORR_LO),
        }


# ---------------------------------------------------------------------------
# eth_100g_udp.v driver
# ---------------------------------------------------------------------------

class Eth100GUDP(DefaultIP):
    """Driver for ``rtl/eth_100g_udp.v`` (UDP/IPv4/Eth TX, ARP/ICMP, patgen)."""

    bindto = ["xilinx.com:module_ref:eth_100g_udp:1.0"]

    REG_CTRL = 0x00
    REG_QSFP_CTRL = 0x04
    REG_LOCAL_MAC_LO = 0x08
    REG_LOCAL_MAC_HI = 0x0C
    REG_LOCAL_IP = 0x10
    REG_DST_MAC_LO = 0x14
    REG_DST_MAC_HI = 0x18
    REG_DST_IP = 0x1C
    REG_ARP_TGT_IP = 0x20
    REG_UDP_PORTS_01 = 0x24
    REG_UDP_PORTS_23 = 0x28
    REG_UDP_SRC_PORT = 0x2C
    REG_PATGEN_CFG = 0x30
    REG_PATGEN_LIMIT = 0x34
    REG_STATUS = 0x40
    REG_LEARNED_MAC_LO = 0x44
    REG_LEARNED_MAC_HI = 0x48
    REG_TX_UDP_PKTS = 0x50
    REG_TX_CTRL_PKTS = 0x54
    REG_RX_ARP_REQ = 0x58
    REG_RX_ARP_REP = 0x5C
    REG_RX_ICMP_REQ = 0x60
    REG_RX_ERR_DROP = 0x64
    REG_VERSION = 0x68

    def qsfp_enable(self, resetl: bool = True, lpmode: bool = False, modsell: bool = False) -> None:
        val = (1 if resetl else 0) | ((1 if lpmode else 0) << 1) | ((1 if modsell else 0) << 2)
        self.write(self.REG_QSFP_CTRL, val)

    def qsfp_status(self) -> dict:
        v = self.read(self.REG_QSFP_CTRL)
        return {
            "resetl": bool(v & 0x1),
            "lpmode": bool(v & 0x2),
            "modsell": bool(v & 0x4),
            "intl": bool(v & 0x100),
        }

    def wait_ready(self, timeout: float = 2.0, poll_interval: float = 0.01) -> bool:
        """Wait for both CMAC TX and RX user-clock resets to deassert."""
        deadline = time.monotonic() + timeout
        while True:
            st = self.status()
            if not st["tx_rst"] and not st["rx_rst"]:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_interval)

    def configure(
        self,
        local_ip: str | int,
        dst_ip: str | int,
        local_mac: str | int = "02:0a:47:45:4e:33",
        dst_mac: Optional[str | int] = None,
        ports: Sequence[int] = DEFAULT_PORTS,
        src_port: int = 50000,
        feedline_id: int = 0,
        arp_target_ip: Optional[str | int] = None,
        tx_en: bool = True,
        arp_en: bool = True,
        icmp_en: bool = True,
        auto_arp_mac: Optional[bool] = None,
        commit_timeout: float = 0.5,
    ) -> None:
        """Program IPv4/MAC/UDP settings and atomically commit to TX/RX domains.

        If ``dst_mac`` is explicitly supplied and ``auto_arp_mac`` is not
        specified, automatic ARP MAC override is disabled so the explicit MAC
        is always honored.
        """
        if len(ports) != 4:
            raise ValueError("ports must have 4 entries: (photon, roi_iq, postage, capture)")
        if auto_arp_mac is None:
            auto_arp_mac = dst_mac is None
        self._wait_cfg_idle(timeout=commit_timeout)
        lmac = mac_to_u48(local_mac)
        self.write(self.REG_LOCAL_MAC_LO, lmac & 0xFFFF_FFFF)
        self.write(self.REG_LOCAL_MAC_HI, (lmac >> 32) & 0xFFFF)
        self.write(self.REG_LOCAL_IP, ip_to_u32(local_ip))
        # When dst_mac is None, reset fallback DST MAC to broadcast (RTL default)
        # so a warm reconfigure cannot retain a previous destination's explicit unicast MAC (H15).
        dmac = mac_to_u48("ff:ff:ff:ff:ff:ff" if dst_mac is None else dst_mac)
        self.write(self.REG_DST_MAC_LO, dmac & 0xFFFF_FFFF)
        self.write(self.REG_DST_MAC_HI, (dmac >> 32) & 0xFFFF)
        self.write(self.REG_DST_IP, ip_to_u32(dst_ip))
        self.write(self.REG_ARP_TGT_IP, 0 if arp_target_ip is None else ip_to_u32(arp_target_ip))
        self.write(self.REG_UDP_PORTS_01, (ports[0] & 0xFFFF) | ((ports[1] & 0xFFFF) << 16))
        self.write(self.REG_UDP_PORTS_23, (ports[2] & 0xFFFF) | ((ports[3] & 0xFFFF) << 16))
        self.write(self.REG_UDP_SRC_PORT, (src_port & 0xFFFF) | ((feedline_id & 0xFF) << 16))

        ctrl = (
            (1 if tx_en else 0)
            | ((1 if arp_en else 0) << 1)
            | ((1 if icmp_en else 0) << 2)
            | ((1 if auto_arp_mac else 0) << 3)
            | (1 << 8)  # cfg_commit W1P
        )
        self.write(self.REG_CTRL, ctrl)
        self._wait_cfg_idle(timeout=commit_timeout)

    def _wait_cfg_idle(self, timeout: float = 0.5) -> None:
        deadline = time.monotonic() + timeout
        while self.status()["cfg_busy"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("eth_100g_udp cfg_commit did not complete (check tx_rst/rx_rst)")
            time.sleep(0.001)

    def set_tx_enable(self, tx_en: bool, commit_timeout: float = 0.5) -> None:
        """Toggle UDP TX enable cleanly with cfg_commit synchronization."""
        self._wait_cfg_idle(timeout=commit_timeout)
        cur = self.read(self.REG_CTRL) & 0x1E
        self.write(self.REG_CTRL, cur | (1 if tx_en else 0) | (1 << 8))
        self._wait_cfg_idle(timeout=commit_timeout)

    def _ctrl_pulse(self, bit: int) -> None:
        cur = self.read(self.REG_CTRL) & 0x1F
        self.write(self.REG_CTRL, cur | (1 << bit))

    def send_arp_request(self) -> None:
        self._ctrl_pulse(9)

    def send_garp(self) -> None:
        self._ctrl_pulse(10)

    def clear_stats(self) -> None:
        self._ctrl_pulse(11)

    def resolve_arp(self, timeout: float = 2.0, retries: int = 3) -> Optional[str]:
        """Transmit ARP requests until a fresh ARP reply arrives and return the learned MAC."""
        per_try = timeout / max(retries, 1)
        prev_rep = self.read(self.REG_RX_ARP_REP)
        for _ in range(retries):
            self.send_arp_request()
            deadline = time.monotonic() + per_try
            while time.monotonic() < deadline:
                cur_rep = self.read(self.REG_RX_ARP_REP)
                st = self.status()
                if st["arp_learned"] and (cur_rep != prev_rep):
                    return st["learned_mac"]
                time.sleep(0.02)
        return None

    def start_patgen(
        self,
        payload_beats: int = 128,
        gap_cycles: int = 0,
        limit: int = 0,
        commit_timeout: float = 0.5,
    ) -> None:
        """Start built-in line-rate UDP pattern generator (stream_type=0xFF on dport3)."""
        if not (1 <= int(payload_beats) <= 128):
            raise ValueError(f"payload_beats must be in [1, 128] (64..8192 B), got {payload_beats}")
        if not (0 <= int(gap_cycles) <= 0xFFFF):
            raise ValueError(f"gap_cycles must be in [0, 65535], got {gap_cycles}")
        if not (0 <= int(limit) <= 0xFFFF_FFFF):
            raise ValueError(f"limit must be in [0, 2^32-1], got {limit}")
        self._wait_cfg_idle(timeout=commit_timeout)
        self.write(self.REG_PATGEN_CFG, (int(payload_beats) & 0xFFFF) | ((int(gap_cycles) & 0xFFFF) << 16))
        self.write(self.REG_PATGEN_LIMIT, int(limit) & 0xFFFF_FFFF)
        cur = self.read(self.REG_CTRL) & 0x0F
        self.write(self.REG_CTRL, cur | (1 << 0) | (1 << 4) | (1 << 8))
        self._wait_cfg_idle(timeout=commit_timeout)

    def stop_patgen(self, commit_timeout: float = 0.5) -> None:
        self._wait_cfg_idle(timeout=commit_timeout)
        cur = self.read(self.REG_CTRL) & 0x0F
        self.write(self.REG_CTRL, cur | (1 << 8))
        self._wait_cfg_idle(timeout=commit_timeout)

    def status(self) -> dict:
        v = self.read(self.REG_STATUS)
        lo = self.read(self.REG_LEARNED_MAC_LO) & 0xFFFF_FFFF
        hi = self.read(self.REG_LEARNED_MAC_HI) & 0xFFFF
        return {
            "tx_rst": bool(v & 0x1),
            "rx_rst": bool(v & 0x2),
            "arp_learned": bool(v & 0x4),
            "patgen_busy": bool(v & 0x8),
            "cfg_busy": bool(v & 0x10),
            "learned_mac": u48_to_mac(lo | (hi << 32)),
            "version": self.read(self.REG_VERSION),
        }

    def stats(self) -> dict:
        return {
            "tx_udp_pkts": self.read(self.REG_TX_UDP_PKTS),
            "tx_ctrl_pkts": self.read(self.REG_TX_CTRL_PKTS),
            "rx_arp_req": self.read(self.REG_RX_ARP_REQ),
            "rx_arp_rep": self.read(self.REG_RX_ARP_REP),
            "rx_icmp_req": self.read(self.REG_RX_ICMP_REQ),
            "rx_err_drop": self.read(self.REG_RX_ERR_DROP),
        }


# ---------------------------------------------------------------------------
# iq_roi_select.v driver (16-pixel arbitrary-bin full-rate IQ streamer)
# ---------------------------------------------------------------------------

def _read64_atomic(ip, lo_addr: int, hi_addr: int) -> int:
    """Rollover-safe 64-bit read from two independent live 32-bit CSRs."""
    for _ in range(4):
        hi1 = ip.read(hi_addr) & 0xFFFF_FFFF
        lo = ip.read(lo_addr) & 0xFFFF_FFFF
        hi2 = ip.read(hi_addr) & 0xFFFF_FFFF
        if hi1 == hi2:
            return lo | (hi1 << 32)
    return (ip.read(lo_addr) & 0xFFFF_FFFF) | ((ip.read(hi_addr) & 0xFFFF_FFFF) << 32)


class IQROISelect(DefaultIP):
    """Driver for ``rtl/iq_roi_select.v`` (16 arbitrary pixels @ 1 or 2 MSPS)."""

    bindto = ["xilinx.com:module_ref:iq_roi_select:1.0"]

    REG_CTRL = 0x00
    REG_STATUS = 0x04
    REG_PKT_COUNT = 0x08
    REG_DROP_CNT = 0x0C
    REG_SEQ_LO = 0x10
    REG_SEQ_HI = 0x14
    REG_SLOT_BASE = 0x40

    def configure(
        self,
        bins: Iterable[int],
        tap: str = "loiq",
        frames_per_pkt: int = 128,
        feedline_id: int = 0,
        enable: bool = True,
        quiesce_timeout: float = 0.5,
    ) -> list[int]:
        """Select up to 16 arbitrary resonator bins (0..2047) for full-rate IQ
        streaming without disturbing triggered photon readout.

        ``tap`` selects ``'loiq'`` (1 MSPS post-lowpass, 64 MB/s) or
        ``'ddciq'`` (2 MSPS pre-lowpass, 128 MB/s). Waits for any in-flight
        packet to finish (``STATUS.active == 0``) before modifying slots so a
        packet header and its frames never disagree.
        """
        bin_list = [int(b) for b in bins]
        if len(bin_list) > 16:
            raise ValueError(f"At most 16 ROI pixels supported (got {len(bin_list)})")
        for b in bin_list:
            if not (0 <= b <= 2047):
                raise ValueError(f"Resonator bin out of range [0, 2047]: {b}")
        if tap not in ("loiq", "ddciq"):
            raise ValueError(f"tap must be 'loiq' or 'ddciq', got {tap!r}")
        if not (1 <= frames_per_pkt <= 128):
            raise ValueError(f"frames_per_pkt must be in [1, 128], got {frames_per_pkt}")

        # Disable and wait for active packet to drain before touching slots or tap_sel
        self.disable()
        deadline = time.monotonic() + quiesce_timeout
        while self.status()["active"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("iq_roi_select remained active after disable()")
            time.sleep(0.0005)
        for slot in range(16):
            if slot < len(bin_list):
                self.write(self.REG_SLOT_BASE + 4 * slot, 0x8000 | bin_list[slot])
            else:
                self.write(self.REG_SLOT_BASE + 4 * slot, 0x0000)

        tap_bit = 1 if tap == "ddciq" else 0
        ctrl = (
            (1 if enable else 0)
            | (tap_bit << 1)
            | ((feedline_id & 0xFF) << 8)
            | ((frames_per_pkt & 0xFF) << 16)
        )
        self.write(self.REG_CTRL, ctrl)
        return bin_list

    def enable(self) -> None:
        v = self.read(self.REG_CTRL)
        self.write(self.REG_CTRL, v | 0x1)

    def disable(self) -> None:
        v = self.read(self.REG_CTRL)
        self.write(self.REG_CTRL, v & ~0x1)

    def clear_stats(self) -> None:
        v = self.read(self.REG_CTRL)
        self.write(self.REG_CTRL, v | 0x4)

    @property
    def slots(self) -> list[tuple[bool, int]]:
        out = []
        for s in range(16):
            w = self.read(self.REG_SLOT_BASE + 4 * s)
            out.append((bool(w & 0x8000), w & 0x7FF))
        return out

    def status(self) -> dict:
        v = self.read(self.REG_STATUS)
        return {
            "active": bool(v & 0x1),
            "tap": "ddciq" if (v & 0x2) else "loiq",
            "n_enabled_slots": (v >> 8) & 0xFF,
        }

    def stats(self) -> dict:
        return {
            "pkt_count": self.read(self.REG_PKT_COUNT),
            "drop_count": self.read(self.REG_DROP_CNT),
            "seq_num": _read64_atomic(self, self.REG_SEQ_LO, self.REG_SEQ_HI),
        }


# ---------------------------------------------------------------------------
# Photon / Postage / Capture 100GbE packetizer drivers
# ---------------------------------------------------------------------------

class EthPhotonPkt(DefaultIP):
    """Driver for ``rtl/eth_photon_pkt.v``."""

    bindto = ["xilinx.com:module_ref:eth_photon_pkt:1.0"]

    REG_CTRL = 0x00
    REG_FLUSH_CYCLES = 0x04
    REG_STATUS = 0x08
    REG_PKT_COUNT = 0x0C
    REG_REC_COUNT = 0x10
    REG_SEQ_LO = 0x14
    REG_SEQ_HI = 0x18

    def configure(
        self,
        enable: bool = True,
        feedline_id: int = 0,
        max_beats: int = 128,
        flush_us: float = 1000.0,
    ) -> None:
        if not (1 <= int(max_beats) <= 128):
            raise ValueError(f"max_beats must be in [1, 128], got {max_beats}")
        cycles = max(0, int(round(flush_us * 322.265625)))
        self.write(self.REG_FLUSH_CYCLES, cycles & 0xFFFF_FFFF)
        ctrl = (
            (1 if enable else 0)
            | ((feedline_id & 0xFF) << 8)
            | ((int(max_beats) & 0xFF) << 16)
        )
        self.write(self.REG_CTRL, ctrl)

    def force_flush(self) -> None:
        v = self.read(self.REG_CTRL) & 0x00FF_FF01
        self.write(self.REG_CTRL, v | 0x2)

    def stats(self) -> dict:
        st = self.read(self.REG_STATUS)
        return {
            "busy": bool(st & 0x1),
            "staged_recs": (st >> 1) & 0x3FF,
            "pkt_count": self.read(self.REG_PKT_COUNT),
            "rec_count": self.read(self.REG_REC_COUNT),
            "seq_num": _read64_atomic(self, self.REG_SEQ_LO, self.REG_SEQ_HI),
        }


class EthPostagePkt(DefaultIP):
    """Driver for ``rtl/eth_postage_pkt.v``."""

    bindto = ["xilinx.com:module_ref:eth_postage_pkt:1.0"]

    REG_CTRL = 0x00
    REG_PKT_COUNT = 0x04
    REG_SEQ_LO = 0x08
    REG_SEQ_HI = 0x0C

    def configure(self, enable: bool = True, feedline_id: int = 0) -> None:
        self.write(self.REG_CTRL, (1 if enable else 0) | ((feedline_id & 0xFF) << 8))

    def stats(self) -> dict:
        return {
            "pkt_count": self.read(self.REG_PKT_COUNT),
            "seq_num": _read64_atomic(self, self.REG_SEQ_LO, self.REG_SEQ_HI),
        }


class EthCapturePkt(DefaultIP):
    """Driver for ``rtl/eth_capture_pkt.v`` (256 KiB BRAM ring + 100GbE stream)."""

    bindto = ["xilinx.com:module_ref:eth_capture_pkt:1.0"]

    REG_CTRL = 0x00
    REG_TARGET_BEATS = 0x04
    REG_CAPTURE_ID = 0x08
    REG_STATUS = 0x0C
    REG_WR_BEATS = 0x10
    REG_DROP_BEATS = 0x14
    REG_TX_PKTS = 0x18
    REG_START_SECS = 0x1C
    REG_START_NS = 0x20
    REG_START_CYC_LO = 0x24
    REG_START_CYC_HI = 0x28

    def __init__(self, description):
        super().__init__(description)
        self.default_feedline_id: int = 0
        self._expected_gen: Optional[int] = None
        _BOUND_ETH_CAPTURE[id(getattr(self, "device", None))] = weakref.ref(self)

    def is_busy(self) -> bool:
        st = self.status()
        return st["armed"] or not st["wr_done"] or not st["tx_done"] or st["dp_in_reset"]

    def _ensure_idle(self) -> dict:
        st = self.status()
        if st["dp_in_reset"]:
            raise RuntimeError(
                f"eth_capture_pkt datapath is in reset ({st}); release RF/CMAC reset before arming"
            )
        if st["armed"] or not st["wr_done"] or not st["tx_done"]:
            raise RuntimeError(
                f"eth_capture_pkt is busy ({st}); wait_done() or stop(wait=True) first"
            )
        return st

    def _verify_armed(self, expected_gen: int) -> None:
        st = self.status()
        if st["arm_rejected"] or st["aborted"] or st["dp_in_reset"]:
            raise RuntimeError(f"100GbE capture ARM rejected or aborted: {st}")
        if st["accept_gen"] != expected_gen:
            raise RuntimeError(
                f"100GbE capture ARM did not advance accept_gen (expected {expected_gen}, got {st})"
            )

    def arm_finite(
        self,
        target_beats: int,
        capture_id: int = 0,
        tap_id: int = 0,
        beats_per_pkt: int = 128,
        feedline_id: Optional[int] = None,
        align_tlast: bool = True,
    ) -> None:
        if not (1 <= int(target_beats) <= 0xFFFF_FFFF):
            raise ValueError(f"target_beats must be in [1, 2^32-1], got {target_beats}")
        if not (1 <= int(beats_per_pkt) <= 128):
            raise ValueError(f"beats_per_pkt must be in [1, 128], got {beats_per_pkt}")
        prev_st = self._ensure_idle()
        expected_gen = (prev_st["accept_gen"] + 1) & 0xF
        fl = getattr(self, "default_feedline_id", 0) if feedline_id is None else int(feedline_id)
        self.write(self.REG_TARGET_BEATS, int(target_beats) & 0xFFFF_FFFF)
        self.write(self.REG_CAPTURE_ID, int(capture_id) & 0xFFFF_FFFF)
        ctrl = (
            1
            | (0 << 1)
            | ((1 if align_tlast else 0) << 2)
            | ((tap_id & 0xF) << 4)
            | ((fl & 0xFF) << 8)
            | ((int(beats_per_pkt) & 0xFF) << 16)
        )
        self.write(self.REG_CTRL, ctrl)
        self._verify_armed(expected_gen)
        self._expected_gen = expected_gen

    def start_continuous(
        self,
        capture_id: int = 0,
        tap_id: int = 0,
        beats_per_pkt: int = 128,
        feedline_id: Optional[int] = None,
        align_tlast: bool = True,
    ) -> None:
        if not (1 <= int(beats_per_pkt) <= 128):
            raise ValueError(f"beats_per_pkt must be in [1, 128], got {beats_per_pkt}")
        prev_st = self._ensure_idle()
        expected_gen = (prev_st["accept_gen"] + 1) & 0xF
        fl = getattr(self, "default_feedline_id", 0) if feedline_id is None else int(feedline_id)
        self.write(self.REG_CAPTURE_ID, int(capture_id) & 0xFFFF_FFFF)
        ctrl = (
            1
            | (1 << 1)
            | ((1 if align_tlast else 0) << 2)
            | ((tap_id & 0xF) << 4)
            | ((fl & 0xFF) << 8)
            | ((int(beats_per_pkt) & 0xFF) << 16)
        )
        self.write(self.REG_CTRL, ctrl)
        self._verify_armed(expected_gen)
        self._expected_gen = expected_gen

    def stop(self, wait: bool = True, timeout: float = 2.0, poll_interval: float = 0.005) -> dict:
        """Stop an active capture; by default waits for write and TX drain to complete."""
        v = self.read(self.REG_CTRL) & ~0x1
        self.write(self.REG_CTRL, v)
        if wait:
            return self.wait_done(timeout=timeout, poll_interval=poll_interval)
        return self.status()

    def status(self) -> dict:
        v = self.read(self.REG_STATUS)
        return {
            "armed": bool(v & 0x1),
            "wr_done": bool(v & 0x2),
            "tx_done": bool(v & 0x4),
            "dropped": bool(v & 0x8),
            "dp_in_reset": bool(v & 0x10),
            "arm_rejected": bool(v & 0x20),
            "aborted": bool(v & 0x40),
            "accept_gen": (v >> 8) & 0xF,
            "done_gen": (v >> 12) & 0xF,
            "fifo_level": (v >> 16) & 0xFFFF,
        }

    def wait_done(self, timeout: float = 5.0, poll_interval: float = 0.005) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            st = self.status()
            if st["arm_rejected"]:
                raise RuntimeError(f"100GbE capture ARM was rejected: {st}")
            if st["aborted"]:
                raise RuntimeError(f"100GbE capture aborted by datapath reset: {st}")
            if st["dp_in_reset"]:
                raise RuntimeError(f"100GbE capture datapath entered reset while waiting: {st}")
            if st["wr_done"] and st["tx_done"] and not st["armed"]:
                if st["done_gen"] != st["accept_gen"]:
                    raise RuntimeError(
                        f"100GbE capture did not complete cleanly (done_gen != accept_gen): {st}"
                    )
                exp = getattr(self, "_expected_gen", None)
                if exp is not None and st["done_gen"] != exp:
                    raise RuntimeError(
                        f"100GbE capture completed with unexpected generation (expected {exp}): {st}"
                    )
                return st
            if time.monotonic() >= deadline:
                raise TimeoutError(f"100GbE capture timed out: {st}")
            time.sleep(poll_interval)

    def stats(self) -> dict:
        lo = self.read(self.REG_START_CYC_LO) & 0xFFFF_FFFF
        hi = self.read(self.REG_START_CYC_HI)
        return {
            "wr_beats": self.read(self.REG_WR_BEATS),
            "drop_beats": self.read(self.REG_DROP_BEATS),
            "tx_pkts": self.read(self.REG_TX_PKTS),
            "start_secs": self.read(self.REG_START_SECS),
            "start_ns": self.read(self.REG_START_NS),
            "start_subns": (hi >> 16) & 0xFF,
            "start_cycle": lo | ((hi & 0xFFF) << 32),
        }


# ---------------------------------------------------------------------------
# eth_100g BD Hierarchy wrapper (works on both qsfp_100g_test and gen3_top)
# ---------------------------------------------------------------------------

class Eth100GHierarchy(DefaultHierarchy):
    """High-level controller for the ``eth_100g`` block-design hierarchy."""

    @staticmethod
    def checkhierarchy(description: dict) -> bool:
        ips = description.get("ip", {})
        return "cmac_usplus_0" in ips and "eth_100g_udp_0" in ips

    def bring_up(
        self,
        local_ip: str,
        dst_ip: str,
        local_mac: str = "02:0a:47:45:4e:33",
        dst_mac: Optional[str] = None,
        ports: Sequence[int] = DEFAULT_PORTS,
        feedline_id: int = 0,
        rs_fec: bool = True,
        loopback: bool = False,
        resolve_arp: bool = True,
        link_timeout: float = 5.0,
    ) -> dict:
        """Bring up QSFP28 module, CMAC (with RS-FEC), UDP stack, and ARP.

        Sequence prevents science packets from leaking before reset release,
        feedline ID propagation, and ARP destination resolution:
          1. Release QSFP reset and bring up CMAC + RS-FEC.
          2. Wait for TX/RX reset deassertion on ``eth_100g_udp``.
          3. Configure network/ports with ``tx_en=False`` and propagate
             ``feedline_id`` to photon/postage/capture packetizers while disabled.
          4. Send GARP and (when requested) resolve destination MAC via ARP.
          5. Enable UDP TX and packetizers only once link and destination MAC
             are valid.
        """
        udp: Eth100GUDP = self.eth_100g_udp_0
        cmac: CMAC100G = self.cmac_usplus_0
        ph_pkt = getattr(self, "eth_photon_pkt_0", None)
        ps_pkt = getattr(self, "eth_postage_pkt_0", None)
        cp_pkt = getattr(self, "eth_capture_pkt_0", None)

        # Disable UDP TX and packetizers BEFORE CMAC bring-up so a warm re-bring_up
        # with a changed destination never leaks old-destination traffic when CMAC
        # releases TX reset (H15).
        udp.set_tx_enable(False)
        if ph_pkt is not None:
            ph_pkt.configure(enable=False, feedline_id=feedline_id)
        if ps_pkt is not None:
            ps_pkt.configure(enable=False, feedline_id=feedline_id)

        udp.qsfp_enable(resetl=True, lpmode=False, modsell=False)
        time.sleep(0.05)
        aligned = cmac.bring_up(rs_fec=rs_fec, loopback=loopback, timeout=link_timeout)
        resets_released = udp.wait_ready(timeout=2.0)
        link_ok = aligned and resets_released

        learned_mac = None
        tx_enabled = False
        if resets_released:
            # Configure network with science TX disabled until packetizers & ARP are ready
            udp.configure(
                local_ip=local_ip,
                dst_ip=dst_ip,
                local_mac=local_mac,
                dst_mac=dst_mac,
                ports=ports,
                feedline_id=feedline_id,
                tx_en=False,
                auto_arp_mac=(dst_mac is None),
            )
            if ph_pkt is not None:
                ph_pkt.configure(enable=False, feedline_id=feedline_id)
            if ps_pkt is not None:
                ps_pkt.configure(enable=False, feedline_id=feedline_id)
            if cp_pkt is not None:
                cp_pkt.default_feedline_id = int(feedline_id) & 0xFF

            if link_ok:
                udp.send_garp()
                need_arp = resolve_arp and dst_mac is None and not loopback
                if need_arp:
                    learned_mac = udp.resolve_arp()
                # Do not enable science TX when dst_mac=None and no destination MAC
                # has been learned via ARP (unless loopback mode is requested -> H15).
                have_dst_mac = (
                    dst_mac is not None
                    or loopback
                    or learned_mac is not None
                    or udp.status()["arp_learned"]
                )
                if have_dst_mac:
                    if ph_pkt is not None:
                        ph_pkt.configure(enable=True, feedline_id=feedline_id)
                    if ps_pkt is not None:
                        ps_pkt.configure(enable=True, feedline_id=feedline_id)
                    udp.set_tx_enable(True)
                    tx_enabled = True
        return {
            "link_up": link_ok,
            "tx_enabled": tx_enabled,
            "learned_mac": learned_mac,
            "cmac_rx": cmac.rx_status(),
            "udp_status": udp.status(),
        }
