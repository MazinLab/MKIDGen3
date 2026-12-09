"""Record constants and filter geometry (numpy only, no pynq).

One live geometry: record v3, two lanes, 1024 sets, TH2 30 taps and D2 15.
What is still version keyed is decoding, so v2 data on disk stays readable.
"""
from types import SimpleNamespace

import pytest

from mkidgen3.recordfmt import (RECORD_VERSION_OFFSET, DEFAULT_RECORD_VERSION,
                                SUPPORTED_RECORD_VERSIONS,
                                DECODABLE_RECORD_VERSIONS, LIVE_RECORD_VERSION,
                                STAGE2_RECORD_VERSION, decode_postage_geometry,
                                decode_record_version,
                                check_version, check_live_version,
                                cycle_ns, holdoff_cycle_us,
                                trigger_lane, record_info,
                                CYCLE_NS_BY_VERSION, HOLDOFF_CYCLE_US,
                                TRIGGER_LANES, FRAME_BEATS)


def test_offset_and_default():
    assert RECORD_VERSION_OFFSET == 0x40
    assert LIVE_RECORD_VERSION == 3
    assert DEFAULT_RECORD_VERSION == 3
    assert SUPPORTED_RECORD_VERSIONS == (3,)
    # v2 records on disk must stay readable
    assert DECODABLE_RECORD_VERSIONS == (2, 3)


def test_decode_record_version_stage2_word():
    # version=3, lanes=2, beat_bits=10, packed LSB-first
    assert decode_record_version(0x0000A203) == STAGE2_RECORD_VERSION
    assert STAGE2_RECORD_VERSION == dict(version=3, lanes=2, beat_bits=10)
    assert decode_record_version(0x0000_9402) == dict(version=2, lanes=4,
                                                      beat_bits=9)


def test_check_version_is_the_decoder_check():
    assert check_version(3) == 3
    assert check_version(2) == 2
    with pytest.raises(ValueError, match='record version'):
        check_version(1)
    with pytest.raises(ValueError, match='record version'):
        check_version(4)


def test_check_live_version_accepts_only_v3():
    assert check_live_version(3) == 3
    for other in (1, 2, 4):
        with pytest.raises(ValueError, match='record version'):
            check_live_version(other)


def test_decoding_time_base_is_version_keyed():
    # v2 records count 1 us visits, v3 records 2 us visits. Stored v2 data
    # must keep decoding with its own time base.
    assert CYCLE_NS_BY_VERSION == {2: 1000, 3: 2000}
    assert cycle_ns(2) == 1000 and cycle_ns(3) == 2000


def test_live_holdoff_is_in_2us_visits():
    assert HOLDOFF_CYCLE_US == 2
    assert holdoff_cycle_us() == 2 and holdoff_cycle_us(3) == 2
    with pytest.raises(ValueError, match='record version'):
        holdoff_cycle_us(2)


def test_lane_and_frame_geometry():
    assert TRIGGER_LANES == 2 and FRAME_BEATS == 1024
    assert [trigger_lane(b, 3) for b in range(6)] == [0, 1, 0, 1, 0, 1]
    assert [trigger_lane(b) for b in range(6)] == [0, 1, 0, 1, 0, 1]
    assert trigger_lane(2047) == 1
    with pytest.raises(ValueError, match='record version'):
        trigger_lane(5, 2)                   # the four-lane rule is gone


def test_record_info_is_derived_from_the_canonical_constants():
    # The whole point: nobody restates {lanes, beat_bits}, so a declared
    # version can never disagree with trigger_lane() or the frame geometry.
    assert record_info(3) == dict(version=3, lanes=2, beat_bits=10)
    assert record_info() == record_info(3)
    assert record_info(3) == STAGE2_RECORD_VERSION  # matches the CSR word
    with pytest.raises(ValueError, match='record version'):
        record_info(2)                       # decodable, not drivable
    for v in SUPPORTED_RECORD_VERSIONS:
        info = record_info(v)
        assert info['version'] == v
        assert info['lanes'] == TRIGGER_LANES
        assert info['lanes'] == trigger_lane(TRIGGER_LANES - 1, v) + 1
        assert 1 << info['beat_bits'] == FRAME_BEATS
    with pytest.raises(ValueError, match='record version'):
        record_info(1)


import numpy as np

from mkidgen3.recordfmt import (FIR_TAPS, N_RES, FIR_LANES,
                                FIR_SETS, FIR_CONFIG_TDEST,
                                FIR_QUADRATURES,
                                UNITY_TAP, fir_lane, fir_set,
                                fir_tdest, pack16_to_32, fir_config_packet,
                                fir_reload_last_bytes, fir_reload_packet,
                                fir_taps_by_quadrature,
                                fir_taps_from_description,
                                unity_coefficient_sets)


def fir_description(*tap_counts):
    return {
        'ip': {
            f'matched_filter_512x{tdest}': {
                'parameters': {'C_NUM_TAPS': str(taps)}
            }
            for tdest, taps in enumerate(tap_counts)
        }
    }


def hwh_description(tmp_path, *tap_counts):
    bitfile = tmp_path / 'mixed.bit'
    bitfile.write_bytes(b'not used by the metadata resolver')
    modules = ''.join(
        '<MODULE FULLNAME="/photon_pipe/phasematch/'
        f'matched_filter_512x{tdest}">'
        '<PARAMETERS><PARAMETER NAME="C_NUM_TAPS" '
        f'VALUE="{taps}"/></PARAMETERS></MODULE>'
        for tdest, taps in enumerate(tap_counts)
    )
    # Same leaf name under another hierarchy must not satisfy this bank.
    modules += (
        '<MODULE FULLNAME="/other/phasematch/matched_filter_512x3">'
        '<PARAMETERS><PARAMETER NAME="C_NUM_TAPS" VALUE="99"/>'
        '</PARAMETERS></MODULE>'
    )
    bitfile.with_suffix('.hwh').write_text(
        '<SYSTEM><MODULES>' + modules + '</MODULES></SYSTEM>'
    )
    return {
        'ip': {},
        'fullpath': 'photon_pipe/phasematch',
        'overlay': SimpleNamespace(bitfile_name=str(bitfile)),
    }


def test_pack16_to_32_keeps_the_high_half():
    # numpy >= 2 weak promotion turns uint16 << 16 into 0; the packer must
    # widen first or every word loses its high half off-board.
    out = pack16_to_32(np.array([1, 2, 3, 4], dtype=np.uint16))
    assert out.dtype == np.uint32
    np.testing.assert_array_equal(out, [1 | (2 << 16), 3 | (4 << 16)])
    # odd length: the last value rides alone in the low half
    out = pack16_to_32(np.array([1, 2, 3], dtype=np.uint16))
    np.testing.assert_array_equal(out, [1 | (2 << 16), 3])
    assert pack16_to_32(np.zeros(0, dtype=np.uint16)).size == 0


def test_fir_geometry():
    assert FIR_LANES == 2 and FIR_SETS == 1024
    assert FIR_QUADRATURES == ('th2', 'd2')
    assert [fir_lane(r, 3) for r in range(5)] == [0, 1, 0, 1, 0]
    assert [fir_set(r, 3) for r in range(5)] == [0, 0, 1, 1, 2]
    assert fir_lane(2047) == 1 and fir_set(2047) == 1023
    assert fir_tdest(0, 3, 'th2') == 0 and fir_tdest(1, 3, 'th2') == 1
    assert fir_tdest(0, 3, 'd2') == 2 and fir_tdest(1, 3, 'd2') == 3
    assert fir_tdest(2046, 3, 'd2') == 2 and fir_tdest(2047, 3, 'd2') == 3
    assert fir_tdest(7, quadrature='d2') == 3
    assert FIR_CONFIG_TDEST == 4
    with pytest.raises(ValueError, match='quadrature'):
        fir_tdest(0, 3, 'd3')


def test_the_four_lane_geometry_is_refused_everywhere():
    for call in (lambda: fir_lane(5, 2), lambda: fir_set(5, 2),
                 lambda: fir_tdest(5, 2), lambda: fir_config_packet(2),
                 lambda: fir_reload_packet(5, np.zeros(30, np.int16), 2),
                 lambda: fir_taps_by_quadrature((30, 30, 30, 30), 2),
                 lambda: unity_coefficient_sets(4, 2)):
        with pytest.raises(ValueError, match='record version'):
            call()


def test_config_packet():
    packet = fir_config_packet(3)
    assert packet.dtype == np.uint32 and packet.size == 512
    np.testing.assert_array_equal(
        packet, pack16_to_32(np.arange(1024, dtype=np.uint16)))
    np.testing.assert_array_equal(fir_config_packet(), packet)


def test_reload_packet_is_the_set_number_then_reversed_taps():
    taps = np.arange(100, 100 + FIR_TAPS, dtype=np.int16)
    pkt = fir_reload_packet(5, taps, 3)
    assert pkt.dtype == np.uint32 and pkt.size == 16   # 31 uint16 words
    words = np.empty(32, dtype=np.uint16)
    words[:31] = np.frombuffer(pkt.tobytes(), dtype=np.uint16)[:31]
    assert words[0] == 2                     # set = 5 // 2
    np.testing.assert_array_equal(words[1:31], taps[::-1].astype(np.uint16))
    np.testing.assert_array_equal(fir_reload_packet(5, taps), pkt)


def test_reload_packet_words_are_twos_complement_in_16_bits():
    rng = np.random.default_rng(4)
    taps = rng.integers(-2048, 2048, FIR_TAPS).astype(np.int16)
    for res_id in (0, 1, 3, 511, 512, 2047):
        words = np.zeros(FIR_TAPS + 1, dtype=np.uint16)
        words[0] = res_id // 2
        words[1:] = taps[::-1]
        expect = np.array(
            [int(words[i]) | (int(words[i + 1]) << 16)
             for i in range(0, 30, 2)] + [int(words[30])], dtype=np.uint32)
        np.testing.assert_array_equal(
            fir_reload_packet(res_id, taps, 3), expect)


def test_reload_packet_rejects_the_wrong_tap_count():
    with pytest.raises(ValueError, match=r'expected 30 taps .* got 29 taps'):
        fir_reload_packet(0, np.zeros(29, dtype=np.int16), 3)


def test_mixed_width_reload_packet_ends_on_a_full_word():
    taps = np.arange(200, 215, dtype=np.int16)
    packet = fir_reload_packet(
        5, taps, 3, expected_taps=15, tdest=3
    )
    assert packet.dtype == np.uint32 and packet.size == 8
    words = np.frombuffer(packet.tobytes(), dtype=np.uint16)
    assert words[0] == 2
    np.testing.assert_array_equal(words[1:], taps[::-1].astype(np.uint16))
    assert fir_reload_last_bytes(30) == 2
    assert fir_reload_last_bytes(15) == 4


def test_fir_taps_resolve_per_destination_and_plane():
    mixed = fir_taps_from_description(fir_description(30, 30, 15, 15))
    assert mixed == (30, 30, 15, 15)
    assert fir_taps_by_quadrature(mixed, 3) == {'th2': 30, 'd2': 15}
    uniform = fir_taps_from_description(fir_description(30, 30, 30, 30))
    assert fir_taps_by_quadrature(uniform, 3) == {'th2': 30, 'd2': 30}
    assert fir_taps_by_quadrature(mixed) == {'th2': 30, 'd2': 15}


def test_fir_taps_resolve_from_real_pynq_hierarchy_shape(tmp_path):
    # Real PYNQ hierarchy_dict has an empty direct-IP map because FIR Compiler
    # has no addressable control interface.  The paired HWH is authoritative.
    description = hwh_description(tmp_path, 30, 30, 15, 15)
    mixed = fir_taps_from_description(description)
    assert mixed == (30, 30, 15, 15)
    assert fir_taps_by_quadrature(mixed, 3) == {'th2': 30, 'd2': 15}


def test_fir_tap_hwh_metadata_refuses_partial_or_malformed(tmp_path):
    partial = hwh_description(tmp_path, 30, 30, 15)
    with pytest.raises(ValueError, match='TDEST 3'):
        fir_taps_from_description(partial)

    malformed = hwh_description(tmp_path, 30, 30, 'x', 15)
    with pytest.raises(ValueError, match=r'TDEST 2.*C_NUM_TAPS'):
        fir_taps_from_description(malformed)


def test_fir_tap_metadata_refuses_partial_or_nonrectangular_planes():
    partial = fir_description(30, 30, 15)
    with pytest.raises(ValueError, match='TDEST 3'):
        fir_taps_from_description(partial)
    with pytest.raises(ValueError, match=r'D2.*TDEST 2=15, TDEST 3=14'):
        fir_taps_by_quadrature((30, 30, 15, 14), 3)
    malformed = fir_description(30, 30, 15, 15)
    malformed['ip']['matched_filter_512x2']['parameters']['C_NUM_TAPS'] = 'x'
    with pytest.raises(ValueError, match=r'TDEST 2.*C_NUM_TAPS'):
        fir_taps_from_description(malformed)


def test_unity_coefficient_sets():
    # +2047: the largest signed 12-bit Q11 word, the same unity the control
    # application's own bank quantizes to.
    assert UNITY_TAP == 2047
    c3 = unity_coefficient_sets(7, 3)
    assert c3.shape == (N_RES, FIR_TAPS) and c3.dtype == np.int16
    assert (c3[:7, 0] == 2047).all() and (c3[7:, 0] == 0).all()
    assert (c3[:, 1:] == 0).all()
    d2 = unity_coefficient_sets(7, 3, n_taps=15)
    assert d2.shape == (N_RES, 15)
    assert (d2[:7, 0] == 2047).all() and (d2[:, 1:] == 0).all()


def test_postage_geometry_from_the_record_version_word():
    # builds before the fields existed read 0 there, and had 8 and 128
    assert decode_postage_geometry(0x0000A203) == dict(leadin=8, length=128)
    # rev1209 and later: leadin [23:16], length [31:24]
    assert decode_postage_geometry(0x8040A203) == dict(leadin=64, length=128)
    # the version fields are untouched by the new bits
    assert decode_record_version(0x8040A203) == STAGE2_RECORD_VERSION
