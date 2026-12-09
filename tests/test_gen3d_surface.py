"""The names and call shapes gen3d (MazinLab/Gen3Control) uses.

From "What the stripped gen3d still calls" in the driver survey of
2026-12-08. gen3d runs on a board and is not in this repository, so nothing
here can show that a call does the right thing there; this file only makes
sure that removing legacy code never removes or reshapes something the
daemon calls. Each entry binds the call the way gen3d writes it against the
real signature.
"""
import inspect

import pytest


def _accepts(function, *args, **kwargs):
    """True if function can be called this way (self is supplied here)."""
    parameters = list(inspect.signature(function).parameters)
    if parameters and parameters[0] == 'self':
        args = (None,) + args
    try:
        inspect.signature(function).bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def test_modules_and_functions(board):
    mkidpynq = board.module('mkidgen3.mkidpynq')
    assert callable(mkidpynq.release_stuck_buffers_after_reconfigure)
    assert _accepts(mkidpynq.release_stuck_buffers_after_reconfigure)

    quirks = board.module('mkidgen3.quirks')
    assert _accepts(quirks.Overlay, object())
    assert _accepts(quirks.Overlay.post_configure)

    rfdcclock = board.module('mkidgen3.drivers.rfdcclock')
    assert _accepts(rfdcclock.configure, programming_key='4.096GSPS_MTS',
                    clock_source='external')

    ppssync = board.module('mkidgen3.drivers.ppssync')
    assert ppssync.PPSMode['FORCE_START'] is ppssync.PPSMode.FORCE_START
    assert _accepts(ppssync.PPSSync.start_engine, ppssync.PPSMode.FORCE_START,
                    skew=0, clk_period_ns=1.953125)

    funcs = board.module('mkidgen3.funcs')
    util = board.module('mkidgen3.util')
    assert callable(funcs.uniform_freqs)
    assert callable(util.convert_freq_to_ddc_bins)
    assert util.pack16_to_32 is board.module('mkidgen3.recordfmt').pack16_to_32

    ifboard = board.module('mkidgen3.equipment_drivers.ifboard')
    for name in ('connected', 'power_on', 'power_off', 'set_lo', 'lo_freq',
                 'set_attens', 'attens', 'status'):
        assert hasattr(ifboard.IFBoard, name), name
    assert _accepts(ifboard.IFBoard.power_off, save_settings=False)
    assert callable(ifboard.TRF3765.get_certificate)    # trf_control's class


def test_waveform_factory_signature():
    pytest.importorskip('serial')
    pytest.importorskip('yaml')
    pytest.importorskip('matplotlib')
    from mkidgen3.server.waveform import WaveformFactory
    assert _accepts(WaveformFactory, n_uniform_tones=2048, compute=True)
    assert _accepts(WaveformFactory, frequencies=[1e6], amplitudes=[1.0],
                    phases=[0.0], iq_ratios=[1.0], compute=True)
    waveform = WaveformFactory(frequencies=[200e6, 400e6], amplitudes=[1, 1],
                               phases=[0, 1], iq_ratios=[1, 1], compute=True)
    assert waveform.quant_freqs.shape == (2,)


def test_capture_hierarchy(board):
    capture = board.module('mkidgen3.drivers.capture')
    hierarchy = capture.CaptureHierarchy
    assert _accepts(hierarchy.capture_adc, 4096, complex=False)
    assert _accepts(hierarchy.capture_adc, 4096, complex=False, wait=True)
    for tap in ('rawiq', 'ddciq'):
        assert tap in hierarchy.IQ_MAP
        assert _accepts(hierarchy.capture_iq, 1024, groups='all',
                        tap_location=tap)
    assert 'filtphase' in hierarchy.PHASE_MAP
    assert _accepts(hierarchy.capture_phase_pairs, 1024, groups=[0, 1],
                    tap_location='filtphase')
    assert _accepts(hierarchy.capture_sweep_sums, 4096, 1024)
    assert _accepts(hierarchy.capture_sweep_sums, 4096, 1024, 2.0)
    assert _accepts(hierarchy.capture_sweep_sums, 4096, 1024, 2.0, 2048)
    assert _accepts(hierarchy.capture_sweep_sums, 4096, 1024, 2.0, 2048, False)
    assert _accepts(hierarchy.capture_sweep_sums, 4096, 1024, rows=1920,
                    double_tap=True)
    for name in ('ready', 'cmd_ctrl_reg', 'addr', 'abort', 'clear_error'):
        assert hasattr(capture.AXIS2MMIP, name), name
    assert hasattr(capture, '_PLDDRPool')
    for name in ('_allocate', '_pl_window'):
        assert hasattr(hierarchy, name), name


def test_dac_table_bin_to_res_ddc_phasematch(board):
    dactable = board.module('mkidgen3.drivers.dactable').DACTableURAM
    assert _accepts(dactable.configure, waveform=object())
    assert _accepts(dactable.quiet) and _accepts(dactable.stop)

    bintores = board.module('mkidgen3.drivers.bintores').BinToResIP
    assert _accepts(bintores.configure, bins=[0] * 2048)
    assert bintores.bindto == ['xilinx.com:module_ref:bin2res:1.0',
                               'mazinlab:mkidgen3:bin_to_res:1.36']

    ddc = board.module('mkidgen3.drivers.ddc').ThreepartDDC
    assert _accepts(ddc.configure, tones=[1e6], phase_offset=[0.0],
                    loop_center=[0j], center_relative=False, quantize=True)

    phasematch = board.module('mkidgen3.drivers.phasematch').PhasematchDriver
    assert isinstance(phasematch.record_version, property)
    assert phasematch.record_version.fset is not None
    assert isinstance(phasematch.filter_taps, property)
    assert _accepts(phasematch.configure, coefficients='unity2048',
                    d2_coefficients='unity2048')


def test_trigger_subsystem(board):
    module = board.module('mkidgen3.drivers.triggerv2')
    trigger = module.TriggerSubsystemV2
    assert module._Reg is module.TriggerRegisters
    assert _accepts(trigger.__init__, {'phys_addr': 0})   # type(block)(description)
    assert _accepts(trigger.probe_record_version)
    assert _accepts(trigger.configure, [0] * 2048, [0] * 2048, enabled=True)
    assert _accepts(trigger.configure_baseline, enable=True, shift=10,
                    holdoff_us=0)
    assert _accepts(trigger.set_valves, trigger=0, cuber=2)
    assert _accepts(trigger.read_chunk_header)
    assert _accepts(trigger.capture_postage, [0], n_stamps=16)
    assert _accepts(trigger.baseline, 5)
    for name in ('input_gate', 'valve_status', 'interrupt_status',
                 'baseline_enabled', 'parked_chunks', 'has_drop_counters',
                 'drop_counters', 'queue_status', 'record_version'):
        assert isinstance(getattr(trigger, name), property), name
    assert trigger.input_gate.fset is not None

    # driver-side state gen3d reads and writes
    block = object.__new__(trigger)
    block._init_state()
    assert block._inflight == [] and block.parked_chunks == 0
    block._inflight = [(object(), 0)]
    assert block.parked_chunks == 1

    dma = module._HuskyDMA
    for name in ('fifo_depth', 'buffer_size', 'fifo_count', 'fault',
                 'burst_count', 'tx_threshold'):
        assert isinstance(getattr(dma, name), property), name
    assert dma.tx_threshold.fset is not None
    assert _accepts(dma.fifo_ready) and _accepts(dma.completed)
    assert _accepts(dma.push_buffer, object())
    assert _accepts(dma._rd_multi, module._Reg.DMA_DEBUG, 2)
    assert isinstance(block.trigger_dma, dma) and isinstance(block.postage_dma, dma)


def test_iq_transform_sweep_accumulator_fft_gain(board):
    transform = board.module('mkidgen3.drivers.iqtransform').IQTransform
    assert isinstance(transform.bypass, property) and transform.bypass.fset
    assert isinstance(transform.overflow, property)
    assert _accepts(transform.write_table, object())
    assert _accepts(transform.commit, 1.0)
    assert _accepts(transform.status)

    sweepacc = board.module('mkidgen3.drivers.sweepacc')
    assert callable(sweepacc.sums_to_mean_rms)
    assert hasattr(sweepacc.IQSweepAccumulator, 'start_point')
    assert sweepacc.IQSweepAccumulator.MAX_FRAMES == 2 ** 20
    assert sweepacc.IQSweepAccumulator.bindto == [
        'xilinx.com:module_ref:sweep_acc:1.0',
        'mazinlab:mkidgen3:iq_sweep_acc:0.2']

    gain = board.module('mkidgen3.drivers.fftgain').FFTGainControl
    assert _accepts(gain.present, object()) and _accepts(gain.from_overlay, object())
    for name in ('safe', 'set_shifts', 'measure', 'autoset'):
        assert callable(getattr(gain, name)), name
    assert _accepts(gain.autoset, target=1)
    for name in ('shifts', 'total_shift', 'gain'):
        assert isinstance(getattr(gain, name), property), name
