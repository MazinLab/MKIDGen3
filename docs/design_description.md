# MKIDGEN3 Software Design Description

This document used to describe a planned client/server architecture: a
Feedline Readout Server (FRS) on each board accepting capture requests over
ZMQ, a Readout Director and GUI on the client, and Redis servers holding
calibration state. The FRS and its client were implemented in part under
`mkidgen3/server/` and have been retired on this branch together with that
description; the Director, GUI and Redis servers were never written.

What this package is now: the pynq drivers for the BxBChan stage-2 W12 D2-15
firmware (`mkidgen3/drivers/`), the record and capture formats
(`mkidgen3/recordfmt.py`), the IF board driver
(`mkidgen3/equipment_drivers/ifboard.py`) and DAC waveform generation
(`mkidgen3/server/waveform.py`). The board is controlled by the `gen3d`
daemon in MazinLab/Gen3Control, which imports these.

## Captures

The capture hierarchy can record at these points of the FPGA DSP pipeline,
one at a time (`mkidgen3/drivers/capture.py`):
1. ADC samples
2. IQ after bin selection, before the DDC (`rawiq`)
3. IQ after the DDC, before the lowpass (`ddciq`)
4. The paired TH2/D2 phase planes ahead of the matched filters (`filtphase`)
5. Per channel I/Q sums from the hardware sweep accumulator

Photon records and postage stamps (raw IQ snippets around a trigger) come
from the trigger subsystem through its own DMA engines
(`mkidgen3/drivers/triggerv2.py`).

## Array Setup Steps
1. Run sweeps (power and freq.) to find res and drive power
2. Process
3. Rerun 1&2 with fixed freq to finialize optimal drive power
4. Run IQ sweeps to find loop centers
5. Process
6. capture Optimal filter phase data
7. Process
8. capture phase data for thresholding
9. Process
10. ready to observe

## Definitions
- active feedlines: a feedline which is intended to be used for observing and has the requisite calibration/setup information
- observing: recording photon data on all active feedlines
