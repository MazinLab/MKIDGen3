"""A copy of the mkidgen3 package imported against a stand-in for pynq.

Most hardware-facing modules import pynq at module scope, and
``mkidgen3/__init__.py`` swallows ImportError, so on a development machine a
broken import inside the package is invisible: the package still imports, it
just has no drivers. On the board the same mistake leaves pynq with nothing
bound to the VLNVs and every capture fails far from the cause.

``load()`` imports a second, private copy of the package with a fake ``pynq``
in ``sys.modules`` and hands back the modules. Tests take every class they use
from that copy, build driver objects with scripted registers, and never touch
the copy the other tests imported. The fake records what the real pynq
metaclasses record (``bindto`` VLNVs and hierarchy drivers), so a test can ask
what would be registered on the board.

Only pynq is always faked. ``serial``, ``zmq``, ``yaml`` and ``fpbinary`` are
used when installed and replaced by empty stand-ins when not, which is enough
for import; code that really calls into them must skip without the real one.
"""
import importlib
import sys
import types

import numpy as np

_OPTIONAL = ('serial', 'zmq', 'yaml', 'fpbinary')


class FakeBuffer(np.ndarray):
    """ndarray with the PynqBuffer surface the capture code uses."""

    def __array_finalize__(self, obj):
        self.device_address = getattr(obj, 'device_address', 0)
        self.physical_address = getattr(obj, 'physical_address', 0)
        self.freed = getattr(obj, 'freed', 0)

    def freebuffer(self):
        self.freed += 1

    def invalidate(self):
        pass

    def flush(self):
        pass


class FakeMMIO:
    """Word-addressed register file that logs every access."""

    def __init__(self, base_addr=0, length=0x10000):
        self.base_addr = base_addr
        self.length = length
        self.words = {}
        self.log = []

    def read(self, offset=0):
        self.log.append(('r', offset))
        return self.words.get(offset, 0)

    def write(self, offset, value):
        self.log.append(('w', offset, value))
        if isinstance(value, (bytes, bytearray)):
            for i in range(0, len(value), 4):
                self.words[offset + i] = int.from_bytes(value[i:i + 4], 'little')
        else:
            self.words[offset] = int(value)

    def writes(self):
        return [entry[1:] for entry in self.log if entry[0] == 'w']


def _make_pynq():
    pynq = types.ModuleType('pynq')
    pynq.ip_drivers = {}          # VLNV -> class, as pynq.overlay._ip_drivers
    pynq.hierarchy_drivers = []   # as pynq.overlay._hierarchy_drivers
    pynq.allocations = []
    pynq.next_address = 0x5_0000_0000

    class _RegisterIP(type):
        def __init__(cls, name, bases, attrs):
            if 'bindto' in attrs:
                for vlnv in cls.bindto:
                    pynq.ip_drivers[vlnv] = cls
            super().__init__(name, bases, attrs)

    class DefaultIP(metaclass=_RegisterIP):
        def __init__(self, description=None):
            self.description = description
            self.mmio = FakeMMIO()
            self._interrupts = {}

        def read(self, offset=0):
            return self.mmio.read(offset)

        def write(self, offset, value):
            self.mmio.write(offset, value)

    class _RegisterHierarchy(type):
        def __init__(cls, name, bases, attrs):
            if 'checkhierarchy' in attrs:
                pynq.hierarchy_drivers.append(cls)
            super().__init__(name, bases, attrs)

    class DefaultHierarchy(metaclass=_RegisterHierarchy):
        """Children come from ``description['fakes']`` (name -> object)."""

        def __init__(self, description):
            self.description = description

        def __getattr__(self, name):
            fakes = self.__dict__.get('description', {}).get('fakes', {})
            try:
                return fakes[name]
            except KeyError:
                raise AttributeError(name) from None

    def allocate(shape, dtype='u4', target=None, cacheable=False, **kwargs):
        buf = np.zeros(shape, dtype=dtype).view(FakeBuffer)
        base = getattr(target, 'base_address', None)
        if base is None:
            base = pynq.next_address
            pynq.next_address += -(-buf.nbytes // 4096) * 4096
        buf.device_address = buf.physical_address = int(base)
        buf.freed = 0
        pynq.allocations.append(buf)
        return buf

    class Overlay:
        pass

    class Interrupt:
        pass

    class Register:
        pass

    pynq.DefaultIP = DefaultIP
    pynq.DefaultHierarchy = DefaultHierarchy
    pynq.allocate = allocate
    pynq.MMIO = FakeMMIO
    pynq.Overlay = Overlay
    pynq.Interrupt = Interrupt
    pynq.Register = Register
    pynq.PL = types.SimpleNamespace(bitfile_name=None, timestamp=None)

    buffer = types.ModuleType('pynq.buffer')
    buffer.PynqBuffer = FakeBuffer
    buffer.allocate = allocate
    mmio = types.ModuleType('pynq.mmio')
    mmio.MMIO = FakeMMIO
    interrupt = types.ModuleType('pynq.interrupt')
    interrupt.Interrupt = Interrupt
    interrupt._InterruptController = type('_InterruptController', (), {})
    pynq.buffer, pynq.mmio, pynq.interrupt = buffer, mmio, interrupt
    return {'pynq': pynq, 'pynq.buffer': buffer, 'pynq.mmio': mmio,
            'pynq.interrupt': interrupt}


def _make_optional(name):
    module = types.ModuleType(name)
    module.__fake__ = True
    if name == 'serial':
        module.Serial = type('Serial', (), {})
        module.SerialException = type('SerialException', (Exception,), {})
    elif name == 'zmq':
        module.NOBLOCK = 1
        module.EAGAIN = 11
        module.Socket = type('Socket', (), {})
        module.ZMQError = type('ZMQError', (Exception,), {})
    elif name == 'fpbinary':
        def _unavailable(*args, **kwargs):
            raise RuntimeError('fpbinary is not installed; this is a stand-in')
        module.FpBinary = _unavailable
        module.OverflowEnum = type('OverflowEnum', (), {})
        module.RoundingEnum = type('RoundingEnum', (), {})
    return module


class Board:
    """The stubbed copy: ``board.modules`` is name -> module."""

    def __init__(self, modules, fake_optional):
        self.modules = modules
        self.pynq = modules['pynq']
        self.fake_optional = fake_optional

    def module(self, name):
        return self.modules[name]

    def has_real(self, name):
        """True if an optional package is the real one, not a stand-in."""
        return name not in self.fake_optional

    def installed(self, monkeypatch):
        """Put the copy into sys.modules for the life of one test.

        Needed only when the code under test imports lazily (inside a
        function); classes taken from ``board.modules`` work without it.
        """
        for name, module in self.modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        return self


_BOARD = None

# Every module that must import cleanly on the board. mkidgen3/__init__.py
# and drivers/__init__.py both swallow ImportError, so each is imported by
# name here and a failure is reported instead of hidden.
BOARD_MODULES = (
    'mkidgen3',
    'mkidgen3.recordfmt',
    'mkidgen3.mkidpynq',
    'mkidgen3.registers',
    'mkidgen3.system_parameters',
    'mkidgen3.util',
    'mkidgen3.funcs',
    'mkidgen3.quirks',
    'mkidgen3.interrupts',
    'mkidgen3.overlay_helpers',
    'mkidgen3.equipment_drivers.ifboard',
    'mkidgen3.drivers',
    'mkidgen3.drivers.axififo',
    'mkidgen3.drivers.axiswitch',
    'mkidgen3.drivers.bintores',
    'mkidgen3.drivers.capture',
    'mkidgen3.drivers.dactable',
    'mkidgen3.drivers.ddc',
    'mkidgen3.drivers.fftgain',
    'mkidgen3.drivers.iqtransform',
    'mkidgen3.drivers.phasematch',
    'mkidgen3.drivers.ppssync',
    'mkidgen3.drivers.rfdc',
    'mkidgen3.drivers.rfdcclock',
    'mkidgen3.drivers.sweepacc',
    'mkidgen3.drivers.triggerv2',
)


def load():
    """Import the package against the stand-ins once and cache the result."""
    global _BOARD
    if _BOARD is not None:
        return _BOARD

    fake_optional = []

    def _ours(name):
        return (name == 'mkidgen3' or name.startswith('mkidgen3.')
                or name == 'pynq' or name.startswith('pynq.')
                or name in fake_optional)

    # Set aside the copies other tests imported, and put them back afterwards:
    # only the private copy may see the stand-ins.
    saved = {name: sys.modules.pop(name) for name in list(sys.modules)
             if _ours(name)}
    try:
        sys.modules.update(_make_pynq())
        for name in _OPTIONAL:
            try:
                importlib.import_module(name)
            except ImportError:
                sys.modules[name] = _make_optional(name)
                fake_optional.append(name)
        # What `import mkidgen3` registers by itself: gen3d relies on that
        # import alone to bind every driver before it opens the overlay.
        importlib.import_module('mkidgen3')
        package_vlnvs = dict(sys.modules['pynq'].ip_drivers)
        package_hierarchies = list(sys.modules['pynq'].hierarchy_drivers)
        for name in BOARD_MODULES:
            importlib.import_module(name)
        modules = {name: module for name, module in sys.modules.items()
                   if _ours(name)}
    finally:
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    _BOARD = Board(modules, tuple(fake_optional))
    _BOARD.package_vlnvs = package_vlnvs
    _BOARD.package_hierarchies = package_hierarchies
    return _BOARD
