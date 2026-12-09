from logging import getLogger

try:
    from importlib.metadata import PackageNotFoundError, version as _version
    try:
        __version__ = _version("mkidgen3")
    except PackageNotFoundError:   # running from a source tree that is not installed
        __version__ = "unknown"
except ImportError:
    __version__ = "unknown"

try:
    import pynq
    from .drivers import *
    from .equipment_drivers import *
    from .opfb import opfb_bin_number, opfb_bin_center, quantize_frequencies
    from .drivers.ddc import tone_increments
    from . import util
    from . import quirks
    from . import registers
    from .overlay_helpers import *
except ImportError:
    getLogger(__name__).info('pynq not available, functionality will be limited.')
except OSError as e:
    if 'libxrt_core' in str(e):
        getLogger(__name__).info('pynq not available, functionality will be limited.')
