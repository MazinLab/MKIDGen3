# Importing this package is what registers the VLNV and hierarchy drivers with
# pynq, so it has to happen before pynq.Overlay() is called.
import logging
from importlib import import_module

__all__ = ['axiswitch', 'bintores', 'capture', 'ddc', 'dactable', 'axififo', 'rfdc', 'iqtransform',
           'phasematch', 'triggerv2', 'ppssync', 'sweepacc', 'fftgain', 'eth100g']

try:
    import pynq as _pynq  # noqa: F401
    _ON_BOARD = True
except (OSError, ImportError):
    _ON_BOARD = False


def _import_failed(name, error):
    """Report a driver import that failed. The failure is not fatal.

    With pynq importable this is a warning: pynq binds the generic DefaultIP
    to every IP whose driver module did not import, and the first sign of
    that is an AttributeError far from here. Without pynq there is no overlay
    to bind to and most of these modules cannot import, so it is only a debug
    message.
    """
    if _ON_BOARD:
        logging.getLogger(__name__).warning(
            'Could not import %s (%s: %s). The IP it drives will be bound to '
            'the generic pynq DefaultIP.', name, type(error).__name__, error)
    else:
        logging.getLogger(__name__).debug(
            'Could not import %s without pynq (%s: %s)', name,
            type(error).__name__, error)


# One module at a time, so a module that fails is named and the ones after it
# are still imported. This was a single import statement inside
# try/except: pass, which hid the failure and skipped every later module.
for _name in ('axiswitch', 'bintores', 'capture', 'ddc', 'dactable', 'axififo', 'iqtransform', 'phasematch',
              'rfdc', 'triggerv2', 'ppssync', 'sweepacc', 'fftgain', 'eth100g'):
    try:
        import_module(f'{__name__}.{_name}')
    except (OSError, ImportError) as _error:
        _import_failed(f'{__name__}.{_name}', _error)

# xrfdc.RFdc registers itself with pynq for the usp_rf_data_converter when
# xrfdc is imported. pynq picks drivers when the Overlay is built, so without
# this import the converter is a DefaultIP and RFDCHierarchy.enable_mts fails
# on its first attribute (mts_dac_config). Nothing else in this package
# imports xrfdc when the package is imported. rfdcclock.configure does when
# it is called, so the binding depended on the clocks having been programmed
# in the same process before the Overlay was built.
if _ON_BOARD:
    try:
        import xrfdc as _xrfdc  # noqa: F401
    except (OSError, ImportError) as _error:
        _import_failed('xrfdc', _error)
