"""The package must import completely on a board.

``mkidgen3/__init__.py`` and ``drivers/__init__.py`` swallow ImportError so
that the pure parts stay usable without pynq. The cost is that a dangling
import after a refactor is silent: the package imports, registers no drivers,
and the daemon fails later with pynq handing back DefaultIP objects. These
tests import the package against a stand-in pynq (see boardstubs) so that
failure is loud here.
"""
import boardstubs


def test_every_board_module_imports(board):
    missing = [name for name in boardstubs.BOARD_MODULES
               if name not in board.modules]
    assert not missing


def test_package_init_ran_to_completion(board):
    # Each of these is bound by a statement in the try block of
    # mkidgen3/__init__.py; one missing means an earlier statement raised.
    package = board.module('mkidgen3')
    for attribute in ('opfb_bin_number', 'opfb_bin_center',
                      'quantize_frequencies', 'tone_increments', 'util',
                      'quirks', 'registers', 'set_waveform'):
        assert hasattr(package, attribute), attribute


def test_drivers_init_imports_everything_it_exports(board):
    drivers = board.module('mkidgen3.drivers')
    for name in drivers.__all__:
        assert f'mkidgen3.drivers.{name}' in board.modules, name
        assert getattr(drivers, name) is board.module(f'mkidgen3.drivers.{name}')
