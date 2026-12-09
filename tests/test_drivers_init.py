"""mkidgen3/drivers/__init__.py reports a driver module that fails to import.

The package used to import every driver in one statement inside
``try/except (OSError, ImportError): pass``. A module that failed took every
later module with it and nothing was logged, so on the board pynq bound the
generic DefaultIP to those IPs and the failure showed up later as an
AttributeError somewhere else.

Each test runs the package's ``__init__.py`` again as a fresh module object,
against the stubbed copy of the package (see boardstubs). ``None`` in
``sys.modules`` makes the import of that name raise ImportError.
"""
import importlib.util
import logging
import sys
import types

import pytest

LOGGER = 'mkidgen3.drivers'


@pytest.fixture
def run_init(board, monkeypatch, caplog):
    board.installed(monkeypatch)
    drivers = board.module('mkidgen3.drivers')

    def run(broken=(), xrfdc=True, pynq=True):
        # xrfdc: True puts a stand-in in sys.modules, False makes its import
        # fail, 'find' leaves it to the import system. monkeypatch removes
        # the entry again in every case.
        monkeypatch.setitem(sys.modules, 'xrfdc',
                            types.ModuleType('xrfdc') if xrfdc else None)
        if xrfdc == 'find':
            del sys.modules['xrfdc']
        if not pynq:
            monkeypatch.setitem(sys.modules, 'pynq', None)
        for name in broken:
            monkeypatch.setitem(sys.modules, f'{LOGGER}.{name}', None)
        spec = importlib.util.spec_from_file_location(
            LOGGER, drivers.__file__,
            submodule_search_locations=list(drivers.__path__))
        module = importlib.util.module_from_spec(spec)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            spec.loader.exec_module(module)          # must not raise
        records = [r for r in caplog.records if r.name == LOGGER]
        return module, records

    return run


def test_a_clean_import_logs_nothing(run_init):
    _, records = run_init()
    assert records == []


def test_a_broken_module_is_a_warning_naming_it_and_the_exception(run_init):
    _, records = run_init(broken=('rfdc',))
    assert [r.levelno for r in records] == [logging.WARNING]
    message = records[0].getMessage()
    assert 'mkidgen3.drivers.rfdc' in message
    assert 'ModuleNotFoundError' in message          # the exception type
    assert 'halted' in message                       # and what it said
    assert 'DefaultIP' in message


def test_the_modules_after_a_broken_one_are_still_imported(
        board, run_init, monkeypatch):
    # ddc comes after axiswitch and registers nothing with pynq, so it can be
    # imported a second time without disturbing the stubbed copy. Both the
    # sys.modules entry and the package attribute are put back afterwards.
    drivers = board.module('mkidgen3.drivers')
    original = drivers.ddc
    monkeypatch.setattr(drivers, 'ddc', original)
    monkeypatch.delitem(sys.modules, 'mkidgen3.drivers.ddc')

    _, records = run_init(broken=('axiswitch',))

    assert [r.levelno for r in records] == [logging.WARNING]
    assert 'mkidgen3.drivers.axiswitch' in records[0].getMessage()
    again = sys.modules.get('mkidgen3.drivers.ddc')
    assert again is not None and again is not original
    assert hasattr(again, 'ThreepartDDC')


def test_without_pynq_a_failed_import_is_not_a_warning(run_init):
    # Off-board most driver modules cannot import. That is expected and must
    # not read like a fault.
    _, records = run_init(broken=('capture', 'rfdc'), xrfdc=False, pynq=False)
    assert records and all(r.levelno == logging.DEBUG for r in records)
    assert {name for name in ('capture', 'rfdc')
            if any(f'mkidgen3.drivers.{name}' in r.getMessage() for r in records)
            } == {'capture', 'rfdc'}
    assert not any('xrfdc' in r.getMessage() for r in records)


def test_xrfdc_is_imported_so_the_rf_data_converter_driver_binds(
        run_init, monkeypatch):
    # xrfdc registers its RFdc class with pynq at import, and pynq picks
    # drivers when the Overlay is built. With xrfdc out of sys.modules and a
    # finder that hands back a stand-in, the package must ask for it.
    asked = []
    stand_in = types.ModuleType('xrfdc')

    class Loader:
        @staticmethod
        def create_module(spec):
            return stand_in

        @staticmethod
        def exec_module(module):
            pass

    class Finder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name != 'xrfdc':
                return None
            asked.append(name)
            return importlib.util.spec_from_loader(name, Loader())

    monkeypatch.setattr(sys, 'meta_path', [Finder] + sys.meta_path)

    _, records = run_init(xrfdc='find')

    assert asked == ['xrfdc']
    assert sys.modules['xrfdc'] is stand_in
    assert records == []


def test_a_missing_xrfdc_is_a_warning_on_the_board(run_init):
    _, records = run_init(xrfdc=False)
    assert [r.levelno for r in records] == [logging.WARNING]
    assert 'xrfdc' in records[0].getMessage()
