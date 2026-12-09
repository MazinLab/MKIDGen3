import pytest


@pytest.fixture(scope='session')
def board():
    """The mkidgen3 package imported against a stand-in pynq (see boardstubs)."""
    import boardstubs
    return boardstubs.load()
