from importlib.metadata import version

import causalkit


def test_version_matches_the_installed_package():
    assert causalkit.__version__ == version("causalkit")
