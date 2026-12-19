from fiumd import _version

# Expose main modules as attributes of fiumd
from . import systems
from . import forces
from . import ensembles
from . import integrator
from . import parameters
from . import minimizers
from . import utils
from . import wrapper

from . import forcefields

# # Optional: version info
# from ._version import __version__


# __version__ = _version.get_versions()["version"]
