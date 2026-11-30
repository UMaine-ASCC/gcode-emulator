"""Machine-specific classes: kinematics, command handling, and default
settings for each manufacturing system."""

from .baam import CincinnatiBAAM
from .flexbot import CEADAMFlexbot
from .hendrick import Hendrick
from .juggerbot import Juggerbot
from .masterprint import MasterPrint
from .small_scale_am import DesktopAM, PrusaSlicerAM, RepRap
from .electroimpact import ElectroImpact
