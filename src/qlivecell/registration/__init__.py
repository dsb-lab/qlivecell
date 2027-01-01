"""Array-based registration on calibrated native YX and ZYX grids.

The software lineage includes Guignard Lab's original registration-tools
(https://github.com/GuignardLab/registration-tools), the later
gatocor/registration_tools API (https://github.com/gatocor/registration_tools),
and Inria's VT block-matching implementation maintained by Grégoire Malandain
and colleagues. Method references include Ourselin et al. (2001),
doi:10.1016/S0262-8856(00)00052-4, and Guignard et al. (2014),
doi:10.1109/ISBI.2014.6867986. Fiuza et al. (2025),
doi:10.1016/j.cdev.2025.204043, is a biological application.
See examples/registration/README.md for the roles of the cited works.
"""

from .transforms import (
    apply_registration, compose_registrations, load_registration, map_points, save_registration,
)

__all__ = [
    "apply_registration", "compose_registrations", "load_registration", "map_points", "save_registration",
]

from .translation import register_translation, register_translation_stack

__all__ += ["register_translation", "register_translation_stack"]
