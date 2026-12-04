"""Single place to configure and load the CHIME/FRB beam model (cfbm).

All CHAMPSS code should obtain the beam model through ``get_beam_model`` (or
its config through ``get_beam_model_config``) so that settings such as the
achromatic flag are applied consistently everywhere.
"""

import functools
import logging

import cfbm
from sps_common.constants import BEAM_MODEL_ACHROMATIC

log = logging.getLogger(__name__)


def get_beam_model_config():
    """Return a copy of cfbm's current config with the CHAMPSS overrides applied."""
    config = dict(cfbm.current_config)
    config["achromatic"] = BEAM_MODEL_ACHROMATIC
    return config


@functools.lru_cache(maxsize=None)
def get_beam_model():
    """Return the (cached) cfbm beam model, downloading its data files if missing."""
    config = get_beam_model_config()
    try:
        return cfbm.current_model_class(config)
    except FileNotFoundError:
        log.error("Missing files for beam model. Will try to load them.")
        from cfbm.bm_data import get_data

        get_data.main()
        return cfbm.current_model_class(config)
