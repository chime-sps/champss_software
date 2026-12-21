from astropy.time import update_leap_seconds
from astropy.utils.data import conf, download_file
from pygdsm import HaslamSkyModel

f = download_file(
    "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de430.bsp",
    cache=True,
)
update_leap_seconds()

# Cache the Haslam map used for injections (ps_inject), so pipeline containers do not
# each download it at runtime. The server can be slow (~12 MB at tens of kB/s), so allow
# a long timeout and do not fail the build if it is unreachable.
with conf.set_temp("remote_timeout", 600):
    try:
        HaslamSkyModel()
    except Exception as e:
        print(
            f"WARNING: could not cache the Haslam map ({e}); "
            "containers will download it at runtime."
        )
