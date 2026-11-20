"""Own gen_dqi passes. Each entry: kmb.Kmb -> (kmb.Kmb, info dict)."""
from . import leaf19, measure_first


def _measure_first(k):
    return measure_first.run(k, max_rounds=2)


PASSES = {'measure_first': _measure_first, 'leaf19': leaf19.run}
