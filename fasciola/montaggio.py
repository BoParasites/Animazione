"""Sequenza delle inquadrature e transizioni."""
from .scena import Timeline


def build(only=None):
    from .shots_acqua import ShotUova, ShotSchiusa, ShotMiracidio
    from .shots_lumaca import ShotPenetrazione, ShotSporocisti, ShotRedia
    from .shots_cercaria import ShotCercarie, ShotIncistamento
    from .shots_ospite import ShotExcistamento, ShotGiovane, ShotCrescita
    from .shots_adulto import ShotAdulto, ShotAdultoUova, ShotRipresa
    items = [
        (ShotAdulto(), 'dissolve', 1.2),
        (ShotUova(), 'dissolve', 0.6),
        (ShotSchiusa(), 'focus', 1.2),
        (ShotMiracidio(), 'dissolve', 1.0),
        (ShotPenetrazione(), 'dissolve', 1.0),
        (ShotSporocisti(), 'dissolve', 1.0),
        (ShotRedia(), 'dissolve', 1.0),
        (ShotCercarie(), 'dissolve', 1.0),
        (ShotIncistamento(), 'dissolve', 1.0),
        (ShotExcistamento(), 'dissolve', 1.0),
        (ShotGiovane(), 'dissolve', 1.0),
        (ShotCrescita(), 'dissolve', 1.2),
        (ShotAdultoUova(), 'focus', 1.4),
        (ShotRipresa(), 'cut', 0.0),
    ]
    if only:
        items = [it for it in items if it[0].name in only]
    return Timeline(items)
