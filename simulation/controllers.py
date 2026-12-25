"""Offline DWA ablations. Reference planning and the independent guard stay unchanged."""

import numpy as np

from navigation import PEDESTRIAN_POLICIES
from navigation.control.dwa import DwaController, _ControlStep
from navigation.planning.people import PeopleModel


ALGORITHMS = ('baseline', 'prediction', *PEDESTRIAN_POLICIES)


class ShortStep(_ControlStep):
    def add_people_candidates(self):
        # Ordinary short-window scoring, no pace/offset candidates.
        self.timed = None
        self.finish_sampling(0)


class ShortDwa(DwaController):
    def command(self, request, scene, feedback, reference, *, now, clock_domain, dt=.1, pending=None):
        return ShortStep(self, request, scene, feedback, reference, now, clock_domain, dt, pending).run()


class StaticDwa(ShortDwa):
    def _model(self, scene):
        # Keep the shared observations and the safety model intact. Only
        # this controller treats each current track as a static obstacle.
        model = PeopleModel(scene, self.planning['people'])
        if model.tracks:
            model.velocity = np.zeros_like(model.velocity)
            for track in model.tracks:
                track['velocity'] = None
            model.delegated.clear()
        return model


def controller_for(algorithm, planning, motion, geometry, asset):
    if algorithm not in ALGORITHMS:
        raise ValueError(algorithm)
    controller = {'baseline': StaticDwa, 'prediction': ShortDwa}.get(algorithm, DwaController)
    control = controller(planning, motion, geometry, asset=asset)
    if algorithm in PEDESTRIAN_POLICIES:
        control.set_pedestrian_policy(algorithm)
    return control
